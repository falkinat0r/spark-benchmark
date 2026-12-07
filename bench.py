#!/usr/bin/env python3
"""Single-user Ollama benchmark. Python 3.11+ standard library."""
import argparse
import csv
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from cases import CASES, grade
from report import render
from economics import load_config
from python_grade import PythonGrader

MODELS = ["qwen4:35b-a3b", "qwen3.8:27b"]
PLANS = {"live": (["knowledge", "logic", "sql", "derangement", "decode"], 1),
         "ops-live": (["triage", "sql"], 1), "reference": (list(CASES), 4), "standard": ([], 1)}
CONTEXT = 8192
ROOT = Path(__file__).resolve().parent


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=PLANS, default="live")
    p.add_argument("--models", nargs=2, default=MODELS, metavar=("MODEL_1", "MODEL_2"))
    p.add_argument("--thinking", choices=["off", "default"], default="off")
    p.add_argument("--budget", type=int, default=None, help="gemeinsames Ausgabelimit für Fachaufgaben")
    p.add_argument("--out", type=Path, help="neues, noch nicht existierendes Verzeichnis")
    p.add_argument("--port", type=int, default=11434, help="lokaler Ollama-Port auf der Spark")
    p.add_argument("--note", default="", help="z.B. DGX-OS-Build, Powerprofil, weitere Last, Servereinstellungen")
    p.add_argument("--suite", type=Path, help="von prepare.py eingefrorenes Aufgabenpaket für standard")
    p.add_argument("--rounds", type=int, help="Anzahl der Messrunden")
    p.add_argument("--costs", type=Path, help="ausgefüllte kosten.vorlage.json")
    return p.parse_args()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Ollama:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}/api/"

    def request(self, route, body=None):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = Request(self.base + route, data=data, headers={"Content-Type": "application/json"})
        try:
            return urlopen(req, timeout=600)
        except HTTPError as e:
            raise RuntimeError(f"{route} HTTP {e.code}: {e.read(2000).decode(errors='replace')}") from e

    def call(self, route, body=None):
        with self.request(route, body) as r:
            data = json.load(r)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def running(self):
        return self.call("ps")["models"]

    def unload(self, model):
        if model not in {m["name"] for m in self.running()}:
            return
        self.call("generate", {"model": model, "keep_alive": 0, "stream": False})
        end = time.monotonic() + 60
        while model in {m["name"] for m in self.running()}:
            if time.monotonic() >= end:
                raise RuntimeError(f"{model} blieb geladen.")
            time.sleep(.25)

    def chat(self, model, prompt, budget, think):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "stream": True, "keep_alive": "10m", "options": {
                    "num_ctx": CONTEXT, "num_predict": budget, "temperature": 0, "seed": 42}}
        if think == "off":
            body["think"] = False
        chunks = []
        first = visible = None
        reasoning = False
        final = None
        start = time.perf_counter()
        with self.request("chat", body) as response:
            for line in response:
                if not line.strip():
                    continue
                chunk = json.loads(line)
                now = time.perf_counter() - start
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                msg = chunk.get("message", {})
                content, thought = msg.get("content", ""), msg.get("thinking", "")
                if first is None and (content or thought):
                    first = now
                if visible is None and content.strip():
                    visible = now
                reasoning |= bool(thought.strip())
                chunks.append(content)
                if chunk.get("done"):
                    final, elapsed = chunk, now
                    break
        if final is None:
            raise RuntimeError("Stream ohne Abschlussobjekt.")
        row = {k: final.get(k) for k in ("done_reason", "load_duration", "total_duration",
               "prompt_eval_count", "prompt_eval_cached_count", "prompt_eval_duration",
               "eval_count", "eval_duration")}
        row.update(answer="".join(chunks).strip(), first_output_s=first, ttft_s=first, visible_s=visible,
                   e2e_s=elapsed, thinking_seen=reasoning)
        n, ns = row["eval_count"], row["eval_duration"]
        row["decode_tps"] = n * 1e9 / ns if n is not None and ns and ns > 0 else None
        n, cached, ns = row["prompt_eval_count"], row["prompt_eval_cached_count"], row["prompt_eval_duration"]
        row["prefill_tps"] = (n - cached) * 1e9 / ns if (
            n is not None and cached is not None and 0 <= cached < n and ns and ns > 0) else None
        return row


def processor_info(port):
    try:
        g = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=8,
                           env={**os.environ, "OLLAMA_HOST": f"http://127.0.0.1:{port}"})
        return (g.stdout if g.returncode == 0 else g.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return str(e)


def host_info():
    def read(path):
        p = Path(path)
        return p.read_text(errors="replace").strip().strip("\0") if p.is_file() else None
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
        gpu = (g.stdout if g.returncode == 0 else g.stderr).strip()
    except (OSError, subprocess.SubprocessError) as e:
        gpu = str(e)
    mem = read("/proc/meminfo") or ""
    return {"machine": platform.machine(), "kernel": platform.release(), "python": platform.python_version(),
            "product": read("/sys/class/dmi/id/product_name") or read("/proc/device-tree/model"),
            "os_release": read("/etc/os-release"), "dgx_release": read("/etc/dgx-release"),
            "mem_total": next((ln for ln in mem.splitlines() if ln.startswith("MemTotal:")), None),
            "gpu_driver": gpu}


def check_single(running, model, digest):
    if len(running) != 1 or running[0]["name"] != model or running[0].get("digest") != digest:
        raise RuntimeError("Modellbelegung oder Digest hat sich geändert. Details über ollama ps prüfen.")
    ctx = running[0].get("context_length")
    if ctx is not None and ctx != CONTEXT:
        raise RuntimeError(f"Ollama meldet context_length={ctx}, angefordert sind {CONTEXT}.")


def capture(api, opt, row, key, budget, grader=None):
    try:
        row.update(api.chat(row["model"], CASES[key]["prompt"], budget, opt.thinking))
        if opt.thinking == "off" and row["thinking_seen"]:
            raise RuntimeError("Thinking-Ausgabe trotz think=false.")
        if row.get("prompt_eval_count") and row["prompt_eval_count"] + budget >= CONTEXT:
            raise RuntimeError("Kontextreserve nicht gesichert.")
        if row["done_reason"] not in ("stop", "length"):
            raise RuntimeError(f"Unerwarteter Abschluss: {row['done_reason']}")
        if key != "decode" and row["done_reason"] == "length":
            row.update(passed=False, detail="Ausgabelimit erreicht")
        else:
            row["passed"], row["detail"] = grade(key, row["answer"], grader)
        row["status"] = "ok"
    except (OSError, ValueError, RuntimeError) as e:
        row.update(status="error", passed=None if key == "decode" else False, detail=str(e))
    return row


def run(opt):
    keys, rounds = PLANS[opt.profile]
    suite_info = None
    if (opt.profile == "standard") != (opt.suite is not None):
        raise ValueError("--profile standard und --suite zusammen verwenden.")
    if opt.suite is not None:
        raw = opt.suite.read_bytes()
        suite = json.loads(raw)
        if suite["schema"] != 1 or not suite["items"]:
            raise ValueError("Unbekanntes oder leeres Aufgabenpaket.")
        keys = []
        for item in suite["items"]:
            if item["id"] in CASES or item["kind"] not in ("letter", "integer", "python"):
                raise ValueError("Unerwarteter Typ oder doppelte Aufgaben-ID.")
            CASES[item["id"]] = item
            keys.append(item["id"])
        keys.append("decode")
        suite_info = {"sha256": hashlib.sha256(raw).hexdigest(),
                      "seed": suite["seed"], "sources": suite["sources"]}
    if opt.rounds is not None:
        rounds = opt.rounds
    if rounds < 1:
        raise ValueError("Mindestens eine Runde erforderlich.")
    config = load_config(opt.costs, opt.models)
    budget = opt.budget if opt.budget is not None else (1536 if opt.thinking == "default" else (1024 if opt.suite else 256))
    if not 16 <= budget <= 3072 or len(set(opt.models)) != 2:
        raise ValueError("Zwei verschiedene Modelle und ein Aufgabenlimit von 16 bis 3072 Tokens wählen.")
    api = Ollama(opt.port)
    version = api.call("version")
    installed = {m["name"]: m for m in api.call("tags")["models"]}
    missing = [m for m in opt.models if m not in installed]
    if missing:
        raise ValueError("Lokal fehlende Tags: " + ", ".join(missing))
    models = {}
    for model in opt.models:
        tag = installed[model]
        s = api.call("show", {"model": model})
        if s.get("remote_model") or s.get("remote_host") or not tag.get("digest"):
            raise ValueError(f"{model}: lokales Modell und Digest erforderlich.")
        models[model] = {"tag": tag, "details": s.get("details", {}), "thinking": s.get("thinking"),
                         "parameters": s.get("parameters"), "capabilities": s.get("capabilities"),
                         "template_sha256": hashlib.sha256((s.get("template") or "").encode()).hexdigest()}
    if len({m["tag"]["digest"] for m in models.values()}) != 2:
        raise ValueError("Beide Tags zeigen auf denselben Digest.")
    if any(m["name"] not in opt.models for m in api.running()):
        raise RuntimeError("Ein weiteres Modell ist aktiv. Einen freien Zeitslot auf der Spark wählen.")
    grader = PythonGrader() if any(CASES[k]["kind"] == "python" for k in keys) else None
    out = opt.out or Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True, exist_ok=False)
    aliases = dict(zip(opt.models, ["B", "A"] if secrets.randbelow(2) else ["A", "B"]))
    meta = {"version": version, "profile": opt.profile, "models": models, "aliases": aliases,
            "utc": datetime.now(timezone.utc).isoformat(), "host": host_info(), "note": opt.note,
            "suite": suite_info, "costs": config, "grader_image": grader.image if grader else None,
            "case_index": {k: {"title": CASES[k]["title"], "suite": CASES[k]["suite"],
                               "prompt": CASES[k]["prompt"]} for k in keys},
            "settings": {"num_ctx": CONTEXT, "temperature": 0, "seed": 42, "budget": budget,
                         "probe_budget": 128, "thinking": opt.thinking, "rounds": rounds, "keys": keys},
            "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                              for p in ["bench.py", "cases.py", "report.py", "economics.py", "prepare.py", "python_grade.py"]},
            "blocks": [], "complete": False}
    rows = []
    write_json(out / "manifest.json", meta)
    print(f"Ausgabe: {out}", flush=True)
    try:
        # Start each block unloaded. OS file cache may remain warm.
        for m in opt.models:
            api.unload(m)
        first_order = opt.models if secrets.randbelow(2) else opt.models[::-1]
        for rep in range(rounds):
            order = first_order if rep % 2 == 0 else first_order[::-1]
            for m in order:
                if api.running():
                    raise RuntimeError("Ollama ist vor Blockstart bereits belegt.")
                print(f"Runde {rep+1}/{rounds} · Modell {aliases[m]} wird geladen …", flush=True)
                try:
                    warm = api.chat(m, "Gib nur das Wort OK aus.", 8, opt.thinking)
                    ps = api.running()
                    check_single(ps, m, models[m]["tag"]["digest"])
                    meta["blocks"].append({"round": rep+1, "model": m, "resident": ps[0],
                                           "ollama_ps": processor_info(opt.port),
                                           "warmup_wall_s": warm["e2e_s"], "load_ns": warm["load_duration"]})
                    for key in keys:
                        limit = 128 if key == "decode" else budget
                        print(f"  {CASES[key]['title']} …", flush=True)
                        r = capture(api, opt, dict(model=m, alias=aliases[m], case=key,
                                    round=rep+1, budget=limit, suite=CASES[key]["suite"]), key, limit, grader)
                        rows.append(r)
                        with (out / "raw.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        if opt.profile in ("live","ops-live") and r.get("answer"):
                            print(r["answer"], flush=True)
                        print("  " + r["detail"], flush=True)
                        if r.get("visible_s") is not None:
                            print(f"  Erster Text {r['visible_s']:.2f} s · fertig {r['e2e_s']:.2f} s",
                                  flush=True)
                        check_single(api.running(), m, models[m]["tag"]["digest"])
                finally:
                    api.unload(m)
        meta["complete"] = True
    finally:
        write_json(out / "manifest.json", meta)
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r if k != "answer"))
            with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        render(out, meta, rows)
        print(f"Bericht: {out / 'report.html'}", flush=True)
    return int(any(r["status"] == "error" for r in rows))


if __name__ == "__main__":
    try:
        sys.exit(run(args()))
    except (OSError, URLError, ValueError, RuntimeError, KeyError) as err:
        sys.exit(f"Benchmark abgebrochen: {err}")
