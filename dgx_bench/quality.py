#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import csv
import json
import os
import pickle
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("HF_TOKEN", None)
HUB = Path(os.environ["HF_HOME"]) / "hub"
EXEC_TIMEOUT = 12
EXEC_MEM_MB = 4096
SUITES = ("livecodebench", "evalplus", "toolcalls")
LCB_FILES = {f"release_v{i}": i for i in range(1, 7)}

TRUNCATED: dict[str, int] = {"length": 0, "gesamt": 0}
TRUNC_SUITE: dict[str, list[int]] = {}
_TRUNC_LOCK = threading.Lock()
AKTUELLE_SUITE = {"name": "unbekannt"}


def log(m: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)


def note_finish(resp: dict) -> None:
    try:
        fr = resp.get("choices", [{}])[0].get("finish_reason")
    except (AttributeError, IndexError):
        return
    su = AKTUELLE_SUITE["name"]
    with _TRUNC_LOCK:
        TRUNCATED["gesamt"] += 1
        z = TRUNC_SUITE.setdefault(su, [0, 0])
        z[1] += 1
        if fr == "length":
            TRUNCATED["length"] += 1
            z[0] += 1


def chat(base_url, model, messages, max_tokens=1536, temperature=0.0, tools=None,
         retries=3, timeout=1800):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    data = json.dumps(body).encode()
    last = ""
    for a in range(retries):
        try:
            req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=data,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.load(r)
            note_finish(resp)
            return resp
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
            if isinstance(e, urllib.error.HTTPError):
                try:
                    last += " | " + e.read().decode()[:300]
                except Exception:
                    pass
            time.sleep(3 * (a + 1))
    return {"_error": last}


def content_of(resp):
    try:
        return resp["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    blocks = CODE_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (EXEC_MEM_MB * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_NPROC, (256, 256))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024,) * 2)


def run_python(code, stdin="", timeout=EXEC_TIMEOUT):
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sol.py")
        with open(p, "w") as fh:
            fh.write(code)
        try:
            r = subprocess.run([sys.executable, p], input=stdin, capture_output=True, text=True,
                               timeout=timeout, cwd=td, preexec_fn=_limits,
                               env={**os.environ, "OMP_NUM_THREADS": "1"})
            return r.returncode == 0, (r.stdout or "") + (r.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            return False, "TIMEOUT"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"


def lcb_tests(problem):
    out = []
    for key in ("public_test_cases", "private_test_cases"):
        raw = problem.get(key)
        if not raw:
            continue
        try:
            out += json.loads(raw)
            continue
        except Exception:
            pass
        try:
            out += json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))
        except Exception:
            continue
    return out


LCB_PROMPT = """You are an expert competitive programmer. Solve the problem.

{question}

{io_hint}

Respond with a single Python 3 code block and nothing else."""

TYPING_PRELUDE = ("from typing import List, Optional, Dict, Tuple, Set, Any\n"
                  "from collections import defaultdict, Counter, deque\n"
                  "import math, heapq, bisect, itertools, functools, re\n\n")


def lcb_eval_one(base_url, model, prob, max_tokens, timeout=5400):
    tests = lcb_tests(prob)
    if not tests:
        return {"ok": False, "skip": True, "reason": "keine Testfälle dekodierbar"}
    starter = (prob.get("starter_code") or "").strip()
    fn_mode = bool(starter)
    io_hint = (f"Use exactly this starter code / signature:\n```python\n{starter}\n```"
               if fn_mode else "Read input from stdin and write the answer to stdout.")
    resp = chat(base_url, model,
                [{"role": "user", "content": LCB_PROMPT.format(
                    question=prob.get("question_content", ""), io_hint=io_hint)}],
                max_tokens=max_tokens, timeout=timeout)
    if "_error" in resp:
        return {"ok": False, "error": resp["_error"]}
    code = extract_code(content_of(resp))
    if not code:
        return {"ok": False, "reason": "leere Antwort"}
    for t in tests:
        tin = t.get("input", "")
        texp = (t.get("output", "") or "").strip()
        if fn_mode:
            m = re.search(r"def\s+(\w+)\s*\(\s*self", starter)
            if not m:
                return {"ok": False, "skip": True,
                        "reason": "Methodenname aus starter_code nicht lesbar"}
            arg_lines = [ln for ln in str(tin).splitlines() if ln.strip()]
            harness = ("\n\nimport json as _json\n"
                       "_args = [_json.loads(_l) for _l in " + repr(arg_lines) + "]\n"
                       "_res = Solution()." + m.group(1) + "(*_args)\n"
                       "print(_json.dumps(_res))\n")
            ok, out = run_python(TYPING_PRELUDE + code + harness)
            if not ok:
                return {"ok": False, "reason": f"Laufzeitfehler: {out[:120]}"}
            try:
                got, want = json.loads(out.strip()), json.loads(texp)
            except (ValueError, TypeError):
                got, want = out.strip(), texp
            if got != want:
                return {"ok": False, "reason": "falscher Rückgabewert"}
        else:
            ok, out = run_python(code, stdin=str(tin))
            if not ok:
                return {"ok": False, "reason": f"Laufzeitfehler: {out[:120]}"}
            if out.strip() != texp:
                a = [ln.strip() for ln in out.strip().splitlines()]
                b = [ln.strip() for ln in texp.splitlines()]
                if a != b:
                    return {"ok": False, "reason": "falsche Ausgabe"}
    return {"ok": True}


def load_lcb(version):
    from huggingface_hub import hf_hub_download
    n = LCB_FILES.get(version, 6)
    rows = []
    for i in range(1, n + 1):
        fn = "test.jsonl" if i == 1 else f"test{i}.jsonl"
        p = hf_hub_download("livecodebench/code_generation_lite", fn, repo_type="dataset",
                            cache_dir=str(HUB), token=False)
        with open(p) as fh:
            rows += [json.loads(ln) for ln in fh if ln.strip()]
    return rows


def lcb_auswahl(ds, since, limit):
    keep = [p for p in ds if str(p.get("contest_date", ""))[:10] >= since
            and str(p.get("contest_date", ""))[:10]]
    return keep[:limit] if limit else keep


def suite_livecodebench(args):
    log(f"LiveCodeBench: lade {args.lcb_version} ...")
    ds = load_lcb(args.lcb_version)
    neueste = max((str(p.get("contest_date", ""))[:10] for p in ds), default="?")
    keep = lcb_auswahl(ds, args.since, args.limit or args.lcb_limit)
    AKTUELLE_SUITE["name"] = "livecodebench"
    log(f"LiveCodeBench: {len(keep)} Aufgaben mit contest_date >= {args.since} "
        f"(von {len(ds)}, neueste Aufgabe {neueste})")
    if not keep:
        return []
    res = []
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(lcb_eval_one, args.base_url, args.model, p, args.lcb_max_tokens,
                          args.request_timeout) for p in keep]
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                res.append(f.result())
            except Exception as e:
                res.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
            if i % 10 == 0 or i == len(keep):
                errs = [r.get("error", "") for r in res if r.get("error")]
                log(f"  LCB {i}/{len(keep)} – bisher {sum(1 for r in res if r.get('ok'))} "
                    f"gelöst, {len(errs)} Anfragefehler"
                    + (f" | zuletzt: {errs[-1][:160]}" if errs else ""))
    scored = [r for r in res if not r.get("skip")]
    passed = sum(1 for r in scored if r.get("ok"))
    n_err = sum(1 for r in scored if r.get("error"))
    return [dict(suite="livecodebench", metrik="angekommene_antworten",
                 wert=len(scored) - n_err, einheit="Antworten", n=len(scored),
                 detail=f"{n_err} von {len(scored)} Anfragen scheiterten"),
            dict(suite="livecodebench", metrik="pass@1",
                 wert=round(100.0 * passed / len(scored), 2) if scored else "",
                 einheit="%", n=len(scored),
                 detail=f"contest_date >= {args.since}, neueste Aufgabe {neueste}, "
                        f"Version {args.lcb_version}, {passed}/{len(scored)} gelöst")]


EVALPLUS_PROMPT = ("Complete the following Python function. Respond with one Python code "
                   "block containing the COMPLETE function definition and any imports.\n\n"
                   "```python\n{prompt}\n```")
EVALPLUS_SETS = [("humaneval+", "evalplus/humanevalplus"), ("mbpp+", "evalplus/mbppplus")]


def evalplus_one(base_url, model, item, max_tokens, timeout=5400):
    resp = chat(base_url, model,
                [{"role": "user", "content": EVALPLUS_PROMPT.format(prompt=item["prompt"])}],
                max_tokens=max_tokens, timeout=timeout)
    if "_error" in resp:
        return {"ok": False, "error": resp["_error"]}
    code = extract_code(content_of(resp))
    if not code:
        return {"ok": False, "reason": "leere Antwort"}
    parts = [code, "", item["test"]]
    if item.get("needs_check") and item.get("entry_point"):
        parts += ["", f"check({item['entry_point']})"]
    ok, out = run_python("\n".join(parts), timeout=EXEC_TIMEOUT * 2)
    return {"ok": ok, "reason": "" if ok else out[:150]}


def load_evalplus(name, hf):
    from datasets import load_dataset
    ds = load_dataset(hf, split="test", token=False)
    needs_check = name == "humaneval+"
    items = []
    for r in ds:
        prompt = r.get("prompt") or r.get("text") or ""
        if not needs_check:
            tl = r.get("test_list") or []
            if tl:
                prompt = prompt.rstrip() + "\n" + str(tl[0])
        test = r.get("test") or ""
        ep = r.get("entry_point") or ""
        if not (prompt and test):
            continue
        if needs_check and not ep:
            continue
        items.append({"prompt": prompt, "test": test, "entry_point": ep,
                      "needs_check": needs_check})
    return items


def suite_evalplus(args):
    rows = []
    for name, hf in EVALPLUS_SETS:
        log(f"EvalPlus: lade {hf} ...")
        items = load_evalplus(name, hf)
        if args.limit:
            items = items[:args.limit]
        AKTUELLE_SUITE["name"] = name
        log(f"EvalPlus {name}: {len(items)} Aufgaben")
        res = []
        with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(evalplus_one, args.base_url, args.model, it, args.max_tokens,
                              args.request_timeout) for it in items]
            for i, f in enumerate(cf.as_completed(futs), 1):
                try:
                    res.append(f.result())
                except Exception as e:
                    res.append({"ok": False, "error": f"{type(e).__name__}: {e}"})
                if i % 40 == 0 or i == len(items):
                    errs = [r.get("error", "") for r in res if r.get("error")]
                    log(f"  {name} {i}/{len(items)} – bisher "
                        f"{sum(1 for r in res if r.get('ok'))} gelöst, {len(errs)} Anfragefehler"
                        + (f" | zuletzt: {errs[-1][:140]}" if errs else ""))
        passed = sum(1 for r in res if r.get("ok"))
        n_err = sum(1 for r in res if r.get("error"))
        rows.append(dict(suite=name, metrik="angekommene_antworten", wert=len(res) - n_err,
                         einheit="Antworten", n=len(res),
                         detail=f"{n_err} von {len(res)} Anfragen scheiterten (Timeout, "
                                f"Verbindung, HTTP) und zählen als nicht gelöst"))
        rows.append(dict(suite=name, metrik="pass@1",
                         wert=round(100.0 * passed / len(res), 2) if res else "",
                         einheit="%", n=len(res),
                         detail=f"{passed}/{len(res)} gelöst (EvalPlus-Testsatz)"))
    return rows


TOOLS = [
    {"type": "function", "function": {
        "name": "list_files", "description": "List files in a repository directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Directory path"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_file", "description": "Read the contents of a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the test suite for a module.",
        "parameters": {"type": "object", "properties": {
            "module": {"type": "string"}}, "required": ["module"]}}},
    {"type": "function", "function": {
        "name": "apply_patch", "description": "Apply a unified diff patch to a file.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "diff": {"type": "string"}},
            "required": ["path", "diff"]}}},
    {"type": "function", "function": {
        "name": "commit", "description": "Commit staged changes with a message.",
        "parameters": {"type": "object", "properties": {
            "message": {"type": "string"}}, "required": ["message"]}}},
]

SCENARIO = [
    ("list_files", lambda a: a.get("path", "").strip("/. ") in ("src", ""),
     '{"files": ["src/parser.py", "src/utils.py", "src/tests/test_parser.py"]}'),
    ("read_file", lambda a: a.get("path", "").endswith("parser.py"),
     '{"content": "def parse(s):\\n    return int(s)   # BUG: crashes on empty string\\n"}'),
    ("run_tests", lambda a: "parser" in a.get("module", ""),
     '{"passed": 3, "failed": 1, "failure": "test_parse_empty: ValueError"}'),
    ("apply_patch", lambda a: a.get("path", "").endswith("parser.py") and bool(a.get("diff")),
     '{"status": "applied"}'),
    ("run_tests", lambda a: "parser" in a.get("module", ""),
     '{"passed": 4, "failed": 0}'),
    ("commit", lambda a: len(a.get("message", "")) > 5, '{"status": "committed"}'),
]

TOOL_SYS = ("You are a coding agent working in a repository. Fix the failing test in the "
            "src/ directory. Work step by step: inspect the directory, read the relevant "
            "file, run the tests, apply a patch, re-run the tests, then commit. "
            "Call exactly ONE tool per step and wait for its result.")


def suite_toolcalls(args):
    AKTUELLE_SUITE["name"] = "toolcalls"
    depths, fails = [], []
    for trial in range(args.tool_trials):
        msgs = [{"role": "system", "content": TOOL_SYS},
                {"role": "user", "content": "The test suite in src/ has a failing test. "
                                            "Please find and fix it, then commit."}]
        depth = 0
        why = "alle Schritte bestanden"
        for step, (want, check, reply) in enumerate(SCENARIO, 1):
            resp = chat(args.base_url, args.model, msgs, max_tokens=3072, temperature=0.0,
                        tools=TOOLS, timeout=args.request_timeout)
            if "_error" in resp:
                why = f"Schritt {step}: Endpoint-Fehler {resp['_error'][:120]}"
                break
            try:
                m = resp["choices"][0]["message"]
            except (KeyError, IndexError):
                why = f"Schritt {step}: unlesbare Antwort"
                break
            calls = m.get("tool_calls") or []
            if not calls:
                why = f"Schritt {step}: kein Tool-Call (erwartet {want})"
                break
            c = calls[0]
            got = c.get("function", {}).get("name", "")
            try:
                a = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                why = f"Schritt {step}: Argumente kein gültiges JSON"
                break
            if got != want:
                why = f"Schritt {step}: rief {got}, erwartet {want}"
                break
            if not check(a):
                why = f"Schritt {step}: {got} mit falschen Argumenten {a}"
                break
            depth = step
            msgs.append({"role": "assistant", "tool_calls": [c], "content": None})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", f"call_{step}"),
                         "content": reply})
        depths.append(depth)
        fails.append(why)
        log(f"  Tool-Calling Versuch {trial + 1}/{args.tool_trials}: Hop-Depth "
            f"{depth}/{len(SCENARIO)} ({why})")
    n = len(depths)
    return [
        dict(suite="toolcalls", metrik="hop_depth_max", wert=max(depths) if depths else 0,
             einheit="Schritte", n=n,
             detail=f"max. aufeinanderfolgende korrekte Tool-Calls von {len(SCENARIO)}; "
                    f"Abbruchgründe: {'; '.join(sorted(set(fails)))[:300]}"),
        dict(suite="toolcalls", metrik="hop_depth_mean",
             wert=round(sum(depths) / n, 2) if n else 0, einheit="Schritte", n=n,
             detail=f"Mittel über {n} Versuche, Szenario mit {len(SCENARIO)} Schritten"),
        dict(suite="toolcalls", metrik="vollstaendig_geloest",
             wert=round(100.0 * sum(1 for d in depths if d == len(SCENARIO)) / n, 1) if n else "",
             einheit="%", n=n, detail="Anteil der Versuche, die das ganze Szenario schafften"),
        dict(suite="toolcalls", metrik="hop_depth_stdabw",
             wert=round(statistics.pstdev(depths), 2) if n > 1 else 0.0, einheit="Schritte",
             n=n, detail=f"Standardabweichung über {n} Versuche"),
    ]


def truncation_rows():
    g = TRUNCATED["gesamt"] or 1
    out = [dict(suite="diagnose", metrik="abgeschnittene_antworten",
                wert=round(100.0 * TRUNCATED["length"] / g, 2), einheit="%",
                n=TRUNCATED["gesamt"],
                detail=f"{TRUNCATED['length']}/{TRUNCATED['gesamt']} Antworten endeten am "
                       f"Token-Limit (finish_reason=length)")]
    for su, (n_len, n_ges) in sorted(TRUNC_SUITE.items()):
        out.append(dict(suite="diagnose", metrik=f"abgeschnitten_{su}",
                        wert=round(100.0 * n_len / (n_ges or 1), 2), einheit="%", n=n_ges,
                        detail=f"{n_len}/{n_ges} Antworten der Suite {su} endeten am "
                               f"Token-Limit"))
    return out


def parse_suites(text):
    if text == "all":
        return list(SUITES)
    out = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in out if s not in SUITES]
    if bad or not out:
        raise SystemExit(f"Unbekannte Suite(n): {bad or text}. Erlaubt: all oder "
                         f"{','.join(SUITES)}")
    return out


def daten_laden(suites, args):
    ok = True
    if "livecodebench" in suites:
        try:
            ds = load_lcb(args.lcb_version)
            keep = lcb_auswahl(ds, args.since, args.lcb_limit)
            neueste = max((str(p.get("contest_date", ""))[:10] for p in ds), default="?")
            print(f"  LiveCodeBench {args.lcb_version}: {len(ds)} Aufgaben, davon {len(keep)} "
                  f"im Fenster ab {args.since} (neueste Aufgabe {neueste})", flush=True)
            if not keep:
                print("  FEHLER: keine LiveCodeBench-Aufgabe im gewählten Zeitfenster.",
                      flush=True)
                ok = False
        except Exception as e:
            print(f"  FEHLER LiveCodeBench: {type(e).__name__}: {e}", flush=True)
            ok = False
    if "evalplus" in suites:
        for name, hf in EVALPLUS_SETS:
            try:
                print(f"  {name}: {len(load_evalplus(name, hf))} Aufgaben", flush=True)
            except Exception as e:
                print(f"  FEHLER {name}: {type(e).__name__}: {e}", flush=True)
                ok = False
    if "toolcalls" in suites:
        print(f"  toolcalls: Szenario mit {len(SCENARIO)} Schritten (keine Daten nötig)",
              flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Coding-Qualität gegen einen vLLM-Endpunkt")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--quant", default="")
    ap.add_argument("--stack", default="vllm")
    ap.add_argument("--nodes", default="")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--since", default="2025-01-01")
    ap.add_argument("--lcb-version", default="release_v6")
    ap.add_argument("--request-timeout", type=int, default=10800)
    ap.add_argument("--lcb-limit", type=int, default=80)
    ap.add_argument("--lcb-max-tokens", type=int, default=20480)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--tool-trials", type=int, default=20)
    ap.add_argument("--out", default="")
    ap.add_argument("--nur-daten", action="store_true")
    args = ap.parse_args()
    suites = parse_suites(args.suite)
    if args.nur_daten:
        return 0 if daten_laden(suites, args) else 1
    if not args.model:
        raise SystemExit("--model fehlt")

    rows = []
    t0 = time.time()
    runners = [("livecodebench", suite_livecodebench, "pass@1", "%"),
               ("evalplus", suite_evalplus, "pass@1", "%"),
               ("toolcalls", suite_toolcalls, "hop_depth_max", "Schritte")]
    for name, fn, met, unit in runners:
        if name not in suites:
            continue
        try:
            rows += fn(args)
        except Exception as e:
            log(f"{name} FEHLER: {type(e).__name__}: {e}")
            rows.append(dict(suite=name, metrik=met, wert="", einheit=unit, n=0,
                             detail=f"FEHLER {type(e).__name__}: {e}"[:300]))
    rows += truncation_rows()

    out = args.out or os.path.join(os.getcwd(), f"quality_{re.sub(r'[^A-Za-z0-9._-]+', '-', args.label or args.model)}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cols = ["run_id", "modell", "checkpoint", "quantisierung", "stack", "nodes", "suite",
            "metrik_name", "wert", "einheit", "n_aufgaben", "detail", "timestamp"]
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(dict(run_id=args.run_id, modell=args.label or args.model,
                            checkpoint=args.model, quantisierung=args.quant, stack=args.stack,
                            nodes=args.nodes, suite=r["suite"], metrik_name=r["metrik"],
                            wert=r["wert"], einheit=r["einheit"], n_aufgaben=r.get("n", ""),
                            detail=r.get("detail", ""), timestamp=ts))
    log(f"Fertig in {(time.time() - t0) / 60:.1f} min -> {out}")
    for r in rows:
        print(f"  {r['suite']:<15} {r['metrik']:<26} {r['wert']} {r['einheit']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
