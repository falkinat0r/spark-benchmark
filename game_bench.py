#!/usr/bin/env python3
"""Zweite Benchmarkaufgabe: das Single-File-Spiel „AU-Astro-Defender“.

Jedes Modell erzeugt je Runde aus demselben Prompt dasselbe Spiel
(Temperatur 0, Seed 42, ohne Thinking). Der Bericht (report.html) vergleicht
pro Modell Gesamtzeit, Token-Rate, Token-Summe, Codezeilen und eine
Anforderungs-Checkliste; die erzeugten Spiele werden unter games/ abgelegt
und lassen sich direkt aus dem Bericht öffnen.

Einzelbefehl:  python3 game_bench.py
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from statistics import mean, median
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODELS = ["qwen3.6:27b", "qwen3.8:27b", "qwen4:35b-a3b"]
CONTEXT = 8192
ROOT = Path(__file__).resolve().parent

GAME_PROMPT = """
Baue mir ein Spiel in einer einzigen HTML-Datei. Name: „AU-Astro-Defender“:
Ein kleines Raumschiff am unteren Rand, ich steuere es mit den Pfeiltasten
und schieße mit der Leertaste. Von oben kommen Asteroiden. Zeig Punkte und
drei Leben an. Wenn die Leben weg sind, gibt es einen Neustart-Knopf.
Dunkler Weltraum-Look, flüssige Animation, keine externen Bibliotheken.
Gib das Spiel als eine vollständige HTML-Datei in genau einem HTML-Codeblock
aus, ohne weiteren Text davor oder danach.
"""

CHECKS = [
    ("canvas", "Spielfläche als <canvas>", r"<canvas[\s>]"),
    ("anim", "Animation per requestAnimationFrame", r"requestanimationframe"),
    ("left", "Steuerung: Pfeiltaste links", r"arrowleft"),
    ("right", "Steuerung: Pfeiltaste rechts", r"arrowright"),
    ("shoot", "Schießen mit der Leertaste", r"space|keycode\s*===?\s*32"),
    ("asteroids", "Asteroiden fallen von oben", r"asteroid"),
    ("score", "Punkte werden angezeigt", r"punk|score"),
    ("lives", "Leben werden angezeigt", r"leben|life|lives"),
    ("restart", "Neustart-Knopf nach Game Over", r"restart|neu\s*(?:start|spielen)|location\.reload"),
]
NO_EXTERNAL = r"<script[^>]+src\s*=|<link[^>]+href\s*=\s*[\"']https?|https?://"


class Ollama:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}/api/"

    def request(self, route, body=None):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = Request(self.base + route, data=data, headers={"Content-Type": "application/json"})
        try:
            return urlopen(req, timeout=1800)
        except HTTPError as e:
            raise RuntimeError(f"{route} HTTP {e.code}: {e.read(2000).decode(errors='replace')}") from e

    def call(self, route, body=None):
        with self.request(route, body) as r:
            data = json.load(r)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data

    def chat(self, model, prompt, budget):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "stream": True, "keep_alive": "10m", "options": {
                    "num_ctx": CONTEXT, "num_predict": budget, "temperature": 0, "seed": 42},
                "think": False}
        chunks = []
        first = visible = None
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
                content = msg.get("content", "")
                if first is None and content:
                    first = now
                if visible is None and content.strip():
                    visible = now
                chunks.append(content)
                if chunk.get("done"):
                    final, elapsed = chunk, now
                    break
        if final is None:
            raise RuntimeError("Stream ohne Abschlussobjekt.")
        row = {k: final.get(k) for k in ("done_reason", "load_duration", "total_duration",
               "prompt_eval_count", "eval_count", "eval_duration")}
        row.update(answer="".join(chunks).strip(), first_output_s=first, ttft_s=first,
                   visible_s=visible, e2e_s=elapsed)
        n, ns = row["eval_count"], row["eval_duration"]
        row["decode_tps"] = n * 1e9 / ns if n is not None and ns and ns > 0 else None
        return row


def extract_html(answer):
    """Längsten HTML-Codeblock herauslösen; sonst Volltext, wenn HTML vorliegt."""
    blocks = [b.strip() for b in re.findall(r"```[a-zA-Z]*\n?(.*?)```", answer, re.S) if b.strip()]
    html_blocks = [b for b in blocks if re.search(r"<!doctype\s+html|<html", b, re.I)]
    if html_blocks:
        return max(html_blocks, key=len), "codeblock"
    if blocks:
        return max(blocks, key=len), "codeblock"
    if re.search(r"<!doctype\s+html|<html", answer, re.I):
        return answer.strip(), "volltext"
    return answer.strip(), "unbekannt"


def run_checks(html):
    res = {key: bool(re.search(pattern, html, re.I)) for key, _, pattern in CHECKS}
    res["single"] = not bool(re.search(NO_EXTERNAL, html, re.I))
    return res


def num(x, n=2):
    return "–" if x is None else f"{x:.{n}f}".replace(".", ",")


def avg(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return mean(values) if values else None


def safe_name(model):
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eef2f4;color:#003243;font:17px/1.55 "AU Facit","Segoe UI",system-ui,sans-serif;font-weight:300}
main{max-width:1180px;margin:auto;padding:2.2rem 1.4rem 5rem}header{border-top:6px solid #009bb8}
.brand{margin:0 0 .25rem;color:#000000;font-weight:600;letter-spacing:.02em}
.brand span{margin-left:.6em;font-weight:300;color:#003243;letter-spacing:.12em}
h1{font-size:clamp(2rem,4vw,3rem);line-height:1.04;margin:.7em 0 .35em;font-weight:600;color:#003243}
h2{font-size:1.45rem;margin-top:1.75em;font-weight:600;color:#003243}
article,details{background:white;border:1px solid #688697;border-radius:8px;padding:.85rem 1rem;margin:.75rem 0}
summary{cursor:pointer;font-weight:600;color:#000000}
small{color:#003243}.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.5rem .65rem;text-align:left;border-bottom:1px solid #688697}
th{background:#85cddd;color:#000000;font-weight:600;vertical-align:bottom}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:28em;overflow:auto;background:#f1f5f5;padding:.75em}
.best{font-weight:600;color:#006fb9}.err{color:#c90c0f}
a{color:#006fb9}code{font-size:.92em}footer{margin-top:2rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:1rem}
.card{background:white;border:1px solid #688697;border-radius:8px;padding:.85rem 1rem}
.card h3{margin:.2rem 0 .5rem}
.card dl{margin:0}.card dt{color:#003243;font-size:.9rem}.card dd{margin:.1rem 0 .7rem;font-weight:600}
.ok{color:#006fb9}.warn{color:#ef7d00}
"""


def render(out, meta, rows):
    models = meta["models"]
    checks_all = [k for k, _, _ in CHECKS] + ["single"]
    best_e2e = best_tps = None
    by_model = {}
    for m in models:
        rc = [r for r in rows if r["model"] == m and r["status"] == "ok"]
        by_model[m] = rc
        e2e, tps = avg(rc, "e2e_s"), avg(rc, "decode_tps")
        if e2e is not None and (best_e2e is None or e2e < best_e2e[1]):
            best_e2e = (m, e2e)
        if tps is not None and (best_tps is None or tps > best_tps[1]):
            best_tps = (m, tps)
    parts = ['<!DOCTYPE html><html lang="de"><head><meta charset="utf-8">'
             '<meta name="viewport" content="width=device-width,initial-scale=1">'
             f'<title>{escape(meta["title"])}</title><style>{STYLE}</style></head><body><main>'
             '<p class="brand">ADVANCED UNIBYTE<span>GUT / ECHT / ANDERS</span></p>'
             f'<h1>{escape(meta["title"])}</h1>'
             f'<p>{escape(meta["subtitle"])}</p>']
    parts.append('<h2>Aufgabe</h2><article><pre>' + escape(GAME_PROMPT.strip()) + '</pre></article>')
    # Übersicht
    parts.append('<h2>Vergleich über alle Runden</h2><p>Mittelwerte je Modell. „Beste“ Werte: '
                 'schnellste Gesamtzeit und höchste Token-Rate.</p><div class="scroll"><table>'
                 '<tr><th>Modell</th><th>Ø Gesamtzeit (s)</th><th>Ø Erster Text (s)</th>'
                 '<th>Ø Decode (Token/s)</th><th>Ø Output-Tokens</th><th>Ø Input + Output</th>'
                 '<th>Ø Codezeilen</th><th>Anforderungen (Ø erfüllt)</th></tr>')
    for m in models:
        rc = by_model[m]
        if not rc:
            parts.append(f'<tr><td>{escape(m)}</td><td class="err">Fehler</td>' + '<td></td>' * 7 + '</tr>')
            continue
        e2e, tps = avg(rc, "e2e_s"), avg(rc, "decode_tps")
        total = [r["prompt_eval_count"] + r["eval_count"] for r in rc
                 if r.get("prompt_eval_count") and r.get("eval_count")]
        checks_hit = [sum(1 for k in checks_all if r["checks"].get(k)) for r in rc]
        best_e = ' class="best"' if best_e2e and best_e2e[0] == m and e2e is not None else ""
        best_t = ' class="best"' if best_tps and best_tps[0] == m and tps is not None else ""
        parts.append(f'<tr><td>{escape(m)}</td>'
                     f'<td{best_e}>{num(e2e, 1)}</td><td>{num(avg(rc, "visible_s"), 1)}</td>'
                     f'<td{best_t}>{num(tps, 1)}</td><td>{num(avg(rc, "eval_count"), 0)}</td>'
                     f'<td>{num(mean(total), 0) if total else "–"}</td>'
                     f'<td>{num(avg(rc, "code_lines"), 0)}</td>'
                     f'<td>{num(mean(checks_hit), 1)} / {len(checks_all)}</td></tr>')
    parts.append('</table></div>')
    # Detail je Runde
    parts.append('<h2>Alle Runden im Detail</h2><p>Je Runde ein frischer Chat pro Modell. '
                 '„Spiel öffnen“ zeigt die gespeicherte Datei im lokalen Browser.</p>')
    for m in models:
        parts.append(f'<h3 style="margin:.8rem 0 .3rem">{escape(m)}</h3><div class="scroll"><table>'
                     '<tr><th>Runde</th><th>Gesamtzeit (s)</th><th>Erster Text (s)</th>'
                     '<th>TTFT (s)</th><th>Decode (Token/s)</th><th>Input-Tokens</th>'
                     '<th>Output-Tokens</th><th>Abschluss</th><th>Codezeilen</th><th>Spiel</th></tr>')
        for r in sorted((x for x in rows if x["model"] == m), key=lambda x: x["round"]):
            if r["status"] == "error":
                parts.append(f'<tr><td>{r["round"]}</td><td colspan="9" class="err">'
                             f'{escape(r["detail"])}</td></tr>')
                continue
            parts.append(f'<tr><td>{r["round"]}</td><td>{num(r["e2e_s"], 1)}</td>'
                         f'<td>{num(r["visible_s"], 1)}</td><td>{num(r["ttft_s"], 2)}</td>'
                         f'<td>{num(r["decode_tps"], 1)}</td><td>{r.get("prompt_eval_count") or "–"}</td>'
                         f'<td>{r.get("eval_count") or "–"}</td><td>{escape(r["done_reason"])}</td>'
                         f'<td>{r["code_lines"]}</td><td><a href="{escape(r["file"])}">Spiel öffnen</a>'
                         f' ({escape(r["method"])})</td></tr>')
        parts.append('</table></div>')
    # Checkliste
    parts.append('<h2>Anforderungs-Checkliste</h2><p>Automatische Stichproben aus dem gespeicherten '
                 'Code (Großschreibung egal). Eine erfüllte Zeile ist kein Nachweis der '
                 'Gesamtqualität – das Spiel am besten selbst öffnen.</p><div class="scroll"><table>'
                 '<tr><th>Anforderung</th>')
    parts += [f'<th>{escape(m)}</th>' for m in models] + ['</tr>']
    for key, label, _ in CHECKS:
        parts.append(f'<tr><td>{escape(label)}</td>')
        for m in models:
            hits = [r for r in by_model[m] if r.get("checks", {}).get(key)]
            parts.append(f'<td>{"✓" * len(hits) or "–"} ({len(hits)}/{len(by_model[m])})</td>')
        parts.append('</tr>')
    ext = [r for m in models for r in by_model[m] if not r.get("checks", {}).get("single")]
    parts.append(f'<tr><td>Eine Datei, keine externen Bibliotheken</td>')
    for m in models:
        ok = sum(1 for r in by_model[m] if r.get("checks", {}).get("single"))
        parts.append(f'<td>{"✓" * ok or "–"} ({ok}/{len(by_model[m])})</td>')
    parts.append('</tr></table></div>')
    # Karten je Modell
    parts.append('<h2>Ergebniskarten</h2><div class="grid">')
    for m in models:
        rc = by_model[m]
        parts.append(f'<div class="card"><h3>{escape(m)}</h3><dl>')
        if rc:
            parts += [f'<dt>Median Gesamtzeit</dt><dd>{num(median([r["e2e_s"] for r in rc]), 1)} s</dd>',
                      f'<dt>Median Decode-Rate</dt><dd>{num(median([r["decode_tps"] for r in rc]), 1)} Token/s</dd>',
                      f'<dt>Größte Datei</dt><dd>{max(r["code_lines"] for r in rc)} Zeilen</dd>']
        else:
            parts.append('<dt>Fehler</dt><dd>kein gültiger Lauf</dd>')
        parts.append('</dl></div>')
    parts.append('</div>')
    s = meta["settings"]
    parts.append(f'<footer><small>{len(rows)} Messungen · {s["rounds"]} Runden · '
                 f'Kontext {s["num_ctx"]} Tokens · Limit {s["budget"]} Output-Tokens · '
                 f'Temperatur {s["temperature"]} · Seed {s["seed"]} · ohne Thinking · '
                 f'{escape(", ".join(models))} · {escape(meta["utc"][:16])} UTC</small>'
                 + (f'<br><small>Hinweis: {escape(meta["note"])}</small>' if meta["note"] else '')
                 + '</footer></main></body></html>')
    (out / "report.html").write_text("".join(parts), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Coding-Aufgabe „AU-Astro-Defender“: "
                                            "Spiele der Modelle in einem HTML-Bericht vergleichen.")
    p.add_argument("--models", nargs="+", default=MODELS, metavar="MODELL")
    p.add_argument("--rounds", type=int, default=3, help="Messrunden (Standard 3)")
    p.add_argument("--budget", type=int, default=6144,
                   help="gemeinsames Ausgabelimit; vollständige Spiele brauchen rund 4.000 bis 6.000 Output-Tokens")
    p.add_argument("--out", type=Path, help="neues, noch nicht existierendes Verzeichnis")
    p.add_argument("--port", type=int, default=11434, help="lokaler Ollama-Port auf der Spark")
    p.add_argument("--note", default="", help="z.B. DGX-OS-Build, Powerprofil, weitere Last")
    opt = p.parse_args()
    if opt.rounds < 1 or not 256 <= opt.budget <= 8000 or not opt.models:
        raise ValueError("Mindestens eine Runde, ein Ausgabelimit von 256 bis 8000 und ein Modell wählen.")
    api = Ollama(opt.port)
    version = api.call("version")
    installed = {m["name"] for m in api.call("tags")["models"]}
    missing = [m for m in opt.models if m not in installed]
    if missing:
        raise ValueError("Lokal fehlende Tags: " + ", ".join(missing))
    out = opt.out or Path("results") / ("game-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    meta = {"title": "AU-Astro-Defender: Coding-Vergleich",
            "subtitle": "Dasselbe Single-File-Spiel von jedem Modell: Wer liefert das lauffähige "
                        "Ergebnis in welcher Zeit, mit welcher Token-Rate und welchem Umfang?",
            "models": opt.models, "utc": datetime.now(timezone.utc).isoformat(), "note": opt.note,
            "ollama": version,
            "settings": {"num_ctx": CONTEXT, "temperature": 0, "seed": 42, "budget": opt.budget,
                         "rounds": opt.rounds, "models": opt.models},
            "source_sha256": {f: __import__("hashlib").sha256((ROOT / f).read_bytes()).hexdigest()
                              for f in ("game_bench.py",)}}
    rows, warmed = [], set()
    try:
        for rep in range(opt.rounds):
            for m in opt.models:
                if m not in warmed:
                    print(f"Warm-up {m} …", flush=True)
                    api.chat(m, "Gib nur das Wort OK aus.", 8)
                    warmed.add(m)
                print(f"Runde {rep+1}/{opt.rounds} · {m} · AU-Astro-Defender …", flush=True)
                row = dict(model=m, round=rep+1, status="ok")
                try:
                    row.update(api.chat(m, GAME_PROMPT, opt.budget))
                    if row["done_reason"] not in ("stop", "length"):
                        raise RuntimeError(f"Unerwarteter Abschluss: {row['done_reason']}")
                    html, method = extract_html(row["answer"])
                    row.update(method=method, code_lines=len(html.splitlines()),
                               checks=run_checks(html))
                    if row["done_reason"] == "length":
                        row["detail"] = "Ausgabelimit erreicht – Spiel evtl. unvollständig"
                    elif method != "codeblock":
                        row["detail"] = f"Antwort ohne klaren Codeblock ({method})"
                    else:
                        row["detail"] = "vollständiges Ergebnis"
                    games = out / "games" / safe_name(m)
                    games.mkdir(parents=True, exist_ok=True)
                    fname = f"runde-{row['round']}.html"
                    (games / fname).write_text(html, encoding="utf-8")
                    row["file"] = "games/" + safe_name(m) + "/" + fname
                except (OSError, ValueError, RuntimeError) as e:
                    row.update(status="error", detail=str(e))
                rows.append(row)
                with (out / "raw.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if row["status"] == "ok":
                    print(f"  {row['detail']} · {row['code_lines']} Zeilen · "
                          f"erster Text {row['visible_s']:.2f} s · fertig {row['e2e_s']:.2f} s · "
                          f"{row['decode_tps']:.1f} Token/s", flush=True)
                else:
                    print("  FEHLER: " + row["detail"], flush=True)
        meta["complete"] = True
    finally:
        (out / "manifest.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if rows:
            render(out, meta, rows)
        print(f"Bericht: {out / 'report.html'}", flush=True)
    return int(any(r["status"] == "error" for r in rows))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, URLError, ValueError, RuntimeError, KeyError) as err:
        sys.exit(f"Benchmark abgebrochen: {err}")
