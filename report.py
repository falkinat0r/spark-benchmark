"""Generate one portable, offline HTML report. All user/model strings are escaped.
Styling follows the ADVANCED UNIBYTE Styleguide 2026: exact color values from the
color dataset, wordmark in 100 % black on a light background, AU Facit with a
system fallback. Model names are shown directly in every table."""
from html import escape
from pathlib import Path
from statistics import mean, median
import json

from economics import API_RATES, PRICE_URL, aggregate, load_config


def esc(x):
    return escape(str(x), quote=True)


def num(x, n=2):
    return "–" if x is None else f"{x:.{n}f}".replace(".", ",")


def avg(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return mean(values) if values else None


def med(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return median(values) if values else None


BRAND = '<p class="brand">ADVANCED UNIBYTE<span>GUT / ECHT / ANDERS</span></p>'

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#eef2f4;color:#003243;font:17px/1.55 "AU Facit","Segoe UI",system-ui,sans-serif;font-weight:300}
main{max-width:1180px;margin:auto;padding:2.2rem 1.4rem 5rem}header{border-top:6px solid #009bb8}
.brand{margin:0 0 .25rem;color:#000000;font-weight:600;letter-spacing:.02em}
.brand span{margin-left:.6em;font-weight:300;color:#003243;letter-spacing:.12em}
h1{font-size:clamp(2rem,4vw,3rem);line-height:1.04;margin:.7em 0 .35em;font-weight:600;color:#003243}
h2{font-size:1.45rem;margin-top:1.75em;font-weight:600;color:#003243}
h3{margin:.5rem 0;font-weight:600;color:#003243}
article,details{background:white;border:1px solid #688697;border-radius:8px;padding:.85rem 1rem;margin:.75rem 0}
summary{cursor:pointer;font-weight:600;color:#000000}
small{color:#003243}.scroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.5rem .65rem;text-align:left;border-bottom:1px solid #688697}
th{background:#85cddd;color:#000000;font-weight:600;vertical-align:bottom}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:1rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:28em;overflow:auto;background:#f1f5f5;padding:.75em}
.ok{color:#006fb9}.bad{color:#c90c0f}.warn{border-left:4px solid #ef7d00;padding-left:1rem}
a{color:#006fb9}code{font-size:.92em}footer{margin-top:2rem}
"""


def section_metrics(meta, rows):
    info, cfg = meta["case_index"], meta["settings"]
    keys = [k for k in cfg["keys"] if k != "decode"]
    models = list(meta["models"].keys())
    groups = sorted({info[k]["suite"] for k in keys})
    results, parts = {}, ['<h2>Qualität und Token-Effizienz</h2><p>Alle Versuche über alle Runden; '
        'jede Runde wiederholt dieselben Aufgaben. Die Tokenbilanz enthält auch falsche und am Limit '
        'beendete Antworten. Bei null Treffern, fehlenden Zählern oder unvollständiger Messung bleibt '
        'die jeweilige Quote offen.</p>'
        '<div class="scroll"><table><tr><th>Aufgaben</th><th>Modell</th><th>Gelöst / Soll</th>'
        '<th>Treffer</th><th>Output-Tokens / Lösung</th><th>Input + Output / Lösung</th></tr>']
    for group in [*groups, "Gesamt"]:
        gkeys = {k for k in keys if group == "Gesamt" or info[k]["suite"] == group}
        scheduled = len(gkeys) * cfg["rounds"]
        for m in models:
            rc = [r for r in rows if r["model"] == m and r["case"] in gkeys]
            d = aggregate(rc, scheduled, meta["costs"], m)
            results.setdefault(group, {})[m] = d
            hits = d["solved"]
            parts.append(f'<tr><td>{esc(group)}</td><td>{esc(m)}</td><td>{hits} / {scheduled}</td>'
                         f'<td>{num(100 * hits / scheduled if scheduled else None, 1)} %</td>'
                         f'<td>{num(d["output_per_solved"], 1)}</td>'
                         f'<td>{num(d["total_per_solved"], 1)}</td></tr>')
    parts.append('</table></div><h2>Antwortzeiten im Überblick</h2><p>Mittel- und Medianwert über alle '
                  'technisch abgeschlossenen Fachaufgaben, alle Runden. Die zusätzliche Decode-Probe ist '
                  'separat ausgewiesen. Je Tokenzahl und Promptlänge können die Werte stark schwanken.</p>'
                  '<div class="scroll"><table><tr><th>Modell</th><th>Anfragen</th><th>Ø TTFT (s)</th>'
                  '<th>Median TTFT (s)</th><th>Ø 1. Text (s)</th><th>Ø Fertig (s)</th>'
                  '<th>Median Fertig (s)</th><th>Ø Decode-Probe (tok/s)</th></tr>')
    for m in models:
        ok = [r for r in rows if r["model"] == m and r["status"] == "ok"]
        tasks = [r for r in ok if r["case"] != "decode"]
        probes = [r for r in ok if r["case"] == "decode"]
        d = results["Gesamt"][m]
        d.update(ttft_avg_s=avg(tasks, "ttft_s"), ttft_p50_s=med(tasks, "ttft_s"),
                 visible_avg_s=avg(tasks, "visible_s"), visible_p50_s=med(tasks, "visible_s"),
                 e2e_avg_s=avg(tasks, "e2e_s"), e2e_p50_s=med(tasks, "e2e_s"),
                 decode_probe_avg_tps=avg(probes, "decode_tps"), decode_probe_p50_tps=med(probes, "decode_tps"))
        parts.append(f'<tr><td>{esc(m)}</td><td>{len(tasks)}</td><td>{num(d["ttft_avg_s"])}</td>'
                     f'<td>{num(d["ttft_p50_s"])}</td><td>{num(d["visible_avg_s"])}</td>'
                     f'<td>{num(d["e2e_avg_s"])}</td><td>{num(d["e2e_p50_s"])}</td>'
                     f'<td>{num(d["decode_probe_avg_tps"], 1)}</td></tr>')
    parts.append('</table></div><h2>Lokale Kosten je Million Tokens</h2><p>Modellrechnung für aktive '
                  'Inferenzphasen, alle bewerteten Versuche über alle Runden. Input zählt alle gesendeten '
                  'Prompt-Tokens beim beobachteten Cache-Mix. Ausgabe umfasst die von Ollama gezählten '
                  'generierten Tokens. Laden, Leerlauf, sonstige Laufzeit und Personal sind ausgeklammert.</p>')
    config = meta["costs"]
    if config is None:
        parts.append('<p>Lokale Eurobeträge offen. Tarif und gemittelte Steckdosenleistung je Modell und '
                     'Phase in kosten.vorlage.json eintragen. Mit report.py nachträglich berechenbar.</p>')
    else:
        scope = "Strom und anteilige Hardware" if config["hardware_eur"] is not None else "Strom"
        parts.append(f'<p>Ansatz: {scope} · Strompreis {num(config["eur_per_kwh"],4)} €/kWh. '
                     'Ein Strich kennzeichnet fehlende Angaben oder Messwerte.</p>')
    parts.append('<div class="scroll"><table><tr><th>Modell</th><th>€/Mio. Input</th><th>€/Mio. Output</th></tr>')
    for m in models:
        d = results["Gesamt"][m]
        parts.append(f'<tr><td>{esc(m)}</td><td>{num(d["input_eur_per_m"],4)}</td>'
                     f'<td>{num(d["output_eur_per_m"],4)}</td></tr>')
    parts.append('</table></div>')
    return "".join(parts), results


def render(out: Path, meta, rows, suffix=""):
    cases = meta["case_index"]
    cfg = meta["settings"]
    keys = cfg["keys"]
    models = list(meta["models"].keys())
    parts = ['<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" '
             'content="width=device-width,initial-scale=1"><title>Qwen auf der DGX Spark · '
             'ADVANCED UNIBYTE</title>'
             f'<style>{STYLE}</style><main><header>{BRAND}<h1>Qwen auf der DGX Spark</h1></header>',
             f'<p>{esc(meta["profile"])} · {cfg["rounds"]} Runde(n) · Kontext {cfg["num_ctx"]} · '
             f'Thinking {esc(cfg["thinking"])} · Ollama {esc(meta["version"].get("version"))} · '
             f'{esc(meta["utc"][:10])} UTC</p>']
    if not meta["complete"] or any(r["status"] == "error" for r in rows):
        parts.append('<p class="warn"><b>Eingeschränkt auswertbar.</b> Abbruch oder technischer Fehler. '
                     'Sollzahl, Status und Rohdaten prüfen.</p>')
    details = [m["details"] for m in meta["models"].values()]
    quants = [d.get("quantization_level") for d in details]
    if not all(quants) or len(set(quants)) != 1:
        parts.append('<p class="warn">Quantisierung unterscheidet sich oder ist unbekannt. '
                     'Der Vergleich gilt für diese konkreten Konfigurationen.</p>')
    parts.append('<h2>Fachaufgaben</h2><p>Bestanden bei vollständiger, richtiger Antwort. '
                 'Alle vorgesehenen Versuche stehen im Nenner. Die Aufgabe zur Ausgaberate zählt separat.</p><div class="pair">')
    total = sum(k != "decode" for k in keys) * cfg["rounds"]
    for m in models:
        rc = [r for r in rows if r["model"] == m and r["case"] != "decode"]
        hits = sum(r.get("passed") is True for r in rc)
        parts.append(f'<article><h3>Modell {esc(m)}</h3><b>{hits} / {total} bestanden</b><br>'
                     f'{len(rc)} Versuche protokolliert · {sum(r["status"] == "error" for r in rc)} technische Fehler'
                     f' · {sum(r.get("done_reason") == "length" for r in rc)} am Ausgabelimit</article>')
    parts.append('</div>')
    metrics_html, summary = section_metrics(meta, rows)
    parts.append(metrics_html)
    parts.append('<h2>Wie schnell war die Antwort?</h2><p>Mittelwert je Aufgabe und Modell über alle '
                 'technisch abgeschlossenen Runden, einschließlich falscher Antworten. TTFT ist die Zeit '
                 'bis zum ersten empfangenen Chunk mit Thinking- oder Antwortinhalt, einschließlich '
                 'Leerzeichen. Der erste sichtbare Text ist der erste empfangene Antwort-Chunk mit '
                 'lesbarem Inhalt. Zeiten in Sekunden.</p>'
                 '<div class="scroll"><table><tr><th>Aufgabe</th><th>Modell</th><th>Gemessen</th>'
                 '<th>Ø TTFT (s)</th><th>Ø 1. Text (s)</th><th>Ø Fertig (s)</th>'
                 '<th>Ø Eingabe<br>Tokens</th><th>Ø Ausgabe<br>Tokens</th><th>Ø Decode<br>tok/s</th></tr>')
    for key in keys:
        for m in models:
            rc = [r for r in rows if r["model"] == m and r["case"] == key and r["status"] == "ok"]
            parts.append(f'<tr><td>{esc(cases[key]["title"])}</td><td>{esc(m)}</td><td>{len(rc)}</td>')
            for field, decimals in [("ttft_s", 2), ("visible_s", 2), ("e2e_s", 2), ("prompt_eval_count", 1),
                                     ("eval_count", 1), ("decode_tps", 1)]:
                parts.append(f'<td>{num(avg(rc, field), decimals)}</td>')
            parts.append('</tr>')
    parts.append('</table></div><p><small>Die Decode-Probe fordert einen langen Text an und endet bei 128 '
                 'Tokens oder einem früheren Modellstopp. Tok/s zählen die vom Server gemeldeten Ausgabetokens. '
                 'Im Modus default kann darin Thinking enthalten sein.</small></p>')
    if "long" in keys and "short" in keys:
        parts.append('<details><summary>Was kostet das längere Change-Register?</summary>'
                     '<p>Beide Register verlangen dasselbe Ergebnis. Median der vom Server gemeldeten '
                     'Werte, alle Runden. Ein Strich bedeutet, dass der Server keinen auswertbaren Wert geliefert hat.</p>'
                     '<div class="scroll"><table><tr><th>Register</th><th>Modell</th><th>Prompt-Tokens</th>'
                     '<th>Aus Cache</th><th>Prefill (s)</th><th>Ungecachte tok/s</th></tr>')
        for key in ["short", "long"]:
            for m in models:
                rc = [r for r in rows if r["model"] == m and r["case"] == key and r["status"] == "ok"]
                ns = med(rc, "prompt_eval_duration")
                parts.append(f'<tr><td>{esc(cases[key]["title"])}</td><td>{esc(m)}</td>'
                             f'<td>{num(med(rc, "prompt_eval_count"), 1)}</td>'
                             f'<td>{num(med(rc, "prompt_eval_cached_count"), 1)}</td>'
                             f'<td>{num(ns / 1e9 if ns is not None else None)}</td>'
                             f'<td>{num(med(rc, "prefill_tps"), 1)}</td></tr>')
        parts.append('</table></div></details>')
    by_key = {(r["case"], r["round"], r["model"]): r for r in rows}
    pair_lines = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            diffs = []
            for key in keys:
                if key == "decode":
                    continue
                for round_i in range(1, cfg["rounds"] + 1):
                    ra = by_key.get((key, round_i, models[i]), {})
                    rb = by_key.get((key, round_i, models[j]), {})
                    if ra.get("passed") and rb.get("passed"):
                        diffs.append(ra["e2e_s"] - rb["e2e_s"])
            if not diffs:
                continue
            d = median(diffs)
            faster = models[i] if d <= 0 else models[j]
            pair_lines.append(f'<tr><td>{esc(models[i])} − {esc(models[j])}</td><td>{len(diffs)} / {total}</td>'
                              f'<td>{num(d)}</td><td>{esc(faster)}</td></tr>')
    if pair_lines:
        parts.append('<h2>Wer war schneller?</h2><p>Mediane Zeitdifferenz der Endzeit je Modellpaar, nur bei '
                     'Fachaufgaben, die beide gelöst haben, über alle Runden. Δt ist die Endzeit des zuerst '
                     'genannten Modells minus die des zweiten; negative Werte bedeuten, dass das zuerst '
                     'genannte Modell früher fertig war.</p>'
                     '<div class="scroll"><table><tr><th>Modellpaar</th><th>Beide gelöst</th>'
                     '<th>Δt (s)</th><th>Früher fertig</th></tr>' + "".join(pair_lines) + '</table></div>')
    parts.append('<h2>Antworten vergleichen</h2>')
    for key in keys:
        parts.append(f'<details><summary>{esc(cases[key]["title"])}</summary><details><summary>Aufgabenstellung</summary>'
                     f'<pre>{esc(cases[key]["prompt"])}</pre></details>')
        for i in range(1, cfg["rounds"] + 1):
            parts.append(f'<h3>Runde {i}</h3><div class="pair">')
            for m in models:
                r = by_key.get((key, i, m))
                if not r:
                    parts.append(f'<article>{esc(m)} · Versuch fehlt</article>')
                    continue
                css = "bad" if r["status"] == "error" or r.get("passed") is False else "ok"
                parts.append(f'<article><b>{esc(m)}</b><pre>{esc(r.get("answer",""))}</pre>'
                             f'<b class="{css}">{esc(r["detail"])}</b> · '
                             f'{esc(r.get("done_reason","–"))}</article>')
            parts.append('</div>')
        parts.append('</details>')
    parts.append('<details><summary>Messumgebung und Modell-Details aufdecken</summary>')
    parts.append('<p>Die Inferenz läuft ausschließlich lokal über Ollama. Ollama nutzt als Inferenz-Backend '
                 'den internen GGML/llama.cpp-Stack; es wird keine externe API aufgerufen. Die '
                 '<code>ollama ps</code>-Ausgabe kann deshalb auf den GGML-Backend verweisen.</p>')
    for m in models:
        model = meta["models"][m]
        parts.append(f'<p><b>{esc(m)}</b> · '
                     f'{esc(model["details"].get("quantization_level","unbekannt"))} '
                     f'<br><code>{esc(model["tag"]["digest"])}</code></p>')
        blocks = [b for b in meta["blocks"] if b["model"] == m]
        if blocks:
            b = blocks[0]["resident"]
            def gib(k):
                return num(b[k] / 2**30, 1) if isinstance(b.get(k), (int, float)) else "–"
            parts.append(f'<p>Ollama nach dem ersten Warm-up: size {gib("size")} GiB, '
                         f'size_vram {gib("size_vram")} GiB, Kontext {esc(b.get("context_length","–"))}. '
                         'Beide Größen stammen aus /api/ps und dürfen bei Unified Memory nicht addiert werden.</p>')
            parts.append(f'<pre>{esc(blocks[0]["ollama_ps"])}</pre>')
    parts.append('<h3>Vergleichspreis Cloud-API</h3><p>Alibaba Cloud Model Studio · Singapur, '
                 'International · On-Demand ohne Cache-Rabatt · USD pro Million Tokens · 07.12.2026.</p>')
    for m in models:
        if m in API_RATES:
            i, o = API_RATES[m]
            parts.append(f'<p>{esc(m)} · Input {num(i)} USD · Output {num(o)} USD</p>')
    parts.append(f'<p><a href="{PRICE_URL}">Anbietertarife</a></p>')
    parts.append(f'<pre>{esc(json.dumps(meta["host"], ensure_ascii=False, indent=2))}</pre>'
                 f'<p>{esc(meta["note"])}</p></details>'
                 f'<footer>{BRAND}<p>Lokaler Einzelbenutzer-Test auf einer Maschine. Die Aufgaben sind '
                 'die Einheit der fachlichen Auswertung. Wiederholungen messen Streuung auf denselben '
                 'Aufgaben; Mittelwerte und Mediane laufen über alle Runden.</p></footer></main></html>')
    (out / f"report{suffix}.html").write_text("".join(parts), encoding="utf-8")
    (out / f"summary{suffix}.json").write_text(json.dumps(
        {"suite_aggregate": summary, "rounds": cfg["rounds"], "models": models,
         "cost_config": meta["costs"], "complete": meta["complete"],
         "cloud_usd_per_m_input_output": API_RATES, "price_date": "2026-12-07"},
        indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Kosten nachtragen, ohne Inferenz zu wiederholen.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--costs", type=Path, required=True)
    opt = parser.parse_args()
    meta = json.loads((opt.run / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (opt.run / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    meta["costs"] = load_config(opt.costs, list(meta["models"].keys()))
    render(opt.run, meta, rows, "-kosten")
    print(opt.run / "report-kosten.html")
