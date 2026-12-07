"""Generate one portable, offline HTML report. All user/model strings are escaped."""
from html import escape
from pathlib import Path
from statistics import median
import json

from economics import API_RATES, PRICE_URL, aggregate, load_config


def esc(x):
    return escape(str(x), quote=True)


def num(x, n=2):
    return "–" if x is None else f"{x:.{n}f}".replace(".", ",")


def med(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return median(values) if values else None


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#152e3b;font:17px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:2.2rem 1.4rem 5rem}header{border-top:6px solid #09725c}
h1{font-size:clamp(2rem,4vw,3rem);line-height:1.04;margin:.7em 0 .35em}h2{font-size:1.45rem;margin-top:1.75em}
h3{margin:.5rem 0}article,details{background:white;border:1px solid #c8d6d9;border-radius:8px;padding:.85rem 1rem;margin:.75rem 0}
summary{cursor:pointer;font-weight:650}small{color:#405a67}.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:.5rem .65rem;text-align:left;border-bottom:1px solid #c8d6d9}th{background:#e2eceb;vertical-align:bottom}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:1rem}
pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:28em;overflow:auto;background:#f1f5f5;padding:.75em}
.ok{color:#006248}.bad{color:#9e342b}.warn{border-left:4px solid #aa5b0d;padding-left:1rem}
code{font-size:.92em}button{font:inherit}footer{margin-top:2rem;color:#405a67}
"""


def section_metrics(meta, rows):
    info, cfg = meta["case_index"], meta["settings"]
    keys = [k for k in cfg["keys"] if k != "decode"]
    groups = sorted({info[k]["suite"] for k in keys})
    results, parts = {}, ['<h2>Qualität und Token-Effizienz</h2><p>Erstversuch je unterschiedlicher '
        'Aufgabe. Die Tokenbilanz enthält auch falsche und am Limit beendete Antworten. Bei null Treffern, '
        'fehlenden Zählern oder unvollständiger Messung bleibt die jeweilige Quote offen.</p>'
        '<div class="scroll"><table><tr><th>Aufgaben</th><th>Modell</th><th>Gelöst / Soll</th>'
        '<th>Treffer</th><th>Output-Tokens / Lösung</th><th>Input + Output / Lösung</th></tr>']
    for group in [*groups, "Gesamt"]:
        gkeys = {k for k in keys if group == "Gesamt" or info[k]["suite"] == group}
        for m, a in sorted(meta["aliases"].items(), key=lambda pair: pair[1]):
            rc = [r for r in rows if r["model"] == m and r["case"] in gkeys and r["round"] == 1]
            d = aggregate(rc, len(gkeys), meta["costs"], m)
            results.setdefault(group, {})[a] = d
            hits = d["solved"]
            parts.append(f'<tr><td>{esc(group)}</td><td>{a}</td><td>{hits} / {len(gkeys)}</td>'
                         f'<td>{num(100*hits/len(gkeys),1)} %</td><td>{num(d["output_per_solved"],1)}</td>'
                         f'<td>{num(d["total_per_solved"],1)}</td></tr>')
    parts.append('</table></div><h2>Antwortzeiten im Überblick</h2><p>Median über technisch '
                 'abgeschlossene Fachaufgaben der ersten Runde. Die zusätzliche Decode-Probe ist separat '
                 'ausgewiesen. Je Tokenzahl und Promptlänge können die Werte stark schwanken.</p>'
                 '<div class="scroll"><table><tr><th>Modell</th><th>Anfragen</th><th>TTFT (s)</th>'
                 '<th>1. sichtbarer Text (s)</th><th>Fertig (s)</th><th>Decode-Probe (tok/s)</th></tr>')
    for a in "AB":
        firsts = [r for r in rows if r["alias"] == a and r["round"] == 1 and r["status"] == "ok"]
        tasks = [r for r in firsts if r["case"] != "decode"]
        probes = [r for r in rows if r["alias"] == a and r["case"] == "decode" and r["status"] == "ok"]
        d = results["Gesamt"][a]
        d.update(ttft_p50_s=med(tasks, "ttft_s"), visible_p50_s=med(tasks,"visible_s"),
                 e2e_p50_s=med(tasks, "e2e_s"), decode_probe_p50_tps=med(probes, "decode_tps"))
        parts.append(f'<tr><td>{a}</td><td>{len(tasks)}</td><td>{num(d["ttft_p50_s"])}</td>'
                     f'<td>{num(d["visible_p50_s"])}</td><td>{num(d["e2e_p50_s"])}</td>'
                     f'<td>{num(d["decode_probe_p50_tps"],1)}</td></tr>')
    parts.append('</table></div><h2>Lokale Kosten je Million Tokens</h2><p>Modellrechnung für aktive '
                 'Inferenzphasen, alle fachlichen Erstversuche. Input zählt alle gesendeten Prompt-Tokens '
                 'beim beobachteten Cache-Mix. Ausgabe umfasst die von Ollama gezählten generierten Tokens. '
                 'Laden, Leerlauf, sonstige Laufzeit und Personal sind ausgeklammert.</p>')
    config = meta["costs"]
    if config is None:
        parts.append('<p>Lokale Eurobeträge offen. Tarif und gemittelte Steckdosenleistung je Modell und '
                     'Phase in kosten.vorlage.json eintragen. Mit report.py nachträglich berechenbar.</p>')
    else:
        scope = "Strom und anteilige Hardware" if config["hardware_eur"] is not None else "Strom"
        parts.append(f'<p>Ansatz: {scope} · Strompreis {num(config["eur_per_kwh"],4)} €/kWh. '
                     'Ein Strich kennzeichnet fehlende Angaben oder Messwerte.</p>')
    parts.append('<div class="scroll"><table><tr><th>Modell</th><th>€/Mio. Input</th><th>€/Mio. Output</th></tr>')
    for a, d in results["Gesamt"].items():
        parts.append(f'<tr><td>{a}</td><td>{num(d["input_eur_per_m"],4)}</td>'
                     f'<td>{num(d["output_eur_per_m"],4)}</td></tr>')
    parts.append('</table></div>')
    return "".join(parts), results


def render(out: Path, meta, rows, suffix=""):
    cases = meta["case_index"]
    cfg = meta["settings"]
    keys = cfg["keys"]
    parts = ['<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" '
             'content="width=device-width,initial-scale=1"><title>Qwen auf der DGX Spark</title>'
             f'<style>{STYLE}</style><main><header><h1>Qwen auf der DGX Spark</h1></header>',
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
    for a in ["A", "B"]:
        rc = [r for r in rows if r["alias"] == a and r["case"] != "decode"]
        hits = sum(r.get("passed") is True for r in rc)
        parts.append(f'<article><h3>Modell {a}</h3><b>{hits} / {total} bestanden</b><br>'
                     f'{len(rc)} Versuche protokolliert · {sum(r["status"] == "error" for r in rc)} technische Fehler'
                     f' · {sum(r.get("done_reason") == "length" for r in rc)} am Ausgabelimit</article>')
    parts.append('</div>')
    metrics_html, summary = section_metrics(meta, rows)
    parts.append(metrics_html)
    parts.append('<h2>Wie schnell war die Antwort?</h2><p>Median je Aufgabe und Modell über technisch '
                 'abgeschlossene Anfragen, einschließlich falscher Antworten. TTFT ist die Zeit bis zum ersten empfangenen Chunk mit Thinking- oder Antwortinhalt, einschließlich Leerzeichen. Der erste sichtbare Text ist der '
                 'erste empfangene Antwort-Chunk mit lesbarem Inhalt. Zeiten in Sekunden.</p>'
                 '<div class="scroll"><table><tr><th>Aufgabe</th><th>Modell</th><th>Gemessen</th>'
                 '<th>TTFT (s)</th><th>1. sichtbarer Text</th><th>Fertig</th><th>Eingabe<br>Tokens</th><th>Ausgabe<br>Tokens</th>'
                 '<th>Decode<br>tok/s</th></tr>')
    for key in keys:
        for a in ["A", "B"]:
            rc = [r for r in rows if r["alias"] == a and r["case"] == key and r["status"] == "ok"]
            parts.append(f'<tr><td>{esc(cases[key]["title"])}</td><td>{a}</td><td>{len(rc)}</td>')
            for field, decimals in [("ttft_s", 2), ("visible_s", 2), ("e2e_s", 2), ("prompt_eval_count", 1),
                                     ("eval_count", 1), ("decode_tps", 1)]:
                parts.append(f'<td>{num(med(rc,field), decimals)}</td>')
            parts.append('</tr>')
    parts.append('</table></div><p><small>Die Decode-Probe fordert einen langen Text an und endet bei 128 '
                 'Tokens oder einem früheren Modellstopp. Tok/s zählen die vom Server gemeldeten Ausgabetokens. '
                 'Im Modus default kann darin Thinking enthalten sein.</small></p>')
    if "long" in keys and "short" in keys:
        parts.append('<details><summary>Was kostet das längere Change-Register?</summary>'
                     '<p>Beide Register verlangen dasselbe Ergebnis. Median der vom Server gemeldeten '
                     'Werte. Ein Strich bedeutet, dass der Server keinen auswertbaren Wert geliefert hat.</p>'
                     '<div class="scroll"><table><tr><th>Register</th><th>Modell</th><th>Prompt-Tokens</th>'
                     '<th>Aus Cache</th><th>Prefill (s)</th><th>Ungecachte tok/s</th></tr>')
        for key in ["short", "long"]:
            for a in "AB":
                rc = [r for r in rows if r["alias"] == a and r["case"] == key and r["status"] == "ok"]
                ns = med(rc, "prompt_eval_duration")
                parts.append(f'<tr><td>{esc(cases[key]["title"])}</td><td>{a}</td>'
                             f'<td>{num(med(rc,"prompt_eval_count"),1)}</td>'
                             f'<td>{num(med(rc,"prompt_eval_cached_count"),1)}</td>'
                             f'<td>{num(ns/1e9 if ns is not None else None)}</td>'
                             f'<td>{num(med(rc,"prefill_tps"),1)}</td></tr>')
        parts.append('</table></div></details>')
    by_key = {(r["case"], r["round"], r["alias"]): r for r in rows}
    pairs = []
    for key in keys:
        for i in range(1, cfg["rounds"]+1):
            a, b = [by_key.get((key, i, x), {}) for x in "AB"]
            if a.get("passed") and b.get("passed"):
                pairs.append(b["e2e_s"] - a["e2e_s"])
    if pairs:
        parts.append(f'<p>Für die <b>{len(pairs)} von {total} Aufgabenpaaren</b>, die beide gelöst haben, '
                     f'liegt die mediane Zeitdifferenz B minus A bei <b>{num(median(pairs))} s</b>. '
                     'Ein positiver Wert bedeutet, dass A bei diesen Paaren früher fertig war.</p>')
    parts.append('<h2>Antworten vergleichen</h2>')
    for key in keys:
        parts.append(f'<details><summary>{esc(cases[key]["title"])}</summary><details><summary>Aufgabenstellung</summary>'
                     f'<pre>{esc(cases[key]["prompt"])}</pre></details>')
        for i in range(1, cfg["rounds"] + 1):
            parts.append(f'<h3>Runde {i}</h3><div class="pair">')
            for a in "AB":
                r = by_key.get((key, i, a))
                if not r:
                    parts.append(f'<article>Modell {a} · Versuch fehlt</article>')
                    continue
                css = "bad" if r["status"] == "error" or r.get("passed") is False else "ok"
                parts.append(f'<article><b>Modell {a}</b><pre>{esc(r.get("answer",""))}</pre>'
                             f'<b class="{css}">{esc(r["detail"])}</b> · '
                             f'{esc(r.get("done_reason","–"))}</article>')
            parts.append('</div>')
        parts.append('</details>')
    parts.append('<details><summary>Modellnamen und Messumgebung aufdecken</summary>')
    for name in sorted(meta["models"], key=meta["aliases"].get):
        model = meta["models"][name]
        parts.append(f'<p><b>{esc(meta["aliases"][name])} · {esc(name)}</b> · '
                     f'{esc(model["details"].get("quantization_level","unbekannt"))} '
                     f'<br><code>{esc(model["tag"]["digest"])}</code></p>')
        blocks = [b for b in meta["blocks"] if b["model"] == name]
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
    for name in meta["models"]:
        if name in API_RATES:
            i, o = API_RATES[name]
            parts.append(f'<p>{esc(name)} · Input {num(i)} USD · Output {num(o)} USD</p>')
    parts.append(f'<p><a href="{PRICE_URL}">Anbietertarife</a></p>')
    parts.append(f'<pre>{esc(json.dumps(meta["host"], ensure_ascii=False, indent=2))}</pre>'
                 f'<p>{esc(meta["note"])}</p></details><footer>Lokaler Einzelbenutzer-Test auf einer '
                 'Maschine. Die Aufgaben sind die Einheit der fachlichen Auswertung. Wiederholungen messen '
                 'Streuung auf denselben Aufgaben.</footer></main></html>')
    (out / f"report{suffix}.html").write_text("".join(parts), encoding="utf-8")
    (out / f"summary{suffix}.json").write_text(json.dumps(
        {"first_attempt_by_suite": summary, "cost_config": meta["costs"], "aliases": meta["aliases"],
         "complete": meta["complete"], "cloud_usd_per_m_input_output": API_RATES, "price_date":"2026-12-07"},
        indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Kosten nachtragen, ohne Inferenz zu wiederholen.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--costs", type=Path, required=True)
    opt = parser.parse_args()
    meta = json.loads((opt.run / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (opt.run / "raw.jsonl").read_text(encoding="utf-8").splitlines()]
    meta["costs"] = load_config(opt.costs, meta["models"])
    render(opt.run, meta, rows, "-kosten")
    print(opt.run / "report-kosten.html")
