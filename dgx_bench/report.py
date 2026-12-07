#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime

import pandas as pd

from auswertung import (laeufe_liste, lade_leistung, lade_meta, lade_qualitaet, lcb_fenster,
                        model_order, modus_waehlen, pp_tp_paare, primaer, ram_je_knoten,
                        saettigung)

HERE = os.path.dirname(os.path.abspath(__file__))


def md_table(rows, headers):
    if not rows:
        return "_keine Daten_\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None or (isinstance(v, float) and pd.isna(v))
                                     else str(v) for v in r) + " |")
    return "\n".join(out) + "\n"


def f(v, nd=1):
    return "—" if v is None or pd.isna(v) else f"{v:.{nd}f}"


def sec_aufbau(meta, roh, modus):
    zeilen = []
    if meta:
        _, m0 = meta[-1]
        nodes = m0.get("nodes", [])
        hosts = ", ".join(n.get("hostname", n.get("ip", "?")) for n in nodes)
        zeilen.append(f"- {len(nodes)} DGX Spark ({hosts}), je **{ram_je_knoten(meta):.0f} GiB** "
                      f"Unified Memory (kleinster gemessener Wert).")
    modi = sorted(set(roh.loc[roh["nodes_used"] > 1, "parallel"])) if not roh.empty else []
    if modi:
        zeilen.append(f"- Mehrere Knoten gemessen als: {', '.join(x.upper() for x in modi)}. "
                      f"Die Modelltabellen zeigen **{modus.upper()}**"
                      + ("; der direkte Vergleich steht im Abschnitt TP gegen PP." if len(modi) > 1
                         else "."))
    if not roh.empty:
        wl = (roh.dropna(subset=["workload"]).groupby("workload")[["input_len", "output_len"]]
                 .first())
        txt = ", ".join(f"{w} (Eingabe {int(r['input_len'])} / Ausgabe {int(r['output_len'])})"
                        for w, r in wl.iterrows())
        concs = sorted(set(roh["max_concurrency"].dropna().astype(int)))
        zeilen.append(f"- Messung mit `vllm bench serve`, Workloads: {txt}; Concurrency "
                      f"{'/'.join(map(str, concs))}.")
    zeilen.append("- Leistung = Summe der GPU-Leistung aller beteiligten Knoten laut nvidia-smi, "
                  "nicht Steckdose.")
    return "\n".join(zeilen) + "\n"


def sec_overview(df):
    sat = saettigung(df)
    rows = []
    for m in model_order(df):
        d = df[df["model_label"] == m]
        base = d.iloc[0]
        lat = d[(d["max_concurrency"] == 1) & (d["workload"] == "chatbot")]
        st = d[(d["max_concurrency"] == sat) & (d["workload"] == "chatbot")]
        rows.append([m, base.get("quant", ""), f(base["weights_gib"], 1),
                     int(base["min_nodes"]) if pd.notna(base.get("min_nodes")) else "—",
                     ",".join(str(int(n)) for n in sorted(d["nodes_used"].unique())),
                     base.get("fp4_path", "") if isinstance(base.get("fp4_path"), str) else "—",
                     f(lat["output_throughput_tok_s"].max() if len(lat) else None, 1),
                     f(st["total_token_throughput_tok_s"].max() if len(st) else None, 0),
                     f(lat["median_ttft_ms"].min() if len(lat) else None, 0),
                     f(lat["median_tpot_ms"].min() if len(lat) else None, 1),
                     f(d["tokens_per_watt"].max(), 2), f(d["load_time_s"].min(), 0)])
    return md_table(rows, ["Modell", "Quant.", "Gewichte GiB", "min. Knoten", "gemessen",
                           "FP4-Pfad", "Decode tok/s (c1)", f"Gesamt tok/s (c{sat})",
                           "TTFT P50 ms", "TPOT P50 ms", "Tokens/W", "Ladezeit s"])


def sec_scaling(df):
    sat = saettigung(df)
    ok = df[df["workload"] == "chatbot"]
    alle_n = sorted(set(ok["nodes_used"].dropna().astype(int)))
    out = []
    for conc in sorted({1, sat}):
        d = ok[ok["max_concurrency"] == conc]
        rows = []
        for m in model_order(df):
            s = d[d["model_label"] == m]
            if s.empty:
                continue
            vals = {int(r["nodes_used"]): r["total_token_throughput_tok_s"]
                    for _, r in s.iterrows()}
            base_n = min(vals)
            base_v = vals[base_n]
            cells = [f"{vals[n]:.0f} ({vals[n] / base_v:.2f}x)" if n in vals and base_v else "—"
                     for n in alle_n]
            rows.append([m, f"{base_n} Knoten"] + cells)
        out.append(f"\n**Concurrency {conc}** – Tokens/s gesamt, in Klammern der Faktor "
                   f"gegenüber der kleinsten gemessenen Stufe:\n\n"
                   + md_table(rows, ["Modell", "Basis"] + [f"{n} Knoten" for n in alle_n]))
    return "".join(out)


def sec_pp_tp(paare):
    if paare.empty:
        return None
    rows, tp_win = [], 0
    keys = ["model_label", "nodes_used", "workload", "max_concurrency"]
    for k, g in paare.groupby(keys, sort=True):
        p = g.set_index("parallel")
        if not {"pp", "tp"}.issubset(p.index):
            continue
        vp = float(p.loc["pp", "total_token_throughput_tok_s"])
        vt = float(p.loc["tp", "total_token_throughput_tok_s"])
        tp_win += 1 if vt > vp else 0
        rows.append([k[0], int(k[1]), k[2], f"c{int(k[3])}", f"{vp:.1f}", f"{vt:.1f}",
                     f"{(vt / vp - 1) * 100:+.1f} %" if vp else "—",
                     f(p.loc["pp", "median_tpot_ms"], 1), f(p.loc["tp", "median_tpot_ms"], 1),
                     f(p.loc["pp", "cx7_xmit_gib"], 2), f(p.loc["tp", "cx7_xmit_gib"], 2)])
    if not rows:
        return None
    return (md_table(rows, ["Modell", "Knoten", "Workload", "Concurrency", "PP tok/s",
                            "TP tok/s", "TP gegenüber PP", "PP TPOT ms", "TP TPOT ms",
                            "PP RoCE GiB", "TP RoCE GiB"])
            + f"\nTP ist in {tp_win} von {len(rows)} direkt vergleichbaren Zellen schneller. "
              f"Verglichen wird nur, was in beiden Modi dieselbe Zelle ist.\n")


def sec_quality(q, df):
    if q.empty:
        return "_Keine Qualitätsdaten vorhanden._\n"
    models = [m for m in model_order(df) if m in set(q["modell"])]
    models += [m for m in sorted(q["modell"].unique()) if m not in models]
    rows = []
    for m in models:
        d = q[q["modell"] == m]

        def wert(s, k):
            r = d[(d["suite"] == s) & (d["metrik_name"] == k)]
            return r["wert"].max() if len(r) else None

        def pass1(su):
            r = d[(d["suite"] == su) & (d["metrik_name"] == "pass@1")]
            if r.empty or pd.isna(r["wert"].max()):
                return "—"
            txt = f(r["wert"].max(), 1)
            ges = r["n_aufgaben"].max()
            ang = wert(su, "angekommene_antworten")
            if ang is None:
                t = d[(d["suite"] == "diagnose") & (d["metrik_name"] == f"abgeschnitten_{su}")]
                ang = t["n_aufgaben"].max() if len(t) else None
            if ang is not None and pd.notna(ges) and pd.notna(ang) and ang < ges:
                txt += f" ⚠{int(ang)}/{int(ges)}"
            return txt

        def trunc(su):
            return f(wert("diagnose", f"abgeschnitten_{su}"), 1)

        nodes = d["nodes"].dropna().astype(str).iloc[0] if "nodes" in d and len(d) else "—"
        rows.append([m, nodes, pass1("livecodebench"), trunc("livecodebench"),
                     pass1("humaneval+"), trunc("humaneval+"), pass1("mbpp+"), trunc("mbpp+"),
                     f(wert("toolcalls", "hop_depth_max"), 0),
                     f(wert("toolcalls", "hop_depth_mean"), 2),
                     f(wert("toolcalls", "hop_depth_stdabw"), 2)])
    t = md_table(rows, ["Modell", "Knoten", "LiveCodeBench %", "abgeschn. %", "HumanEval+ %",
                        "abgeschn. %", "MBPP+ %", "abgeschn. %", "Hop-Depth max",
                        "Hop-Depth Mittel", "Hop-Depth Stdabw."])
    t += ("\n**⚠ n/m**: Von m gestellten Aufgaben kamen nur n Antworten an. Der Wert ist dann "
          "eine **Untergrenze** – fehlende Antworten zählen als nicht gelöst.\n\n"
          "**abgeschn. %**: Anteil der Antworten, die am Token-Limit endeten. Ein hoher Anteil "
          "macht Pass@1 ebenfalls zur Untergrenze; Denkmodelle sind stärker betroffen als knapp "
          "antwortende.\n")
    ohne = [m for m in model_order(df) if m not in set(q["modell"])]
    if ohne:
        t += f"\nOhne Qualitätsdaten in der Auswahl: {', '.join(ohne)}.\n"
    von, neu = lcb_fenster(q)
    if von:
        t += (f"\n**Kontamination.** LiveCodeBench-Fenster: Aufgaben ab {von}"
              + (f", neueste Aufgabe im Datensatz {neu}" if neu else "")
              + ". Modelle, die nach diesem Datum trainiert wurden, können die Aufgaben "
                "gesehen haben. Die Rangfolge bleibt aussagekräftig (gleiche Aufgaben, gleiche "
                "Bedingungen), der Absolutwert nicht. HumanEval und MBPP stammen aus 2021.\n")
    t += ("\n**Vergleichbarkeit.** Eigene Prompt- und Tokenlimits; die Werte sind ein Ranking "
          "unter diesen Bedingungen, kein Ersatz für offizielle Leaderboards.\n")
    return t


def sec_transfer(home):
    p = os.path.join(home, "transfer_log.csv")
    if not os.path.isfile(p):
        return "_transfer_log.csv nicht vorhanden._\n"
    t = pd.read_csv(p)
    for c in ("groesse_gib", "dauer_s", "durchsatz_mib_s"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    dl = t[t["phase"] == "download"]
    rp = t[t["phase"] == "replikation"]
    rows = []
    for m in sorted(set(dl["modell"]) | set(rp["modell"])):
        d, r = dl[dl["modell"] == m], rp[rp["modell"] == m]
        rows.append([m, f(d["groesse_gib"].max(), 1), f(d["dauer_s"].sum() / 60, 1),
                     d["status"].iloc[-1] if len(d) else "—",
                     f(r["dauer_s"].sum() / 60, 1) if len(r) else "—",
                     f(r["durchsatz_mib_s"].mean(), 0) if r["durchsatz_mib_s"].notna().any()
                     else "—", str(r["ziel_node"].nunique()) if len(r) else "0"])
    return md_table(rows, ["Modell", "GiB", "Download min", "Status", "Kopie min (Summe)",
                           "MiB/s", "Ziel-Knoten"])


def sec_ablauf(home, laeufe):
    fs = sorted(glob.glob(os.path.join(home, "logs", "*_ablauf.log")))
    if not fs:
        return "_Keine Ablaufprotokolle vorhanden._\n"
    muster = re.compile(r"fehlgeschlagen|Abbruch|übersprungen|FEHLER|LEER")
    rows = []
    for p in fs:
        mid = os.path.basename(p).replace("_ablauf.log", "")
        with open(p, errors="replace") as fh:
            treffer = [ln.strip() for ln in fh if muster.search(ln)
                       and (not laeufe or any(f"[{r}]" in ln for r in laeufe))]
        for ln in treffer[-3:]:
            rows.append([mid, ln[:220].replace("|", "\\|")])
    if not rows:
        return "Keine Auffälligkeiten in den Ablaufprotokollen.\n"
    return md_table(rows, ["Modell", "Eintrag (letzte drei Auffälligkeiten)"])


def sec_failures(roh):
    bad = roh[roh["status"] != "OK"] if not roh.empty else roh
    if bad.empty:
        return "Keine fehlgeschlagenen, übersprungenen oder unvollständigen Messungen.\n"
    rows = []
    for _, r in bad.iterrows():
        rows.append([r["model_label"],
                     int(r["nodes_used"]) if pd.notna(r["nodes_used"]) else "—",
                     r.get("parallel", ""), r.get("workload", "") if pd.notna(r.get("workload"))
                     else "—",
                     int(r["max_concurrency"]) if pd.notna(r["max_concurrency"]) else "—",
                     r["status"], str(r.get("error", ""))[:180].replace("|", "\\|")])
    return md_table(rows, ["Modell", "Knoten", "Modus", "Workload", "Concurrency", "Status",
                           "Grund"])


def main():
    ap = argparse.ArgumentParser(description="Report aus den Ergebnissen")
    ap.add_argument("--home", default=os.path.join(HERE, "ergebnisse"))
    ap.add_argument("--lauf", default="")
    ap.add_argument("--modus", default="auto", choices=["auto", "pp", "tp"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    laeufe = laeufe_liste(a.lauf)
    roh = lade_leistung(a.home, laeufe)
    q = lade_qualitaet(a.home, laeufe)
    if roh.empty and q.empty:
        sys.exit(f"Keine Ergebnisse in {os.path.join(a.home, 'results')}")
    modus = modus_waehlen(roh, a.modus)
    df = primaer(roh, modus)
    meta = lade_meta(a.home, laeufe)
    n_modelle = len(set(df["model_label"]) | set(q["modell"] if not q.empty else []))
    teile = [f"# Benchmark-Report: {n_modelle} Modelle auf DGX Spark\n",
             f"Erzeugt {datetime.now():%Y-%m-%d %H:%M}. Läufe: "
             f"{', '.join(laeufe) if laeufe else 'alle'}. Datenbasis: {len(roh)} Messzeilen, "
             f"davon {len(df)} gültig in der Auswertung ({modus.upper()}), "
             f"{len(q)} Qualitätszeilen.\n",
             "## Aufbau\n", sec_aufbau(meta, roh, modus)]
    if not df.empty:
        teile += ["## Gesamtübersicht\n", sec_overview(df),
                  "\n`FP4-Pfad` zeigt den Kernel, den vLLM gewählt hat: `flashinfer_cutlass` ist "
                  "echtes FP4-Rechnen, `marlin-weight-only` Dequantisierung im Kernel.\n",
                  "## Skalierung über die Knotenzahl\n", sec_scaling(df)]
    pt = sec_pp_tp(pp_tp_paare(roh))
    if pt:
        teile += ["## Tensor- gegen Pipeline-Parallel\n", pt]
    teile += ["## Coding-Qualität\n", sec_quality(q, df),
              "## Download und Verteilung\n", sec_transfer(a.home),
              "## Auffälligkeiten im Ablauf\n", sec_ablauf(a.home, laeufe),
              "## Übersprungene, fehlgeschlagene und unvollständige Messungen\n",
              sec_failures(roh)]
    doc = "\n".join(teile)
    out = a.out or os.path.join(a.home, "benchmark_report.md")
    with open(out, "w") as fh:
        fh.write(doc)
    print(f"  geschrieben: {out} ({len(doc)} Zeichen)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
