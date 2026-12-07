#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from auswertung import (laeufe_liste, lade_leistung, lade_meta, lade_qualitaet, model_order,
                        modus_waehlen, pp_tp_paare, primaer, ram_je_knoten, saettigung)

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#dedcd6"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2", "#c9a227", "#d64a7a"]
ASSETS = ""

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.8,
})


def ncolor(n):
    return PALETTE[(int(n) - 1) % len(PALETTE)]


def nlabel(n):
    return f"{int(n)} Knoten"


def style(ax, title="", xlabel="", ylabel="", grid_axis="y"):
    if title:
        ax.set_title(title, color=INK, fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, axis=grid_axis, alpha=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(ASSETS, exist_ok=True)
    p = os.path.join(ASSETS, name)
    fig.savefig(p, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  geschrieben: {name}")
    return p


def hatch_for(quant):
    return "///" if str(quant).upper().startswith("FP8") else ""


def bar_labels(ax, bars, fmt="{:.0f}"):
    for b in bars:
        h = b.get_height()
        if h is None or pd.isna(h) or h == 0:
            continue
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), ha="center",
                    va="bottom", fontsize=7.5, color=INK2, xytext=(0, 2),
                    textcoords="offset points")


def knoten(d):
    return sorted(set(d["nodes_used"].dropna().astype(int)))


def gruppenbalken(ax, d, models, spalte, fmt, quant_hatch=True):
    present = knoten(d)
    w = 0.8 / max(1, len(present))
    for i, n in enumerate(present):
        sub = d[d["nodes_used"] == n].set_index("model_label")
        vals = [sub[spalte].get(m, float("nan")) for m in models]
        xs = [x + (i - (len(present) - 1) / 2) * w for x in range(len(models))]
        bars = ax.bar(xs, vals, w * 0.92, color=ncolor(n), label=nlabel(n), edgecolor=SURFACE,
                      linewidth=1.4)
        if quant_hatch:
            for b, m in zip(bars, models):
                if hatch_for(sub["quant"].get(m, "")):
                    b.set_hatch("///")
        bar_labels(ax, bars, fmt)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=28, ha="right", fontsize=9)
    ax.set_xlim(-0.6, len(models) - 0.4)
    return present


def fig_token_gen(df, modus, wl="chatbot"):
    d = df[(df["max_concurrency"] == 1) & (df["workload"] == wl)]
    if d.empty:
        return None
    models = [m for m in model_order(df) if m in set(d["model_label"])]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    present = gruppenbalken(ax, d, models, "output_throughput_tok_s", "{:.1f}")
    style(ax, "Token-Generation, ein Nutzer (Concurrency 1)", "", "Tokens/s je Stream")
    ax.legend(frameon=False, ncol=len(present), loc="upper right")
    fig.text(0.01, -0.06, f"Workload {wl}. Mehrere Knoten: {modus.upper()}. Schraffur = FP8. "
                          f"Nur gemessene Konfigurationen.", fontsize=8, color=INK2)
    return save(fig, "token_gen_throughput_by_model.png")


def fig_concurrency(df, modus, wl="chatbot"):
    d = df[df["workload"] == wl]
    if d.empty:
        return None
    models = [m for m in model_order(df) if m in set(d["model_label"])]
    concs = sorted(set(d["max_concurrency"].dropna().astype(int)))
    ncol = min(4, len(models))
    nrow = (len(models) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.9 * nrow), sharex=True,
                             squeeze=False)
    for k, m in enumerate(models):
        ax = axes[k // ncol][k % ncol]
        sub = d[d["model_label"] == m]
        for n in knoten(sub):
            s = sub[sub["nodes_used"] == n].sort_values("max_concurrency")
            ax.plot(s["max_concurrency"], s["total_token_throughput_tok_s"], marker="o",
                    markersize=5, linewidth=2, color=ncolor(n), label=nlabel(n),
                    markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(concs)
        ax.set_xticklabels([str(c) for c in concs])
        ax.minorticks_off()
        ax.set_title(m, fontsize=9.5, color=INK, loc="left")
        ax.grid(True, alpha=0.5)
        ax.set_axisbelow(True)
    for k in range(len(models), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    h, lab = [], []
    for a in axes.flat:
        for x, y in zip(*a.get_legend_handles_labels()):
            if y not in lab:
                h.append(x)
                lab.append(y)
    fig.legend(h, lab, frameon=False, ncol=len(lab), loc="upper right",
               bbox_to_anchor=(0.99, 1.02))
    fig.suptitle(f"Gesamtdurchsatz über die Concurrency-Stufen ({modus.upper()})", x=0.01,
                 ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.supxlabel("gleichzeitige Anfragen", fontsize=10, color=INK2)
    fig.supylabel("Tokens/s gesamt", fontsize=10, color=INK2)
    fig.tight_layout(rect=[0.01, 0.01, 1, 0.96])
    return save(fig, "aggregate_throughput_by_concurrency.png")


def fig_latency(df, modus, wl="chatbot"):
    d = df[(df["max_concurrency"] == 1) & (df["workload"] == wl)]
    if d.empty:
        return None
    models = [m for m in model_order(df) if m in set(d["model_label"])]
    present = knoten(d)
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4.2, 0.52 * len(models) + 2.2)), sharey=True)
    off = {n: (i - (len(present) - 1) / 2) * 0.24 for i, n in enumerate(present)}
    for ax, (met, lab) in zip(axes, [("ttft", "Time to First Token"),
                                     ("tpot", "Time Per Output Token")]):
        for n in present:
            sub = d[d["nodes_used"] == n].set_index("model_label")
            for yi, m in enumerate(models):
                p50 = sub[f"median_{met}_ms"].get(m, float("nan"))
                p90 = sub[f"p90_{met}_ms"].get(m, float("nan"))
                p99 = sub[f"p99_{met}_ms"].get(m, float("nan"))
                if pd.isna(p50):
                    continue
                y = yi + off[n]
                if not pd.isna(p99):
                    ax.plot([p50, p99], [y, y], color=ncolor(n), linewidth=2, alpha=0.45,
                            zorder=2, solid_capstyle="round")
                if not pd.isna(p90):
                    ax.plot([p90, p90], [y - 0.09, y + 0.09], color=ncolor(n), linewidth=1.6,
                            alpha=0.9, zorder=3)
                ax.plot([p50], [y], marker="o", markersize=8, color=ncolor(n),
                        markeredgecolor=SURFACE, markeredgewidth=1.6, zorder=4,
                        label=nlabel(n) if yi == 0 else None)
                anchor = p99 if not pd.isna(p99) else p50
                ax.annotate(f"{p50:,.0f}".replace(",", "."), (anchor, y), fontsize=7.5,
                            color=INK2, va="center", ha="left", xytext=(8, 0),
                            textcoords="offset points")
        ax.set_xscale("log")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels(models, fontsize=9)
        ax.set_ylim(-0.7, len(models) - 0.3)
        ax.invert_yaxis()
        style(ax, lab, "ms (log)", "", grid_axis="x")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=len(present), loc="upper right",
               bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Latenz bei Concurrency 1 ({modus.upper()})", x=0.01, ha="left", fontsize=13,
                 fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Punkt = P50, Kerbe = P90, Linienende = P99.", fontsize=8, color=INK2)
    fig.tight_layout(rect=[0.01, 0.03, 1, 0.94])
    return save(fig, "ttft_tpot_percentiles.png")


def fig_memory(df, ram):
    d = df[(df["max_concurrency"] == 1) & (df["workload"] == "chatbot")]
    if d.empty or d["mem_used_gib_per_node"].isna().all():
        return None
    models = [m for m in model_order(df) if m in set(d["model_label"])]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    present = gruppenbalken(ax, d, models, "mem_used_gib_per_node", "{:.0f}", quant_hatch=False)
    ax.axhline(ram, color=INK2, linestyle="--", linewidth=1.2, alpha=0.8)
    ax.annotate(f"{ram:.0f} GiB Unified Memory je DGX", (len(models) - 0.5, ram), ha="right",
                va="bottom", fontsize=8.5, color=INK2)
    style(ax, "Belegter Speicher je Knoten", "", "GiB je Knoten")
    ax.legend(frameon=False, ncol=len(present), loc="upper left")
    return save(fig, "memory_per_node_by_config.png")


def fig_scaling(df, modus, wl="chatbot"):
    conc = saettigung(df)
    d = df[(df["workload"] == wl) & (df["max_concurrency"] == conc)]
    if d.empty:
        return None
    fig, ax = plt.subplots(figsize=(9, 6))
    plotted, maxn = 0, 1
    for m in model_order(df):
        s = d[d["model_label"] == m].sort_values("nodes_used")
        if len(s) < 2:
            continue
        base_n = s["nodes_used"].iloc[0]
        base_v = s["total_token_throughput_tok_s"].iloc[0]
        if not base_v or pd.isna(base_v):
            continue
        xs = s["nodes_used"].tolist()
        ys = (s["total_token_throughput_tok_s"] / base_v).tolist()
        maxn = max(maxn, int(max(xs)))
        ax.plot(xs, ys, marker="o", markersize=7, linewidth=2, color=ncolor(base_n),
                markeredgecolor=SURFACE, markeredgewidth=1.4, alpha=0.95)
        ax.annotate(f" {m}", (xs[-1], ys[-1]), fontsize=8.5, color=INK2, va="center")
        plotted += 1
    if not plotted:
        plt.close(fig)
        return None
    ideal = list(range(1, maxn + 1))
    ax.plot(ideal, ideal, linestyle="--", linewidth=1.4, color=INK2, alpha=0.7,
            label="ideal linear")
    ax.set_xticks(ideal)
    ax.set_xlim(0.85, maxn + 0.9)
    style(ax, f"Skalierung über die Knotenzahl ({modus.upper()}, Concurrency {conc})", "Knoten",
          "Faktor gegenüber der kleinsten Stufe")
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, -0.03, "Farbe = kleinste gemessene Stufe des Modells; sie ist die Basis.",
             fontsize=8, color=INK2)
    return save(fig, "scaling_efficiency_nodes.png")


def fig_tokens_per_watt(df, wl="chatbot"):
    conc = saettigung(df)
    d = df[(df["workload"] == wl) & (df["max_concurrency"] == conc)]
    d = d[d["tokens_per_watt"].notna()]
    if d.empty:
        return None
    best = (d.sort_values("tokens_per_watt", ascending=False)
             .groupby("model_label", as_index=False).first()
             .sort_values("tokens_per_watt", ascending=False))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(range(len(best)), best["tokens_per_watt"], 0.62,
                  color=[ncolor(n) for n in best["nodes_used"]], edgecolor=SURFACE,
                  linewidth=1.4)
    for b, q in zip(bars, best["quant"]):
        if hatch_for(q):
            b.set_hatch("///")
    bar_labels(ax, bars, "{:.2f}")
    ax.set_xticks(range(len(best)))
    ax.set_xticklabels(best["model_label"], rotation=28, ha="right", fontsize=9)
    ax.set_xlim(-0.6, len(best) - 0.4)
    style(ax, f"Tokens je Watt (beste Stufe, Concurrency {conc})", "", "Tokens/s je Watt")
    present = knoten(best)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=ncolor(n)) for n in present],
              [nlabel(n) for n in present], frameon=False, ncol=len(present),
              loc="upper right", title="beste Stufe")
    fig.text(0.01, -0.06, "Leistung = Summe der GPU-Leistung aller beteiligten Knoten laut "
                          "nvidia-smi (nicht Steckdose).", fontsize=8, color=INK2)
    return save(fig, "tokens_per_watt_by_model.png")


def fig_pp_tp(paare, wl="chatbot"):
    if paare.empty:
        return None
    d = paare[paare["workload"] == wl]
    if d.empty:
        return None
    conc = saettigung(d)
    d = d[d["max_concurrency"] == conc]
    piv = d.pivot_table(index=["model_label", "nodes_used"], columns="parallel",
                        values="total_token_throughput_tok_s")
    if not {"pp", "tp"}.issubset(piv.columns):
        return None
    piv = piv.dropna()
    piv["faktor"] = piv["tp"] / piv["pp"]
    piv = piv.sort_values("faktor")
    labels = [f"{m} ({int(n)} Kn.)" for m, n in piv.index]
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.45 * len(piv) + 1.8)))
    cols = [PALETTE[1] if f >= 1 else PALETTE[0] for f in piv["faktor"]]
    ax.barh(range(len(piv)), piv["faktor"] - 1, left=1, color=cols, height=0.6)
    for y, f in enumerate(piv["faktor"]):
        ax.annotate(f"{f:.2f}x", (f, y), fontsize=8, color=INK2, va="center",
                    ha="left" if f >= 1 else "right", xytext=(4 if f >= 1 else -4, 0),
                    textcoords="offset points")
    ax.axvline(1, color=INK2, linewidth=1)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(labels, fontsize=9)
    style(ax, f"Tensor- gegen Pipeline-Parallel (Concurrency {conc})", "TP / PP Gesamtdurchsatz",
          "", grid_axis="x")
    fig.text(0.01, -0.1, "Nur Zellen, die in beiden Modi gemessen wurden. Rechts von 1 ist TP "
                          "schneller.", fontsize=8, color=INK2)
    return save(fig, "tp_vs_pp.png")


QUAL_SERIES = [("livecodebench", "LiveCodeBench"), ("humaneval+", "HumanEval+"),
               ("mbpp+", "MBPP+")]


def fig_quality(q, df):
    if q.empty:
        return None
    d = q[q["metrik_name"] == "pass@1"]
    if d.empty:
        return None
    models = [m for m in model_order(df) if m in set(d["modell"])] or sorted(d["modell"].unique())
    models += [m for m in sorted(d["modell"].unique()) if m not in models]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    w = 0.26
    for i, (suite, lab) in enumerate(QUAL_SERIES):
        sub = d[d["suite"] == suite].set_index("modell")
        vals = [sub["wert"].get(m, float("nan")) for m in models]
        xs = [x + (i - 1) * w for x in range(len(models))]
        bars = ax.bar(xs, vals, w * 0.92, color=PALETTE[i], label=lab, edgecolor=SURFACE,
                      linewidth=1.4)
        bar_labels(ax, bars, "{:.1f}")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=28, ha="right", fontsize=9)
    ax.set_xlim(-0.6, len(models) - 0.4)
    style(ax, "", "", "Pass@1 (%)")
    ax.set_ylim(0, max(105, ax.get_ylim()[1] * 1.06))
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              borderaxespad=0)
    ax.set_title("Coding-Qualität: Pass@1", color=INK, fontsize=12, fontweight="bold",
                 loc="left", pad=34)
    fig.text(0.01, -0.06, "Farbe = Suite. Untergrenzen (⚠/abgeschnitten) stehen im Report.",
             fontsize=8, color=INK2)
    return save(fig, "coding_quality_by_model.png")


def fig_quality_vs_speed(q, df, wl="chatbot"):
    if q.empty or df.empty:
        return None
    sel = q[(q["suite"] == "livecodebench") & (q["metrik_name"] == "pass@1")]
    yl = "LiveCodeBench Pass@1 (%)"
    if sel["wert"].dropna().empty:
        sel = q[(q["suite"] == "humaneval+") & (q["metrik_name"] == "pass@1")]
        yl = "HumanEval+ Pass@1 (%)"
    lcb = sel.set_index("modell")["wert"]
    spd = df[(df["max_concurrency"] == 1) & (df["workload"] == wl)]
    best = (spd.sort_values("output_throughput_tok_s", ascending=False)
               .groupby("model_label", as_index=False).first())
    punkte = []
    for _, r in best.iterrows():
        y = lcb.get(r["model_label"], float("nan"))
        if not pd.isna(y):
            punkte.append((float(r["output_throughput_tok_s"]), float(y), int(r["nodes_used"]),
                           float(r["weights_gib"]), r["model_label"]))
    if not punkte:
        return None
    fig, ax = plt.subplots(figsize=(10, 7))
    yspan = max(p[1] for p in punkte) - min(p[1] for p in punkte) or 1.0
    mindest = yspan * 0.045
    xmin, xmax = min(p[0] for p in punkte), max(p[0] for p in punkte)
    belegt = []
    for x, y, n, w, m in sorted(punkte, key=lambda t: -t[1]):
        ax.scatter(x, y, s=max(60, w * 3.2), color=ncolor(n), edgecolor=SURFACE, linewidth=2,
                   alpha=0.92, zorder=3)
        ly = y
        while any(abs(ly - b) < mindest for b in belegt):
            ly -= mindest
        belegt.append(ly)
        if abs(ly - y) > 1e-9:
            ax.plot([x, x], [y, ly], color=GRID, linewidth=0.8, zorder=2)
        rechts = x > xmin + 0.66 * ((xmax - xmin) or 1.0)
        ax.annotate(f"{m}  " if rechts else f"  {m}", (x, ly), fontsize=9, color=INK2,
                    va="center", ha="right" if rechts else "left", zorder=4)
    present = sorted({p[2] for p in punkte})
    ax.legend(handles=[plt.Line2D([], [], marker="o", linestyle="", markersize=9,
                                  markerfacecolor=ncolor(n), markeredgecolor=SURFACE,
                                  label=nlabel(n)) for n in present],
              frameon=False, loc="lower right", title="schnellste Stufe")
    style(ax, "Qualität gegen Geschwindigkeit", "Token-Generation (Tokens/s, ein Nutzer)", yl,
          grid_axis="both")
    fig.text(0.01, -0.04, "Punktgröße = Gewichte in GiB. Oben rechts ist besser.", fontsize=8,
             color=INK2)
    return save(fig, "quality_vs_speed_scatter.png")


def main():
    global ASSETS
    ap = argparse.ArgumentParser(description="Grafiken aus den Ergebnissen")
    ap.add_argument("--home", default=os.path.join(HERE, "ergebnisse"))
    ap.add_argument("--lauf", default="")
    ap.add_argument("--modus", default="auto", choices=["auto", "pp", "tp"])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ASSETS = a.out or os.path.join(a.home, "grafiken")
    laeufe = laeufe_liste(a.lauf)
    roh = lade_leistung(a.home, laeufe)
    modus = modus_waehlen(roh, a.modus)
    df = primaer(roh, modus)
    q = lade_qualitaet(a.home, laeufe)
    ram = ram_je_knoten(lade_meta(a.home, laeufe))
    print(f"  Datenbasis: {len(df)} Messzeilen ({modus.upper()}), "
          f"{df['model_label'].nunique() if not df.empty else 0} Modelle, "
          f"Qualität: {len(q)} Zeilen")
    jobs = []
    if not df.empty:
        jobs += [(fig_token_gen, (df, modus)), (fig_concurrency, (df, modus)),
                 (fig_latency, (df, modus)), (fig_memory, (df, ram)),
                 (fig_scaling, (df, modus)), (fig_tokens_per_watt, (df,)),
                 (fig_pp_tp, (pp_tp_paare(roh),))]
    jobs += [(fig_quality, (q, df)), (fig_quality_vs_speed, (q, df))]
    made = 0
    for fn, args in jobs:
        try:
            if fn(*args):
                made += 1
            else:
                print(f"  übersprungen: {fn.__name__} (keine passenden Daten)")
        except Exception as e:
            print(f"  FEHLER in {fn.__name__}: {type(e).__name__}: {e}")
    print(f"  {made} Grafiken in {ASSETS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
