from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

NUM_COLS = ("output_throughput_tok_s", "total_token_throughput_tok_s", "prefill_throughput_tok_s",
            "median_ttft_ms", "p90_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p90_tpot_ms",
            "p99_tpot_ms", "tokens_per_watt", "power_mean_w_total", "power_peak_w_total",
            "mem_used_gib_per_node", "weights_gib", "max_concurrency", "nodes_used",
            "load_time_s", "kv_cache_reported_gib", "weights_gib_per_node", "min_nodes",
            "cx7_xmit_gib")
KEYS = ["model_label", "nodes_used", "workload", "max_concurrency"]


def laeufe_liste(text):
    return [x for x in (text or "").split(",") if x.strip()]


def lade_leistung(home, laeufe=None):
    files = sorted(glob.glob(os.path.join(home, "results", "dgxbench_*.csv")))
    if laeufe:
        files = [f for f in files
                 if os.path.basename(f)[len("dgxbench_"):-4] in set(laeufe)]
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, dtype={"parallel": str}) for f in files], ignore_index=True)
    for c in NUM_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["parallel"] = df.get("parallel", pd.Series(dtype=str)).fillna("-").astype(str)
    return df


def modus_waehlen(df, modus="auto"):
    if modus in ("pp", "tp"):
        return modus
    vals = set(df.loc[df["nodes_used"] > 1, "parallel"]) if not df.empty else set()
    if "pp" in vals or not vals:
        return "pp"
    return "tp"


def primaer(df, modus):
    if df.empty:
        return df
    d = df[(df["status"] == "OK")
           & ((df["nodes_used"] <= 1) | (df["parallel"] == modus))].copy()
    d["_ts"] = pd.to_datetime(d.get("timestamp"), errors="coerce")
    d = d.sort_values("_ts").drop_duplicates(subset=KEYS, keep="last")
    return d.drop(columns=["_ts"])


def pp_tp_paare(df):
    if df.empty:
        return pd.DataFrame()
    d = df[(df["status"] == "OK") & (df["nodes_used"] > 1)
           & (df["parallel"].isin(["pp", "tp"]))].copy()
    if d.empty:
        return d
    d["_ts"] = pd.to_datetime(d.get("timestamp"), errors="coerce")
    d = d.sort_values("_ts").drop_duplicates(subset=KEYS + ["parallel"], keep="last")
    n = d.groupby(KEYS)["parallel"].nunique()
    beide = n[n > 1].index
    if len(beide) == 0:
        return pd.DataFrame()
    return d.set_index(KEYS).loc[beide].reset_index().drop(columns=["_ts"])


def lade_qualitaet(home, laeufe=None):
    files = sorted(glob.glob(os.path.join(home, "results", "quality_*.csv")))
    if not files:
        return pd.DataFrame()
    q = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if laeufe and "run_id" in q.columns:
        q = q[q["run_id"].astype(str).isin(set(laeufe))]
    if q.empty:
        return q
    q["wert"] = pd.to_numeric(q["wert"], errors="coerce")
    q["n_aufgaben"] = pd.to_numeric(q["n_aufgaben"], errors="coerce")
    q["_ts"] = pd.to_datetime(q["timestamp"], errors="coerce", utc=True)
    q = (q.sort_values("_ts").drop_duplicates(subset=["modell", "suite", "metrik_name"],
                                               keep="last").drop(columns=["_ts"]))
    return q


def model_order(df):
    if df.empty:
        return []
    return list(df.groupby("model_label")["weights_gib"].max().sort_values().index)


def saettigung(df):
    concs = sorted(set(df["max_concurrency"].dropna().astype(int))) if not df.empty else []
    if not concs:
        return None
    return 32 if 32 in concs else max(concs)


def lade_meta(home, laeufe=None):
    out = []
    for p in sorted(glob.glob(os.path.join(home, "raw", "*", "run_meta.json"))):
        rid = os.path.basename(os.path.dirname(p))
        if laeufe and rid not in set(laeufe):
            continue
        try:
            with open(p) as fh:
                out.append((rid, json.load(fh)))
        except (OSError, ValueError):
            continue
    return out


def ram_je_knoten(meta, default=121.0):
    vals = [m.get("memtotal_gib") for _, m in meta if m.get("memtotal_gib")]
    return float(min(vals)) if vals else default


def lcb_fenster(q):
    if q.empty:
        return "", ""
    for d in q[q["suite"] == "livecodebench"]["detail"].dropna():
        a = re.search(r"contest_date >= ([0-9-]{10})", str(d))
        b = re.search(r"neueste Aufgabe ([0-9-]{10})", str(d))
        if a:
            return a.group(1), b.group(1) if b else ""
    return "", ""
