"""Workload-dependent active inference costs and quality-adjusted token usage."""
import json
import math
from pathlib import Path

API_RATES = {"qwen3.6:27b": (0.60, 3.60), "qwen4:35b-a3b": (0.06, 0.36), "qwen3.8:27b": (0.50, 3.00)}
PRICE_URL = "https://www.alibabacloud.com/help/en/model-studio/model-pricing"


def number(value, name):
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name}: nichtnegative endliche Zahl oder null angeben.")
    return value


def load_config(path, models):
    if path is None:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    number(data["eur_per_kwh"], "eur_per_kwh")
    price = number(data["hardware_eur"], "hardware_eur")
    hours = number(data["productive_lifetime_hours"], "productive_lifetime_hours")
    if (price is None) != (hours is None) or hours == 0:
        raise ValueError("Hardwarepreis und positive produktive Lebensdauer gemeinsam angeben oder beide null lassen.")
    for m in models:
        for phase in ["prefill_w", "decode_w"]:
            w = number(data["models"][m][phase], phase)
            if w == 0:
                raise ValueError("Watt muss positiv sein, bei unbekannter Leistung null eintragen.")
    return data


def aggregate(rows, expected, config=None, model=None):
    """No flattering efficiency ratios when tokens or scheduled attempts are missing."""
    hits = sum(r.get("passed") is True for r in rows)
    d = {"attempts": len(rows), "scheduled":expected, "solved":hits}
    for side, count, duration, watts in [
            ("input", "prompt_eval_count", "prompt_eval_duration", "prefill_w"),
            ("output", "eval_count", "eval_duration", "decode_w")]:
        complete = (expected > 0 and len(rows) == expected and
                    all(r.get("status") == "ok" and type(r.get(count)) is int and r[count] >= 0 for r in rows))
        tokens = sum(r[count] for r in rows) if complete else None
        d[side + "_tokens"] = tokens
        d[side + "_per_solved"] = tokens / hits if tokens is not None and hits else None
        rate = None
        if config and tokens and all(type(r.get(duration)) is int and r[duration] >= 0 for r in rows):
            seconds = sum(r[duration] for r in rows) / 1e9
            tariff, power = config["eur_per_kwh"], config["models"][model][watts]
            if seconds > 0 and tariff is not None and power is not None:
                hourly = tariff * power / 1000
                if config["hardware_eur"] is not None:
                    hourly += config["hardware_eur"] / config["productive_lifetime_hours"]
                rate = 1e6 * seconds * hourly / (3600 * tokens)
        d[side + "_eur_per_m"] = rate
    a, b = d["input_per_solved"], d["output_per_solved"]
    d["total_per_solved"] = a + b if a is not None and b is not None else None
    return d
