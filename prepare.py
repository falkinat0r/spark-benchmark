"""Freeze an English, stratified public benchmark subset for offline reuse."""
import argparse
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "mmlu": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be",
             "data/test-00000-of-00001.parquet"),
    "human": ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
              "openai_humaneval/test-00000-of-00001.parquet"),
    "math": ("HuggingFaceH4/MATH-500", "2343f79f3640c0f795bbf4e3234396cfe9266d0f",
             "test.jsonl"),
}


def read_source(name, local):
    repo, rev, filename = SOURCES[name]
    url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{filename}"
    if local is None:
        with urlopen(url, timeout=180) as response:
            data = response.read()
    else:
        data = (local / name / Path(filename).name).read_bytes()
    if filename.endswith(".jsonl"):
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(io.BytesIO(data)).to_pylist()
    return rows, {"dataset": repo, "revision": rev, "split": "test", "url": url,
                  "input": "local" if local else "hub", "sha256": hashlib.sha256(data).hexdigest()}


def make_item(suite, row):
    if suite == "mmlu":
        key = str(row["question_id"])
        choices = row["options"]
        correct = row["answer"].strip()
        if not (2 <= len(choices) <= 26 and 0 <= row["answer_index"] < len(choices)
                and correct == chr(65 + row["answer_index"])):
            raise ValueError(f"Widersprüchliche MMLU-Optionen für {key}.")
        prompt = row["question"] + "\n" + "\n".join(f"{chr(65+i)}. {s}" for i, s in enumerate(choices))
        prompt += "\nRespond with the single letter of the best answer."
        kind, group, expected = "letter", row["category"], correct
    elif suite == "human":
        key = row["task_id"]
        prompt = (row["prompt"] + "\n\nReturn a complete Python implementation with the given function name. "
                  "Include any required imports. Output only Python, optionally inside one code fence.")
        group, kind = "Python", "python"
        expected = {"stub": row["prompt"], "entry": row["entry_point"], "tests": row["test"]}
    else:
        key = row["unique_id"]
        if not re.fullmatch(r"[+-]?[0-9]+", row["answer"].strip()) or "[asy]" in row["problem"]:
            return None
        kind, group, expected = "integer", f"Level {row['level']}", int(row["answer"])
        prompt = row["problem"] + "\nReturn only the final answer as a base-10 integer."
    prefix = {"mmlu":"MMLU-Pro", "human":"HumanEval", "math":"MATH-500"}[suite]
    return {"id": suite + "/" + key, "title": f"{prefix} · {key}", "suite": prefix, "stratum": group,
            "kind": kind, "expected": expected, "prompt": prompt}


def sample(name, rows, n, seed):
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        item = make_item(name, row)
        if item is None:
            continue
        if item["id"] in ids:
            raise ValueError(f"Doppelte ID {item['id']}.")
        ids.add(item["id"])
        groups[item["stratum"]].append(item)
    if n > len(ids):
        raise ValueError(f"{name}: nur {len(ids)} passende Aufgaben für {n} angeforderte.")
    def rank(s):
        return hashlib.sha256(f"{seed}/{name}/{s}".encode()).digest()
    for group in groups.values():
        group.sort(key=lambda i: rank(i["id"]), reverse=True)
    order = sorted(groups, key=rank)
    result = []
    while len(result) < n:
        for g in order:
            if groups[g]:
                result.append(groups[g].pop())
                if len(result) == n:
                    break
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--per-suite", type=int, default=24)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("standard-suite.json"))
    p.add_argument("--source-dir", type=Path, help="optionale Dateien unter mmlu/, human/, math/")
    opt = p.parse_args()
    if opt.per_suite <= 0 or opt.out.exists():
        p.error("Positive Stichprobengröße und neuen Ausgabepfad wählen.")
    sources, groups = {}, []
    for suite in SOURCES:
        rows, sources[suite] = read_source(suite, opt.source_dir)
        groups.append(sample(suite, rows, opt.per_suite, opt.seed))
    payload = {"schema": 1, "sources": sources, "seed": opt.seed,
               "items": [item for level in zip(*groups) for item in level]}
    with opt.out.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"{opt.out} · {len(payload['items'])} Aufgaben · SHA-256 {hashlib.sha256(opt.out.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
