#!/usr/bin/env python3
"""Benchmark-Pack: ein Startbefehl für drei Mess-Suiten.

Interaktiv:            python3 benchpack.py
Nicht interaktiv:      python3 benchpack.py <1|2|3|qwen|game|dgx> [Argumente …]

Suite 1 und 2 brauchen einen erreichbaren Ollama-Server (eine DGX Spark).
Suite 3 (DGX-Bench) läuft auf der DGX, die zum Head wird, und erwartet die
Pakete aus dgx_bench/requirements.txt. Detail-Dokus: README.md und
dgx_bench/README.md.
"""
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

OLLEMA_HINT = "Ollama muss lokal erreichbar sein (Standard-Port 11434)."
REQUIREMENTS = "dgx_bench/requirements.txt"

SUITE = [
    {
        "keys": ("1", "qwen", "ollama", "bench"),
        "name": "Qwen-Modellvergleich (Ollama, eine DGX Spark)",
        "script": ROOT / "bench.py",
        "hint": OLLEMA_HINT,
        "deps": (),
    },
    {
        "keys": ("2", "game", "astro", "game-bench"),
        "name": "Game-Bench „AU-Astro-Defender“ (Ollama)",
        "script": ROOT / "game_bench.py",
        "hint": OLLEMA_HINT,
        "deps": (),
    },
    {
        "keys": ("3", "dgx", "dgx-bench", "vllm"),
        "name": "DGX-Bench: Leistung + Qualität (vLLM, 1–n DGX)",
        "script": ROOT / "dgx_bench" / "dgx_bench.py",
        "hint": "Läuft auf der DGX, die zum Head wird; Detail-Doku in dgx_bench/README.md.",
        "deps": ("paramiko", "huggingface_hub", "datasets", "pandas", "matplotlib"),
    },
]


def menue():
    print("Benchmark-Pack – wähle eine Mess-Suite:")
    print()
    for i, s in enumerate(SUITE, start=1):
        print(f"  {i}) {s['name']}")
    print("  0) Beenden")
    print()
    while True:
        try:
            wahl = input("Suite [0-3]: ").strip().lower()
        except EOFError:
            print()
            sys.exit(0)
        if wahl in ("0", "beenden", "q"):
            sys.exit(0)
        for i, s in enumerate(SUITE, start=1):
            if wahl in s["keys"]:
                return s
        print("Unbekannte Wahl – bitte 1, 2 oder 3 eingeben.")


def fehlende(s):
    return [d for d in s["deps"] if importlib.util.find_spec(d) is None]


def argumente(s):
    try:
        text = input(f"Zusätzliche Argumente für „{s['name']}“ [Enter = keine]: ")
    except EOFError:
        return []
    return shlex.split(text.strip())


def start(s, args):
    fehlend = fehlende(s)
    if fehlend:
        print(f"Hinweis: Pakete fehlen in dieser Python-Umgebung: {', '.join(fehlend)}")
        print(f"Diese mit „pip install -r {REQUIREMENTS}“ installieren (z. B. in einer venv).")
        try:
            antwort = input("Trotzdem starten? [j/N] (Standard j): ").strip().lower()
        except EOFError:
            antwort = ""
        if antwort and antwort not in ("j", "ja", "y", "yes"):
            print("Nicht gestartet.")
            return 1
    if s["hint"]:
        print(s["hint"])
    print(f"Starte: {s['script'].name}" + (f"  (Argumente: {' '.join(args)})" if args else ""))
    sys.stdout.flush()
    return subprocess.run([sys.executable, str(s["script"]), *args], cwd=ROOT).returncode


def main(argv):
    if argv:
        schlüssel = argv[0].lower()
        for s in SUITE:
            if schlüssel in s["keys"]:
                return start(s, argv[1:])
        print(f"Unbekannte Suite {argv[0]!r} – bitte 1, 2, 3 oder qwen/game/dgx verwenden.")
        print("Ohne Argumente öffnet sich das Menü:  python3 benchpack.py")
        return 2
    s = menue()
    return start(s, argumente(s))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        print()
        sys.exit("Abgebrochen.")
