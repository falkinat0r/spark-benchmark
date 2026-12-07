"""Run HumanEval candidate code in a resource-limited throwaway Docker container."""
import json
import re
import subprocess
import uuid

IMAGE = "python:3.12-slim"
WORKER = """
import contextlib, json, os, sys
task, code = json.load(sys.stdin)
scope = {"__name__": "candidate"}
tests = {}
with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    exec(task["stub"], scope)
    del scope[task["entry"]]
    try:
        exec(code, scope)
        candidate = scope[task["entry"]]
    except BaseException:
        sys.exit(11)
    exec(task["tests"], tests)
    try:
        tests["check"](candidate)
    except AssertionError:
        sys.exit(12)
    except BaseException:
        sys.exit(13)
sys.exit(42)
"""


class PythonGrader:
    def __init__(self):
        try:
            proc = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                                  text=True, capture_output=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"Docker für HumanEval ist nicht bereit: {e}") from e
        self.image = proc.stdout.strip()
        if proc.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", self.image):
            raise RuntimeError(f"Lokales Prüfer-Image fehlt oder Docker ist nicht verfügbar: docker pull {IMAGE}")
        good, _ = self({"stub":"def plus(x):\n    pass", "entry":"plus",
                        "tests":"def check(f):\n    assert f(1) == 2"}, "def plus(x): return x+1")
        if not good:
            raise RuntimeError("HumanEval-Prüfer besteht seinen Funktionstest nicht.")

    def __call__(self, task, answer):
        fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n\s*```", answer.strip(), re.I | re.S)
        code = fence[1] if fence else answer.strip()
        name = "spark-eval-" + uuid.uuid4().hex
        command = ["docker", "run", "--rm", "--pull=never", "--name", name, "-i",
                   "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
                   "--user=65534:65534", "--pids-limit=32", "--memory=256m", "--memory-swap=256m",
                   "--cpus=1", "--ulimit=cpu=6:7", "--log-driver=none",
                   self.image, "python", "-IB", "-c", WORKER]
        try:
            p = subprocess.run(command, input=json.dumps([task, code]), text=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
            return False, "Ausführungslimit überschritten"
        if p.returncode in (11, 12, 13, 137, 152):
            return False, {11:"Implementierung nicht ladbar", 12:"Funktionstest fehlgeschlagen",
                           13:"Laufzeitfehler im Test", 137:"Ressourcenlimit", 152:"CPU-Limit"}[p.returncode]
        if p.returncode != 42:
            raise RuntimeError(f"Prüferfehler (Docker/Worker-Exit {p.returncode})")
        return True, "Alle HumanEval-Tests bestanden"
