#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime
import getpass
import ipaddress
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

try:
    import paramiko
except ImportError:
    paramiko = None

HERE = os.path.dirname(os.path.abspath(__file__))
LAST_SESSION = os.path.join(HERE, "letzte_sitzung.json")
CONTAINER = "dgxbench_vllm"
SERVE_PORT = 8000
RAY_PORT = 6379
SERVE_LOG = "/tmp/dgxbench_serve.log"
POWER_FILE = "/tmp/dgxbench_power.csv"
POWER_SAMPLE_S = 2
ACT_RESERVE_GIB = 4.0
DEFAULT_IMAGE = "vllm-node:latest"
DEFAULT_NCCL = "/home/nvidia/nccl_spark_cluster/build/lib"
TOKEN_FILE = os.path.expanduser("~/.dgxbench_hf.env")


@dataclass
class Session:
    mode: str = "single"
    parallel: str = "pp"
    head_ip: str = ""
    workers: list = field(default_factory=list)
    models_path: str = ""
    hf_cache: str = ""
    image: str = ""
    nccl_lib: str = DEFAULT_NCCL
    nccl_ib_disable: bool = False
    envfile: str = ""
    model_ids: list = field(default_factory=list)
    stages: str = "leiter"
    workloads: list = field(default_factory=list)
    concurrency: list = field(default_factory=list)
    run_id: str = ""
    home: str = ""
    health_timeout: int = 3600
    start_attempts: int = 5
    smoke: bool = True
    tool_check: bool = False
    aufgabe: str = "leistung"
    q_suites: list = field(default_factory=lambda: ["livecodebench", "evalplus", "toolcalls"])
    q_max_len: int = 32768
    q_concurrency: int = 16
    q_request_timeout: int = 10800
    q_tool_trials: int = 20
    q_lcb_limit: int = 80
    q_lcb_max_tokens: int = 20480
    q_max_tokens: int = 8192
    q_since: str = "2025-01-01"


S = Session()
HF_WAHL = {"gesetzt": False, "envfile": ""}
QUALITY_PY = os.path.join(HERE, "quality.py")
SUITE_NAMEN = {"livecodebench": "LiveCodeBench (Wettbewerbsaufgaben, Pass@1)",
               "evalplus": "HumanEval+ und MBPP+ (EvalPlus, Pass@1)",
               "toolcalls": "Tool-Calling (Hop-Depth über 6 Schritte)"}
DEFAULTS: dict = {}
PASSWORDS: dict = {}


def log(msg: str = "") -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def say(msg: str = "") -> None:
    print(msg, flush=True)


class Schritte:
    def __init__(self, total: int):
        self.n = 0
        self.total = total

    def __call__(self, title: str) -> None:
        self.n += 1
        say()
        say("=" * 74)
        say(f"  Schritt {self.n}/{self.total}: {title}")
        say("=" * 74)


def ask(prompt, default=None, check=None, allow_empty=False):
    while True:
        suffix = f" [{default}]" if default not in (None, "") else ""
        try:
            val = input(f"  {prompt}{suffix}: ").strip()
        except EOFError:
            raise SystemExit("\n  Eingabe beendet.")
        if not val and default not in (None, ""):
            val = str(default)
        if not val and not allow_empty:
            say("    Bitte einen Wert eingeben.")
            continue
        if check and val:
            err = check(val)
            if err:
                say(f"    {err}")
                continue
        return val


def ask_yes(prompt, default=True):
    d = "J/n" if default else "j/N"
    while True:
        try:
            val = input(f"  {prompt} [{d}]: ").strip().lower()
        except EOFError:
            raise SystemExit("\n  Eingabe beendet.")
        if not val:
            return default
        if val in ("j", "ja", "y", "yes"):
            return True
        if val in ("n", "nein", "no"):
            return False
        say("    Bitte j oder n eingeben.")


def ask_int(prompt, default, lo, hi):
    def chk(v):
        if not v.isdigit() or not lo <= int(v) <= hi:
            return f"Bitte eine Zahl zwischen {lo} und {hi} eingeben."
        return None
    return int(ask(prompt, default, chk))


def ask_choice(prompt, options, default=1):
    say(f"  {prompt}")
    for i, o in enumerate(options, 1):
        say(f"    {i}) {o}")
    return ask_int("Auswahl", default, 1, len(options)) - 1


def parse_auswahl(text, n, aktiv):
    t = text.strip().lower()
    if t == "alle":
        return list(range(n))
    if t == "aktiv":
        return list(aktiv)
    out = []
    for part in t.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            if not (a.isdigit() and b.isdigit()):
                raise ValueError(part)
            out.extend(range(int(a) - 1, int(b)))
        elif part.isdigit():
            out.append(int(part) - 1)
        else:
            raise ValueError(part)
    if not out or any(i < 0 or i >= n for i in out):
        raise ValueError(text)
    return sorted(set(out))


def check_ip(v):
    try:
        ipaddress.ip_address(v)
        return None
    except ValueError:
        return "Keine gültige IPv4-Adresse."


def env_file_arg(path):
    return f"--env-file {shlex.quote(path)} " if path and os.path.isfile(path) else ""


def read_token(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path) as fh:
        for ln in fh:
            ln = ln.strip()
            if ln.startswith(("HF_TOKEN=", "HUGGING_FACE_HUB_TOKEN=")):
                return ln.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def token_maske(tok):
    return f"{tok[:3]}…{tok[-4:]}" if tok and len(tok) > 10 else "…"


def token_pruefen(tok):
    try:
        from huggingface_hub import whoami
    except ImportError:
        return None, "huggingface_hub fehlt, Prüfung übersprungen"
    try:
        info = whoami(token=tok)
        return True, info.get("name") or "?"
    except Exception as e:
        txt = f"{type(e).__name__}: {e}"
        if type(e).__name__ != "ProxyError" and any(
                k in txt for k in ("401 Client Error", "Unauthorized", "Invalid user token")):
            return False, "Token ungültig oder abgelaufen"
        return None, f"nicht prüfbar, kein Zugang zu huggingface.co ({txt[:100]})"


def token_speichern(tok):
    fd = os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"HF_TOKEN={tok}\n")
    os.chmod(TOKEN_FILE, 0o600)


def token_eingeben():
    say("  Den Token erzeugst du unter https://huggingface.co/settings/tokens (Typ 'Read').")
    while True:
        tok = getpass.getpass("  HF-Token (Eingabe unsichtbar, Enter = ohne Token): ").strip()
        if not tok:
            return None
        if not tok.startswith("hf_"):
            say("    Hugging-Face-Tokens beginnen normalerweise mit 'hf_'.")
            if not ask_yes("Trotzdem verwenden?", False):
                continue
        ok, info = token_pruefen(tok)
        if ok is False:
            say(f"    {info}.")
            if ask_yes("Neu eingeben?", True):
                continue
            return None
        say(f"    Token gültig – angemeldet als {info}." if ok else f"    HINWEIS: {info}.")
        return tok


def token_schritt():
    say()
    say("  Hugging-Face-Zugang")
    say("  " + "-" * 72)
    say("  Gesperrte (gated) Modelle lassen sich nur mit Token laden. Er wird einmal gespeichert")
    say(f"  ({TOKEN_FILE}, Rechte 0600), bei mehreren DGX auf die Worker kopiert und nie in")
    say("  Kommandozeilen oder Logs geschrieben.")
    gespeichert = read_token(TOKEN_FILE)
    tok = None
    if gespeichert:
        ok, info = token_pruefen(gespeichert)
        status = f"gültig, angemeldet als {info}" if ok else info
        say(f"\n  Gespeicherter Token: {token_maske(gespeichert)} ({status})")
        i = ask_choice("Wie weiter?", ["Gespeicherten Token verwenden", "Neuen Token eingeben",
                                       "Ohne Token weiter und gespeicherten löschen"],
                       2 if ok is False else 1)
        if i == 0:
            HF_WAHL.update(gesetzt=True, envfile=TOKEN_FILE)
            return
        if i == 2:
            os.remove(TOKEN_FILE)
            say("  Gespeicherter Token gelöscht.")
            HF_WAHL.update(gesetzt=True, envfile="")
            return
        tok = token_eingeben()
    else:
        env_tok = (os.environ.get("HF_TOKEN") or "").strip()
        if env_tok and ask_yes(f"HF_TOKEN aus der Umgebung übernehmen ({token_maske(env_tok)})?",
                               True):
            ok, info = token_pruefen(env_tok)
            say(f"    Token gültig – angemeldet als {info}." if ok else f"    HINWEIS: {info}.")
            tok = env_tok if ok is not False else token_eingeben()
        else:
            tok = token_eingeben()
    if tok:
        token_speichern(tok)
        say(f"  Token gespeichert: {TOKEN_FILE} (Rechte 0600).")
        HF_WAHL.update(gesetzt=True, envfile=TOKEN_FILE)
    else:
        say("  Ohne Token – nur öffentliche Modelle lassen sich laden.")
        HF_WAHL.update(gesetzt=True, envfile="")


def token_uebernehmen():
    if HF_WAHL["gesetzt"]:
        S.envfile = HF_WAHL["envfile"]
    elif S.envfile and not os.path.isfile(S.envfile):
        S.envfile = ""


def token_verteilen(nodes):
    if not S.envfile or not os.path.isfile(S.envfile):
        return
    with open(S.envfile) as fh:
        inhalt = fh.read()
    for n in nodes[1:]:
        try:
            sftp = n.cli().open_sftp()
            ziel = sftp.normalize(".") + "/.dgxbench_hf.env"
            sftp.file(ziel, "w").close()
            sftp.chmod(ziel, 0o600)
            with sftp.file(ziel, "w") as fh:
                fh.write(inhalt)
            sftp.close()
            n.envfile = ziel
            say(f"  HF-Token auf {n.hostname} hinterlegt ({ziel}, Rechte 0600)")
        except Exception as e:
            say(f"  HINWEIS: HF-Token konnte nicht nach {n.hostname} kopiert werden "
                f"({type(e).__name__}: {e}). Gesperrte Modelle laden dort ggf. nicht.")


def zugang(m):
    tok = read_token(S.envfile)
    try:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url
        get_hf_file_metadata(hf_hub_url(m["repo"], "config.json"), token=tok or False,
                             timeout=10)
        return "OK"
    except ImportError:
        return "?"
    except Exception as e:
        name = type(e).__name__
        if name == "GatedRepoError":
            return "GESPERRT"
        if name == "RepositoryNotFoundError":
            return "NICHT GEFUNDEN"
        return "?"


def _slug(s):
    return re.sub(r"[^a-z0-9._-]+", "-", str(s).lower()).strip("-")


@dataclass
class Port:
    netdev: str
    ibdev: str
    ip: str
    network: str


@dataclass
class Node:
    ip: str
    user: str
    port: int = 22
    password: str = ""
    local: bool = False
    hostname: str = ""
    mgmt_if: str = ""
    ports: list = field(default_factory=list)
    disk_free: float = -1.0
    envfile: str = ""
    _cli: object = None

    def cli(self):
        tr = self._cli.get_transport() if self._cli else None
        if self._cli is None or not (tr and tr.is_active()):
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            kw = dict(hostname=self.ip, port=self.port, username=self.user, timeout=20)
            if self.password:
                kw.update(password=self.password, look_for_keys=False, allow_agent=False)
            c.connect(**kw)
            self._cli = c
        return self._cli

    def run(self, cmd, timeout=300, keep_tail=200_000):
        if self.local:
            try:
                p = subprocess.run(["bash", "-c", cmd], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                   timeout=timeout)
                out, err, rc = p.stdout, p.stderr, p.returncode
            except subprocess.TimeoutExpired as e:
                out, err, rc = e.stdout or b"", (e.stderr or b"") + b"\nTIMEOUT", 124
            return (rc, out[-keep_tail:].decode(errors="replace"),
                    err[-keep_tail:].decode(errors="replace"))
        _, o, e = self.cli().exec_command(cmd, timeout=timeout)
        ch = o.channel
        out, err = bytearray(), bytearray()

        def keep(buf, data):
            buf.extend(data)
            if len(buf) > 2 * keep_tail:
                del buf[:len(buf) - keep_tail]

        while True:
            moved = False
            if ch.recv_ready():
                keep(out, ch.recv(65536))
                moved = True
            if ch.recv_stderr_ready():
                keep(err, ch.recv_stderr(65536))
                moved = True
            if not moved:
                if ch.exit_status_ready():
                    break
                time.sleep(0.05)
        keep(out, o.read())
        keep(err, e.read())
        rc = ch.recv_exit_status()
        return rc, bytes(out).decode(errors="replace"), bytes(err).decode(errors="replace")

    def close(self):
        if self._cli:
            self._cli.close()
            self._cli = None


DISCOVER_SH = r'''
hostname
echo "---MGMT---"
ip -o -4 addr show | awk -v want="__IP__" '$4 ~ "^"want"/" {print $2}'
echo "---PORTS---"
for n in /sys/class/net/*; do
  [ -d "$n/device/infiniband" ] || continue
  ifn=$(basename "$n"); ibdev=$(ls "$n/device/infiniband" | head -1)
  cidr=$(ip -o -4 addr show "$ifn" | awk '{print $4}' | head -1)
  [ -n "$cidr" ] || continue
  [ "$(cat "$n/operstate")" = "up" ] || continue
  echo "$ifn $ibdev $cidr"
done
echo "---TOOLS---"
docker ps >/dev/null 2>&1 && echo "docker=ok" || echo "docker=verweigert"
command -v rsync >/dev/null && echo "rsync=ok" || echo "rsync=fehlt"
command -v nvidia-smi >/dev/null && echo "nvsmi=ok" || echo "nvsmi=fehlt"
test -e __NCCLLIB__/libnccl.so.2 && echo "hostnccl=ok" || echo "hostnccl=fehlt"
mkdir -p __CACHE__ 2>/dev/null; test -w __CACHE__ && echo "cache=ok" || echo "cache=nicht_beschreibbar"
echo "memavail_gib=$(awk '/MemAvailable/{printf "%.1f", $2/1048576}' /proc/meminfo)"
echo "memtotal_gib=$(awk '/MemTotal/{printf "%.1f", $2/1048576}' /proc/meminfo)"
echo "disk_avail_gib=$(df --output=avail -BG __CACHE__ 2>/dev/null | tail -1 | tr -dc '0-9')"
'''


def discover(node):
    script = (DISCOVER_SH.replace("__IP__", node.ip)
              .replace("__NCCLLIB__", shlex.quote(S.nccl_lib))
              .replace("__CACHE__", shlex.quote(S.hf_cache)))
    rc, out, err = node.run(script, timeout=120)
    if rc != 0:
        raise RuntimeError(f"Erkundung auf {node.ip} fehlgeschlagen: {err[:300]}")
    sec, cur = {"host": []}, "host"
    for ln in out.splitlines():
        if ln.startswith("---") and ln.endswith("---"):
            cur = ln.strip("-").lower()
            sec[cur] = []
        elif ln.strip():
            sec[cur].append(ln.strip())
    node.hostname = sec["host"][0] if sec.get("host") else node.ip
    if not sec.get("mgmt"):
        raise RuntimeError(f"Kein Interface auf {node.ip} trägt die angegebene IP")
    node.mgmt_if = sec["mgmt"][0]
    node.ports = []
    for ln in sec.get("ports", []):
        ifn, ibdev, cidr = ln.split()
        iface = ipaddress.ip_interface(cidr)
        node.ports.append(Port(ifn, ibdev, str(iface.ip), str(iface.network)))
    tools = dict(x.split("=", 1) for x in sec.get("tools", []) if "=" in x)
    try:
        node.disk_free = float(tools.get("disk_avail_gib") or -1)
    except ValueError:
        node.disk_free = -1.0
    return tools


def frei_gib(node):
    rc, out, _ = node.run(f"df --output=avail -BG {shlex.quote(S.hf_cache)} 2>/dev/null | "
                          f"tail -1 | tr -dc '0-9'", timeout=60)
    try:
        return float(out.strip())
    except ValueError:
        return -1.0


def platz_pruefen(node, need_gib, was):
    free = frei_gib(node)
    reserve = 20.0
    if 0 <= free < need_gib + reserve:
        raise RuntimeError(f"Zu wenig Platz auf {node.hostname or node.ip} für {was}: "
                           f"{free:.0f} GiB frei, nötig {need_gib:.0f} GiB + {reserve:.0f} GiB "
                           f"Reserve. Alte Checkpoints in {S.hf_cache}/hub löschen.")


def roce_route(a, b):
    nets = {p.network for p in a.ports}
    for p in b.ports:
        if p.network in nets:
            return p.ip
    return None


def local_ipv4():
    try:
        r = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True)
    except FileNotFoundError:
        return []
    res = []
    for ln in r.stdout.splitlines():
        p = ln.split()
        if len(p) < 4:
            continue
        ifn, ip = p[1], p[3].split("/")[0]
        if ifn == "lo" or ifn.startswith(("docker", "br-", "veth", "virbr")):
            continue
        res.append((ifn, ip))
    return res


def default_route_ip():
    try:
        r = subprocess.run(["ip", "-o", "route", "get", "1.1.1.1"], capture_output=True, text=True)
    except FileNotFoundError:
        return ""
    m = re.search(r"\bsrc (\S+)", r.stdout)
    return m.group(1) if m else ""


def hub_dir(repo):
    return os.path.join(S.hf_cache, "hub", "models--" + repo.replace("/", "--"))


CHECK_MODEL = r"""
import json, os, sys, glob
d = sys.argv[1]
if not os.path.isdir(d):
    sys.exit(1)
if glob.glob(os.path.join(d, "**", "*.incomplete"), recursive=True):
    sys.exit(2)
snaps = sorted(glob.glob(os.path.join(d, "snapshots", "*")), key=os.path.getmtime)
if not snaps:
    sys.exit(3)
snap = snaps[-1]
idx = os.path.join(snap, "model.safetensors.index.json")
if os.path.isfile(idx):
    with open(idx) as fh:
        want = set(json.load(fh)["weight_map"].values())
    missing = [f for f in want if not os.path.exists(os.path.join(snap, f))]
    if missing:
        print(f"fehlen {len(missing)}/{len(want)} Shards, z.B. {missing[0]}")
        sys.exit(4)
elif not glob.glob(os.path.join(snap, "*.safetensors")):
    sys.exit(5)
sys.exit(0)
"""


def have_model(node, repo):
    rc, out, _ = node.run(
        f"python3 -c {shlex.quote(CHECK_MODEL)} {shlex.quote(hub_dir(repo))}", timeout=180)
    if rc == 4 and out.strip():
        log(f"  {repo}: unvollständig auf {node.hostname or node.ip} ({out.strip()})")
    return rc == 0


SHAPE_PY = r"""
import json, glob, os, sys, struct
snaps = sorted(glob.glob(os.path.join(sys.argv[1], "snapshots", "*")), key=os.path.getmtime)
snap = snaps[-1]
c = json.load(open(os.path.join(snap, "config.json")))
t = c.get("text_config", c)
L = t["num_hidden_layers"]
w_total = w_mtp = 0
for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
    with open(f, "rb") as fh:
        hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        a, b = meta["data_offsets"]
        w_total += b - a
        if name.startswith("mtp."):
            w_mtp += b - a
HYBRID_KEYS = ("linear_num_key_heads", "linear_key_head_dim",
               "linear_num_value_heads", "linear_value_head_dim")
is_hybrid = all(k in t for k in HYBRID_KEYS)
lt = t.get("layer_types") or []
if lt and is_hybrid:
    n_full = L - sum(1 for x in lt if "linear" in x or "recurrent" in x or "mamba" in x)
elif is_hybrid and "full_attention_interval" in t:
    n_full = L // t["full_attention_interval"]
else:
    n_full = L
n_lin = L - n_full
state = 0
if n_lin and is_hybrid:
    kh, kd = t["linear_num_key_heads"], t["linear_key_head_dim"]
    vh, vd = t["linear_num_value_heads"], t["linear_value_head_dim"]
    ssm_b = 4 if t.get("mamba_ssm_dtype", "float32") == "float32" else 2
    ssm = vh * kd * vd * ssm_b
    conv_dim = kh * kd * 2 + vh * vd
    conv = conv_dim * (t["linear_conv_kernel_dim"] - 1) * 2
    state = n_lin * (ssm + conv)
hd = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
if t.get("kv_lora_rank"):
    kv_per_tok = n_full * (t["kv_lora_rank"] + t.get("qk_rope_head_dim", 0)) * 2
else:
    n_kv = t.get("num_key_value_heads") or t["num_attention_heads"]
    kv_per_tok = n_full * n_kv * hd * 2 * 2
n_q = t.get("num_attention_heads")
n_kvh = (t.get("num_key_value_heads") or t.get("num_attention_groups")
         or (None if t.get("kv_lora_rank") else n_q))
print(json.dumps(dict(layers=L, n_full=n_full, n_lin=n_lin,
                      state_bytes_per_seq=state, kv_bytes_per_token=kv_per_tok,
                      multimodal="vision_config" in c,
                      n_q_heads=n_q, n_kv_heads=n_kvh,
                      mla=bool(t.get("kv_lora_rank")),
                      disk_gib=w_total / 2**30, mtp_gib=w_mtp / 2**30,
                      weights_gib=(w_total - w_mtp) / 2**30)))
"""


def model_shape(node, repo):
    rc, out, err = node.run(
        f"python3 -c {shlex.quote(SHAPE_PY)} {shlex.quote(hub_dir(repo))}", timeout=180)
    if rc != 0:
        raise RuntimeError(f"config.json von {repo} nicht lesbar: {(err or out)[-200:]}")
    return json.loads(out.strip().splitlines()[-1])


def fetch_config_only(head, m):
    token = read_token(S.envfile)
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(repo_id=m["repo"], filename="config.json",
                        cache_dir=os.path.join(S.hf_cache, "hub"), token=token)
        return
    except ImportError:
        pass
    rc, ids, _ = head.run("id -u; id -g", timeout=30)
    uid, gid = ids.split()
    code = (f"from huggingface_hub import hf_hub_download; "
            f"hf_hub_download({m['repo']!r}, 'config.json')")
    rc, _, err = head.run(
        f"docker run --rm --network host -u {uid}:{gid} -v {shlex.quote(S.hf_cache)}:/hf "
        f"{env_file_arg(S.envfile)}-e HOME=/hf -e HF_HOME=/hf --entrypoint python3 "
        f"{shlex.quote(model_image(m))} -c {shlex.quote(code)}", timeout=900)
    if rc != 0:
        raise RuntimeError(err[-300:])


def ensure_shape(head, m):
    try:
        return model_shape(head, m["repo"])
    except RuntimeError:
        fetch_config_only(head, m)
        return model_shape(head, m["repo"])


def ensure_shape_safe(head, m):
    try:
        return ensure_shape(head, m)
    except Exception as e:
        log(f"  WARNUNG {m['label']}: config.json nicht auswertbar ({type(e).__name__}). "
            f"Verwende {m['gib']} GiB aus models.json, KV-Bilanz bleibt grob.")
        return dict(weights_gib=0.0, layers=0, n_full=0, n_lin=0, state_bytes_per_seq=0,
                    kv_bytes_per_token=0, multimodal=False, n_q_heads=None,
                    n_kv_heads=None, mla=False, shape_error=f"{type(e).__name__}: {e}"[:300])


def node_budget(shape, gib, n, mns, max_len, util, memtotal):
    weights = (shape.get("weights_gib") or gib) / n
    state = shape["state_bytes_per_seq"] * mns / 2**30 / n
    kv_need = shape["kv_bytes_per_token"] * mns * max_len / 2**30 / n
    budget = util * memtotal
    kv_pool = budget - weights - ACT_RESERVE_GIB
    return dict(budget_gib=budget, weights_gib=weights, state_gib=state, kv_need_gib=kv_need,
                act_gib=ACT_RESERVE_GIB, kv_pool_gib=kv_pool, kv_avail_gib=kv_pool - state,
                fits=state + kv_need <= kv_pool)


def aufteilung(n):
    if S.parallel == "tp":
        return 1, n
    return n, 1


def tp_moeglich(shape, n):
    if n <= 1:
        return True, ""
    q, kv = shape.get("n_q_heads"), shape.get("n_kv_heads")
    if shape.get("mla"):
        return False, "MLA-Attention: der KV-Latent wird bei TP repliziert, nicht geteilt"
    if q is None:
        return False, "Kopfzahl aus der config.json nicht ableitbar"
    if q % n:
        return False, f"num_attention_heads={q} nicht durch {n} teilbar"
    if kv is None:
        return False, "KV-Kopfzahl nicht ableitbar"
    if kv % n:
        return False, f"KV-Köpfe={kv} nicht durch {n} teilbar – vLLM würde still replizieren"
    return True, ""


def model_image(m):
    return (m.get("serve") or {}).get("image") or S.image or DEFAULTS.get("image") or DEFAULT_IMAGE


def lade_modelle(path):
    with open(path) as fh:
        mcfg = json.load(fh)
    for key in ("_workloads", "_concurrency", "models"):
        if key not in mcfg:
            raise ValueError(f"Schlüssel '{key}' fehlt in {path}")
    for m in mcfg["models"]:
        for k in ("id", "label", "repo", "gib"):
            if k not in m:
                raise ValueError(f"Modell ohne Pflichtfeld '{k}': {m}")
        m.setdefault("quant", "")
        ea = m.get("extra_args", "")
        m["extra_args"] = (" ".join(shlex.quote(str(a)) for a in ea)
                           if isinstance(ea, list) else str(ea or ""))
    global DEFAULTS
    DEFAULTS = mcfg.get("_defaults", {})
    return mcfg


def ladder(m, n_nodes):
    lad = m.get("nodes") or list(range(int(m.get("min_nodes", 1)), n_nodes + 1))
    lad = sorted({int(x) for x in lad if int(x) <= n_nodes})
    if S.stages == "max" and lad:
        lad = [max(lad)]
    return lad


def run_params(m, n):
    d = DEFAULTS
    sv = m.get("serve") or {}
    st = (sv.get("by_nodes") or {}).get(str(n), {})

    def pick(k, dflt):
        return st.get(k, sv.get(k, dflt))

    max_len = int(pick("max_model_len", d.get("max_model_len", 8192)))
    mns = int(pick("max_num_seqs", d.get("max_num_seqs", 32)))
    util = float(pick("util", d.get("util_pp1", 0.8) if n == 1 else d.get("util_multi", 0.75)))
    return max_len, mns, util


def stufe_pruefen(m, shape, n, max_len, mns, util, memtotal):
    if S.parallel == "tp" and n > 1:
        ok, why = tp_moeglich(shape, n)
        if not ok:
            return None, f"TP nicht möglich – {why}"
    bud = node_budget(shape, float(m["gib"]), n, mns, max_len, util, memtotal)
    if bud["kv_pool_gib"] <= 1.0:
        return None, (f"Gewichte {bud['weights_gib']:.1f} GiB/Knoten passen nicht ins Budget "
                      f"{bud['budget_gib']:.1f} GiB (util {util}) – KV-Pool wäre "
                      f"{bud['kv_pool_gib']:.1f} GiB")
    one = (shape["kv_bytes_per_token"] * max_len / 2**30
           + shape["state_bytes_per_seq"] / 2**30) / n
    if one > bud["kv_pool_gib"]:
        return None, (f"eine einzige Sequenz mit {max_len} Tokens braucht {one:.1f} GiB/Knoten, "
                      f"der KV-Pool hat nur {bud['kv_pool_gib']:.1f} GiB")
    return bud, ""


def build_plan(models, shapes, memtotal, n_nodes):
    plan, skipped = [], []
    for m in sorted(models, key=lambda x: float(x["gib"])):
        lad = ladder(m, n_nodes)
        if not lad:
            skipped.append((m, None, f"braucht mindestens {m.get('min_nodes', 1)} DGX, "
                                     f"verfügbar sind {n_nodes}"))
            continue
        shape = shapes[m["repo"]]
        for n in lad:
            max_len, mns, util = run_params(m, n)
            bud, why = stufe_pruefen(m, shape, n, max_len, mns, util, memtotal)
            if bud is None:
                skipped.append((m, n, why))
                continue
            plan.append(dict(m=m, n=n, max_len=max_len, mns=mns, util=util, bud=bud))
    return plan, skipped


def q_suites_fuer(m):
    if "toolcalls" in S.q_suites and not m.get("tool_parser"):
        return [s for s in S.q_suites if s != "toolcalls"]
    return list(S.q_suites)


def build_plan_q(models, shapes, memtotal, n_nodes):
    plan, skipped = [], []
    for m in sorted(models, key=lambda x: float(x["gib"])):
        lad = m.get("nodes") or list(range(int(m.get("min_nodes", 1)), n_nodes + 1))
        lad = sorted({int(x) for x in lad if int(x) <= n_nodes})
        if not lad:
            skipped.append((m, None, f"braucht mindestens {m.get('min_nodes', 1)} DGX, "
                                     f"verfügbar sind {n_nodes}"))
            continue
        shape = shapes[m["repo"]]
        gruende = []
        for n in lad:
            _, mns, util = run_params(m, n)
            bud, why = stufe_pruefen(m, shape, n, S.q_max_len, mns, util, memtotal)
            if bud is None:
                gruende.append(f"{n} Knoten: {why}")
                continue
            plan.append(dict(m=m, n=n, max_len=S.q_max_len, mns=mns, util=util, bud=bud,
                             suites=q_suites_fuer(m)))
            break
        else:
            skipped.append((m, None, "; ".join(gruende)))
            continue
        if not plan[-1]["suites"]:
            plan.pop()
            skipped.append((m, None, "keine Suite übrig (Tool-Calling braucht tool_parser)"))
    return plan, skipped


def build_matrix(mcfg):
    runs = []
    for w in mcfg["_workloads"]:
        if S.workloads and w["name"] not in S.workloads:
            continue
        wl = {"num_warmups": 1, "seed": 42, **w}
        for c in mcfg["_concurrency"]:
            if S.concurrency and int(c) not in S.concurrency:
                continue
            npr = (w["num_prompts"][str(c)] if isinstance(w.get("num_prompts"), dict)
                   else max(int(c) * 3, 16))
            runs.append((wl, dict(name=f"c{c}", max_concurrency=int(c), num_prompts=int(npr))))
    return runs


def transfer_log_row(**kw):
    cols = ["timestamp", "modell", "repo", "phase", "ziel_node", "groesse_gib", "dauer_s",
            "durchsatz_mib_s", "status", "detail"]
    path = os.path.join(S.home, "transfer_log.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow({c: kw.get(c, "") for c in cols})


def download_on_head(head, m):
    repo = m["repo"]
    if have_model(head, repo):
        log(f"  {repo}: liegt bereits auf {head.hostname}")
        return
    platz_pruefen(head, float(m["gib"]), f"den Download von {repo}")
    log(f"  {repo}: lade auf {head.hostname} ({m['gib']} GiB) ...")
    rc, ids, _ = head.run("id -u; id -g", timeout=60)
    uid, gid = ids.split()
    excl = "".join(f" --exclude {shlex.quote(p)}" for p in m.get("download_exclude", []))
    t0 = time.time()
    cmd = (f"docker run --rm --network host -u {uid}:{gid} -v {shlex.quote(S.hf_cache)}:/hf "
           f"{env_file_arg(S.envfile)}-e HOME=/hf -e HF_HOME=/hf -e HF_HUB_ENABLE_HF_TRANSFER=0 "
           f"--entrypoint hf {shlex.quote(model_image(m))} download {shlex.quote(repo)}{excl}")
    rc, _, err = head.run(cmd, timeout=36000)
    dt = time.time() - t0
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    if rc != 0 or not have_model(head, repo):
        transfer_log_row(timestamp=ts, modell=m["label"], repo=repo, phase="download",
                         ziel_node=head.hostname, dauer_s=f"{dt:.0f}", status="FAIL",
                         detail=err[-200:].replace("\n", " "))
        raise RuntimeError(f"Download von {repo} fehlgeschlagen: {err[-400:]}")
    transfer_log_row(timestamp=ts, modell=m["label"], repo=repo, phase="download",
                     ziel_node=head.hostname, groesse_gib=m["gib"], dauer_s=f"{dt:.0f}",
                     durchsatz_mib_s=f"{float(m['gib']) * 1024 / dt:.1f}" if dt else "",
                     status="OK")


def du_gib(node, path):
    _, out, _ = node.run(f"du -sb --exclude='.no_exist' --exclude='.locks' "
                         f"{shlex.quote(path)} 2>/dev/null | cut -f1", timeout=600)
    try:
        return int(out.strip()) / 2**30
    except (ValueError, AttributeError):
        return -1.0


def replicate(head, peers, m):
    repo = m["repo"]
    src = hub_dir(repo)
    size_gib = du_gib(head, src)
    for p in peers:
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        if have_model(p, repo):
            log(f"  {repo}: liegt bereits auf {p.hostname}")
            transfer_log_row(timestamp=ts, modell=m["label"], repo=repo, phase="replikation",
                             ziel_node=p.hostname, groesse_gib=f"{size_gib:.2f}", dauer_s="0",
                             status="SKIP_VORHANDEN")
            continue
        platz_pruefen(p, size_gib, f"die Kopie von {repo}")
        target = roce_route(head, p)
        via = "RoCE" if target else "Management"
        target = target or p.ip
        log(f"  {repo}: kopiere {head.hostname} -> {p.hostname} über {via} ({target})")
        t0 = time.time()
        p.run(f"mkdir -p {shlex.quote(src)}", timeout=60)
        rc, _, err = head.run(
            f"rsync -a --inplace --exclude='.no_exist' --exclude='.locks' --exclude='trees' "
            f"-e 'ssh -p {p.port} -o StrictHostKeyChecking=no -o BatchMode=yes' "
            f"{shlex.quote(src)}/ {p.user}@{target}:{shlex.quote(src)}/", timeout=14400)
        dt = time.time() - t0
        if rc != 0:
            transfer_log_row(timestamp=ts, modell=m["label"], repo=repo, phase="replikation",
                             ziel_node=p.hostname, groesse_gib=f"{size_gib:.2f}",
                             dauer_s=f"{dt:.0f}", status="FAIL",
                             detail=f"über {via}: {err[-200:]}".replace("\n", " "))
            raise RuntimeError(f"Kopie {repo} -> {p.hostname} fehlgeschlagen: {err[-300:]}")
        rate = size_gib * 1024 / dt if dt > 0 else 0
        peer_gib = du_gib(p, src)
        complete = have_model(p, repo)
        delta = abs(peer_gib - size_gib)
        ok = complete and peer_gib > 0 and delta <= max(0.05, size_gib * 0.001)
        detail = (f"rsync über {via} ({target}); Shards "
                  f"{'vollständig' if complete else 'UNVOLLSTÄNDIG'}, Ziel {peer_gib:.2f} GiB "
                  f"vs. Head {size_gib:.2f} GiB")
        transfer_log_row(timestamp=ts, modell=m["label"], repo=repo, phase="replikation",
                         ziel_node=p.hostname, groesse_gib=f"{peer_gib:.2f}",
                         dauer_s=f"{dt:.0f}", durchsatz_mib_s=f"{rate:.1f}",
                         status="OK" if ok else "FAIL_VERIFIKATION", detail=detail)
        if not ok:
            raise RuntimeError(f"Verifikation auf {p.hostname} fehlgeschlagen: {detail}")
        log(f"  {repo}: verifiziert auf {p.hostname} ({peer_gib:.1f} GiB, {rate:.0f} MiB/s)")


def distribute(head, nodes, m, need):
    log("Verteile Checkpoint (einmal laden, dann über RoCE kopieren) ...")
    download_on_head(head, m)
    replicate(head, nodes[1:need], m)


def start_containers(nodes, head, image, raw_root, serve):
    ib_disable = S.nccl_ib_disable or bool(serve.get("nccl_ib_disable"))
    multi = len(nodes) > 1
    cenv = dict(DEFAULTS.get("env") or DEFAULTS.get("container_env") or {})
    cenv.update(serve.get("container_env") or serve.get("env") or {})
    hcas = ",".join(sorted({p.ibdev for n in nodes for p in n.ports}))
    for n in nodes:
        n.run(f"docker rm -f {CONTAINER} >/dev/null 2>&1", timeout=120)
        mounts = f"-v {shlex.quote(S.hf_cache)}:/root/.cache/huggingface"
        if multi and not ib_disable:
            mounts += f" -v {shlex.quote(S.nccl_lib)}:/hostnccl:ro"
        envarg = ""
        if n is head:
            mounts += f" -v {shlex.quote(raw_root)}:/bench_out"
            envarg = env_file_arg(S.envfile)
        elif n.envfile:
            envarg = f"--env-file {shlex.quote(n.envfile)} "
        for k, v in cenv.items():
            envarg += f"-e {shlex.quote(k)}={shlex.quote(str(v))} "
        if not multi:
            net_env = ""
        elif ib_disable:
            net_env = (f"-e NCCL_IB_DISABLE=1 -e NCCL_SOCKET_IFNAME={n.mgmt_if} "
                       f"-e GLOO_SOCKET_IFNAME={n.mgmt_if} -e TP_SOCKET_IFNAME={n.mgmt_if} ")
        else:
            net_env = (f"-e GLOO_SOCKET_IFNAME={n.mgmt_if} -e TP_SOCKET_IFNAME={n.mgmt_if} "
                       f"-e NCCL_SOCKET_IFNAME={n.mgmt_if} -e NCCL_IB_HCA={hcas} "
                       f"-e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IB_MERGE_NICS=0 "
                       f"-e NCCL_NET_PLUGIN=none -e LD_PRELOAD=/hostnccl/libnccl.so.2 "
                       f"-e VLLM_NCCL_SO_PATH=/hostnccl/libnccl.so.2 ")
        rc, _, err = n.run(
            f"docker run -d --name {CONTAINER} --network host --ipc host --privileged --pid host "
            f"--oom-score-adj 500 --gpus all --ulimit memlock=-1 --shm-size 64g {mounts} {envarg}"
            f"-e VLLM_HOST_IP={n.ip} -e MASTER_ADDR={head.ip} {net_env}"
            f"-e HF_HOME=/root/.cache/huggingface --entrypoint sleep "
            f"{shlex.quote(image)} infinity", timeout=300)
        if rc != 0:
            raise RuntimeError(f"Container-Start auf {n.hostname} fehlgeschlagen: {err[-300:]}")
    log(f"  Container laufen auf: {', '.join(n.hostname for n in nodes)}")


def install_ray(nodes):
    rc, _, _ = nodes[0].run(
        f"docker exec {CONTAINER} python3 -c 'import ray' >/dev/null 2>&1", timeout=120)
    if rc == 0:
        return
    log("  Installiere ray in den Containern ...")
    for n in nodes:
        rc, _, err = n.run(f"docker exec {CONTAINER} pip install -q --root-user-action=ignore "
                           f"'ray[default]'", timeout=1800)
        if rc != 0:
            raise RuntimeError(f"ray-Installation auf {n.hostname} fehlgeschlagen: {err[-200:]}")


def start_ray(nodes, head, all_nodes):
    for n in all_nodes:
        n.run(f"docker exec {CONTAINER} bash -lc \"ray stop --force >/dev/null 2>&1; "
              f"pkill -9 -f 'raylet|gcs_server|plasma_store|ray::|/ray/|core_worker|"
              f"log_monitor|dashboard|runtime_env|monitor.py|redis-server|"
              f"vllm serve|EngineCore|pt_main_thread|multiprocessing.spawn|from vllm' "
              f"2>/dev/null; true\"", timeout=120)
    time.sleep(3)
    rc, _, err = head.run(
        f"docker exec {CONTAINER} ray start --head --node-ip-address={head.ip} "
        f"--port={RAY_PORT} --num-gpus=1 --disable-usage-stats", timeout=300)
    if rc != 0:
        raise RuntimeError(f"Ray-Head fehlgeschlagen: {err[-300:]}")
    time.sleep(5)
    for n in nodes:
        if n is head:
            continue
        rc, _, err = n.run(
            f"docker exec {CONTAINER} ray start --address={head.ip}:{RAY_PORT} "
            f"--node-ip-address={n.ip} --num-gpus=1 --disable-usage-stats", timeout=300)
        if rc != 0:
            raise RuntimeError(f"Ray-Worker {n.hostname} fehlgeschlagen: {err[-300:]}")
    want = float(len(nodes))
    for _ in range(36):
        _, out, _ = head.run(f"docker exec {CONTAINER} ray status 2>/dev/null", timeout=60)
        if f"/{want:.1f} GPU" in out:
            log(f"  Ray bereit: {len(nodes)} GPUs")
            return
        time.sleep(5)
    raise RuntimeError(f"Ray hat {len(nodes)} GPUs nicht erreicht")


def stop_ray(nodes):
    for n in nodes:
        n.run(f"docker exec {CONTAINER} ray stop --force >/dev/null 2>&1", timeout=120)


def teardown(nodes):
    for n in nodes:
        try:
            n.run(f"docker exec {CONTAINER} pkill -9 -f 'vllm serve|EngineCore|pt_main_thread' "
                  f">/dev/null 2>&1", timeout=60)
            n.run(f"docker rm -f {CONTAINER} >/dev/null 2>&1", timeout=180)
        except Exception:
            pass


def xmit_bytes(nodes):
    total = 0
    for n in nodes:
        rc, out, _ = n.run("cat /sys/class/infiniband/*/ports/1/counters/port_xmit_data "
                           "2>/dev/null | awk '{s+=$1} END{print s+0}'", timeout=60)
        if rc == 0 and out.strip().isdigit():
            total += int(out.strip()) * 4
    return total


def mem_available_gib(nodes):
    out = {}
    for n in nodes:
        rc, o, _ = n.run("awk '/MemAvailable/{printf \"%.1f\", $2/1048576}' /proc/meminfo",
                         timeout=60)
        out[n.hostname] = float(o.strip()) if rc == 0 and o.strip() else -1.0
    return out


ERR_PAT = ("Traceback \\(most recent call last\\)|OutOfMemoryError|out of memory|"
           "CUDA error|is not divisible|ValueError|ValidationError|Value error, |"
           "No supported device|does not support|Engine core initialization failed|"
           "worker\\(s\\) were killed|KeyError|NV_ERR_NO_MEMORY|"
           "error: argument|usage: vllm serve|unrecognized arguments")
EXC_PAT = "[A-Za-z_][A-Za-z0-9_.]*(Error|Exception|Exit):[[:space:]]"
TRANSIENT_RE = ("died or was killed while executing a task by an unexpected system error|"
                "ActorUnavailableError|Socket closed rpc_code")
HARD_RE = ("AssertionError:|AttributeError:|ValueError:|ValidationError|Value error, |"
           "NotImplementedError|TypeError:|ImportError:|ModuleNotFoundError:|"
           "OutOfMemoryError|CUDA out of memory|must match the size of tensor|"
           "no kernel image is available|unrecognized arguments")


def start_server(head, m, it, serve):
    n = it["n"]
    pp_size, tp_size = aufteilung(n)
    backend = "mp" if n == 1 else "ray"
    head.run(f"docker exec {CONTAINER} pkill -f 'vllm serve' >/dev/null 2>&1", timeout=60)
    time.sleep(4)
    head.run(f"docker exec {CONTAINER} rm -f {SERVE_LOG}", timeout=30)
    gl = ""
    if serve.get("kv_cache_dtype"):
        gl += f"--kv-cache-dtype {shlex.quote(str(serve['kv_cache_dtype']))} "
    if serve.get("block_size"):
        gl += f"--block-size {int(serve['block_size'])} "
    if serve.get("max_num_batched_tokens"):
        gl += f"--max-num-batched-tokens {int(serve['max_num_batched_tokens'])} "
    if serve.get("extra_serve_args"):
        gl += str(serve["extra_serve_args"]) + " "
    extra = m.get("extra_args", "")
    if (S.tool_check or S.aufgabe == "qualitaet") and m.get("tool_parser"):
        extra += (f" --enable-auto-tool-choice --tool-call-parser "
                  f"{shlex.quote(str(m['tool_parser']))}")
    cmd = (f"vllm serve {shlex.quote(m['repo'])} "
           f"--pipeline-parallel-size {pp_size} --tensor-parallel-size {tp_size} "
           f"--distributed-executor-backend {backend} "
           f"--max-model-len {it['max_len']} --gpu-memory-utilization {it['util']} "
           f"--max-num-seqs {it['mns']} {gl}"
           f"--host 0.0.0.0 --port {SERVE_PORT} {extra}").rstrip()
    head.run(f"docker exec -d {CONTAINER} bash -lc {shlex.quote(cmd + f' > {SERVE_LOG} 2>&1')}",
             timeout=120)
    for _ in range(0, S.health_timeout, 10):
        _, code, _ = head.run(f"curl -s -o /dev/null -w '%{{http_code}}' "
                              f"http://127.0.0.1:{SERVE_PORT}/health || echo 000", timeout=30)
        if code.strip() == "200":
            return True, ""
        rc, _, _ = head.run(f"docker exec {CONTAINER} grep -qE {shlex.quote(ERR_PAT)} "
                            f"{SERVE_LOG} 2>/dev/null", timeout=30)
        if rc == 0:
            _, hit, _ = head.run(
                f"docker exec {CONTAINER} sh -c " + shlex.quote(
                    f"grep -hoE {shlex.quote(EXC_PAT + '.*')} {SERVE_LOG} | sort -u | tail -n 5; "
                    f"grep -hE {shlex.quote(ERR_PAT)} {SERVE_LOG} | tail -n 2"), timeout=60)
            _, tail, _ = head.run(f"docker exec {CONTAINER} tail -n 20 {SERVE_LOG}", timeout=60)
            return False, hit.strip()[-1200:] + "\n--- tail ---\n" + tail[-800:]
        time.sleep(10)
    _, tail, _ = head.run(f"docker exec {CONTAINER} tail -n 20 {SERVE_LOG}", timeout=60)
    return False, "TIMEOUT beim Serverstart\n" + tail[-1000:]


def ray_rank_swap_detected(head):
    rc, _, _ = head.run(f"docker exec {CONTAINER} grep -qE \"KeyError: '[a-z_.]*layers\\.[0-9]+\\.\" "
                        f"{SERVE_LOG} 2>/dev/null", timeout=60)
    return rc == 0


def ray_transient_failure(head):
    rc_t, _, _ = head.run(f"docker exec {CONTAINER} grep -qE {shlex.quote(TRANSIENT_RE)} "
                          f"{SERVE_LOG} 2>/dev/null", timeout=60)
    if rc_t != 0:
        return False
    rc_h, _, _ = head.run(f"docker exec {CONTAINER} grep -qE {shlex.quote(HARD_RE)} "
                          f"{SERVE_LOG} 2>/dev/null", timeout=60)
    return rc_h != 0


def stop_server(head):
    head.run(f"docker exec {CONTAINER} pkill -9 -f 'vllm serve|EngineCore|pt_main_thread' "
             f">/dev/null 2>&1", timeout=60)
    time.sleep(8)


def start_server_retrying(head, used, active, m, it, serve):
    n = it["n"]
    for attempt in range(1, S.start_attempts + 1):
        ok, err = start_server(head, m, it, serve)
        if ok:
            return True, "", attempt
        if n > 1 and attempt < S.start_attempts and ray_rank_swap_detected(head):
            log(f"  Ray-Rang-Vertauschung erkannt (Versuch {attempt}) – starte Ray neu")
            stop_server(head)
            start_ray(used, head, active)
            continue
        if n > 1 and attempt < S.start_attempts and ray_transient_failure(head):
            log(f"  Transienter Ray-Fehler (Versuch {attempt}) – starte Ray neu")
            stop_server(head)
            start_ray(used, head, active)
            continue
        return False, err, attempt
    return False, "Versuche erschöpft", S.start_attempts


def save_serve_log(head, rawdir, tag):
    rc, out, _ = head.run(f"docker exec {CONTAINER} cat {SERVE_LOG} 2>/dev/null",
                          timeout=180, keep_tail=64_000_000)
    if rc == 0 and out:
        with open(os.path.join(rawdir, f"serve_{tag}.log"), "w") as fh:
            fh.write(out)


KV_RE = re.compile(r"Available KV cache memory:\s*([\d.]+)\s*GiB")
KVTOK_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
MOE_BACKEND_RE = re.compile(r"Using '([A-Z_]+)' NvFp4 MoE backend")
LINEAR_KERNEL_RE = re.compile(r"Using (\w*(?:NvFp4|Fp8|FP8)\w*LinearKernel)")
MARLIN_RE = re.compile(r"marlin\.py:\d+\].{0,80}does not have native support for FP4")
VLLM_VER_RE = re.compile(r"vLLM API server version ([\w.+-]+)")


def serve_log_facts(rawdir, tag):
    path = os.path.join(rawdir, f"serve_{tag}.log")
    if not os.path.isfile(path):
        return {}
    with open(path, errors="replace") as fh:
        txt = fh.read()
    out = {}
    if (mm := KV_RE.search(txt)):
        out["kv_cache_reported_gib"] = float(mm.group(1))
    if (mm := KVTOK_RE.search(txt)):
        out["kv_cache_reported_tokens"] = int(mm.group(1).replace(",", ""))
    if (mm := MOE_BACKEND_RE.search(txt)):
        out["moe_backend"] = mm.group(1)
    if (mm := LINEAR_KERNEL_RE.search(txt)):
        out["linear_kernel"] = mm.group(1)
    if (mm := VLLM_VER_RE.search(txt)):
        out["stack_version"] = mm.group(1)
    out["marlin_fallback"] = 1 if MARLIN_RE.search(txt) else 0
    if out["marlin_fallback"]:
        out["fp4_path"] = "marlin-weight-only"
    elif out.get("moe_backend"):
        out["fp4_path"] = out["moe_backend"].lower()
    return out


def power_sampler_start(nodes):
    for n in nodes:
        n.run(f"rm -f {POWER_FILE}", timeout=30)
        n.run(f"setsid nohup nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits "
              f"-l {POWER_SAMPLE_S} > {POWER_FILE} 2>/dev/null < /dev/null & disown", timeout=30)


def power_sampler_stop(nodes):
    out = {}
    for n in nodes:
        n.run("pkill -f 'query-gpu=power.draw' >/dev/null 2>&1", timeout=30)
        _, txt, _ = n.run(f"cat {POWER_FILE} 2>/dev/null", timeout=60)
        vals = []
        for line in (txt or "").splitlines():
            try:
                vals.append(float(line.strip()))
            except ValueError:
                continue
        out[n.hostname] = (dict(mean_w=sum(vals) / len(vals), peak_w=max(vals), samples=len(vals))
                           if vals else dict(mean_w=None, peak_w=None, samples=0))
    means = [v["mean_w"] for v in out.values() if v["mean_w"] is not None]
    peaks = [v["peak_w"] for v in out.values() if v["peak_w"] is not None]
    if not means:
        return dict(power_mean_w_total="", power_peak_w_total="", power_nodes=0)
    return dict(power_mean_w_total=round(sum(means), 1), power_peak_w_total=round(sum(peaks), 1),
                power_nodes=len(means))


def engine_alive(head):
    _, code, _ = head.run(f"curl -s -m 10 -o /dev/null -w '%{{http_code}}' "
                          f"http://127.0.0.1:{SERVE_PORT}/health || echo 000", timeout=30)
    return code.strip() == "200"


def http_post(head, path, payload, timeout=300):
    rc, out, err = head.run(
        f"curl -s -m {timeout} http://127.0.0.1:{SERVE_PORT}{path} "
        f"-H 'Content-Type: application/json' -d {shlex.quote(json.dumps(payload))}",
        timeout=timeout + 30)
    return json.loads(out)


def smoke_generate(head, repo):
    try:
        res = http_post(head, "/v1/completions", {
            "model": repo, "max_tokens": 64, "temperature": 0.0,
            "prompt": "Schreibe eine Python-Funktion, die die Summe einer Liste zurückgibt.\n"})
        return True, res["choices"][0]["text"].strip()
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"[:300]


def tool_probe(head, repo):
    try:
        res = http_post(head, "/v1/chat/completions", {
            "model": repo, "temperature": 0.0, "max_tokens": 1024,
            "messages": [{"role": "user",
                          "content": "Wie ist das Wetter gerade in Berlin? Nutze das Werkzeug."}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Aktuelles Wetter für eine Stadt",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                               "required": ["city"]}}}],
            "tool_choice": "auto"}, timeout=600)
        calls = res["choices"][0]["message"].get("tool_calls") or []
        if calls:
            return "OK", calls[0]["function"]["name"] + " " + calls[0]["function"]["arguments"]
        return "LEER", (res["choices"][0]["message"].get("content") or "")[:200]
    except Exception as e:
        return "FEHLER", f"{type(e).__name__}: {e}"[:200]


def run_bench(head, repo, prof, wl, tag, rawdir, power_nodes):
    fname = f"bench_{tag}_{wl['name']}_{prof['name']}.json"
    cmd = (f"vllm bench serve --model {shlex.quote(repo)} "
           f"--base-url http://127.0.0.1:{SERVE_PORT} --dataset-name random "
           f"--random-input-len {wl['input_len']} --random-output-len {wl['output_len']} "
           f"--num-prompts {prof['num_prompts']} --request-rate inf "
           f"--num-warmups {wl['num_warmups']} --seed {wl['seed']} --ignore-eos "
           f"--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 "
           f"--save-result --result-dir {shlex.quote('/bench_out/' + S.run_id)} "
           f"--result-filename {shlex.quote(fname)} --max-concurrency {prof['max_concurrency']}")
    power_sampler_start(power_nodes)
    rc, out, err = head.run(f"docker exec {CONTAINER} bash -lc {shlex.quote(cmd)} 2>&1",
                            timeout=7200)
    power = power_sampler_stop(power_nodes)
    with open(os.path.join(rawdir, f"benchlog_{tag}_{wl['name']}_{prof['name']}.txt"), "w") as fh:
        fh.write(out or err)
    path = os.path.join(rawdir, fname)
    if not os.path.exists(path):
        log(f"    WARNUNG: kein Ergebnis-JSON ({fname}), rc={rc}")
        return None
    with open(path) as fh:
        res = json.load(fh)
    res["_power"] = power
    return res


CSV_COLS = [
    "run_id", "timestamp", "model_id", "model_label", "repo", "quant", "weights_gib", "image",
    "stack", "stack_version", "fp4_path", "moe_backend", "linear_kernel", "marlin_fallback",
    "min_nodes", "parallel", "pp", "tp", "nodes_used", "profile", "num_prompts",
    "workload", "max_concurrency", "input_len", "output_len", "max_model_len",
    "gpu_memory_utilization", "max_num_seqs", "is_hybrid", "state_gib_per_node", "kv_need_gib",
    "kv_pool_gib", "kv_avail_gib", "kv_cache_reported_gib", "kv_cache_reported_tokens",
    "status", "start_attempts", "duration_s", "completed_requests", "weights_gib_per_node",
    "prefill_throughput_tok_s", "request_throughput_rps", "output_throughput_tok_s",
    "total_token_throughput_tok_s",
    "mean_ttft_ms", "median_ttft_ms", "p90_ttft_ms", "p99_ttft_ms",
    "mean_tpot_ms", "median_tpot_ms", "p90_tpot_ms", "p99_tpot_ms",
    "mean_itl_ms", "median_itl_ms", "p90_itl_ms", "p99_itl_ms",
    "mean_e2el_ms", "median_e2el_ms", "p90_e2el_ms", "p99_e2el_ms",
    "power_mean_w_total", "power_peak_w_total", "power_nodes", "tokens_per_watt",
    "mem_used_gib_per_node", "load_time_s", "cx7_xmit_bytes", "cx7_xmit_gib",
    "smoke_output", "tool_call_check", "error",
]

LONG_COLS = ["modell", "checkpoint", "quantisierung", "stack", "parallel", "nodes",
             "concurrency", "workload", "metrik_name", "wert", "einheit", "timestamp"]

LONG_METRICS = [
    ("prefill_throughput", "prefill_throughput_tok_s", "tokens/sec"),
    ("token_generation_throughput", "output_throughput_tok_s", "tokens/sec"),
    ("aggregate_throughput", "total_token_throughput_tok_s", "tokens/sec"),
    ("request_throughput", "request_throughput_rps", "requests/sec"),
    ("ttft_p50", "median_ttft_ms", "ms"), ("ttft_p90", "p90_ttft_ms", "ms"),
    ("ttft_p99", "p99_ttft_ms", "ms"), ("ttft_mean", "mean_ttft_ms", "ms"),
    ("tpot_p50", "median_tpot_ms", "ms"), ("tpot_p90", "p90_tpot_ms", "ms"),
    ("tpot_p99", "p99_tpot_ms", "ms"), ("tpot_mean", "mean_tpot_ms", "ms"),
    ("itl_p50", "median_itl_ms", "ms"), ("itl_p99", "p99_itl_ms", "ms"),
    ("e2el_p50", "median_e2el_ms", "ms"), ("e2el_p99", "p99_e2el_ms", "ms"),
    ("power_mean", "power_mean_w_total", "watt"),
    ("power_peak", "power_peak_w_total", "watt"),
    ("tokens_per_watt", "tokens_per_watt", "tokens/watt"),
    ("kv_cache_gib", "kv_cache_reported_gib", "GiB"),
    ("mem_used_per_node", "mem_used_gib_per_node", "GiB"),
    ("load_time", "load_time_s", "s"),
    ("weights_per_node", "weights_gib_per_node", "GiB"),
]


def row_from_result(base, res, xb, err=""):
    r = {c: "" for c in CSV_COLS}
    r.update({k: v for k, v in base.items() if k in r})
    r["cx7_xmit_bytes"] = xb
    r["cx7_xmit_gib"] = f"{xb / 2**30:.3f}" if xb else ""
    if res is None:
        r["status"] = base.get("status") or "FAILED"
        r["error"] = (err or "kein Ergebnis").replace("\n", " ")[:300]
        return r
    if not res.get("completed"):
        r["status"] = "NO_REQUESTS"
        r["error"] = "0 erfolgreiche Anfragen; die Nullen sind kein Messwert"
        r["completed_requests"] = 0
        return r
    r["status"] = "OK"
    want = int(base.get("num_prompts") or 0)
    done = int(res.get("completed") or 0)
    if want and done < want:
        r["status"] = "INCOMPLETE"
        r["error"] = f"nur {done}/{want} Anfragen beantwortet – kein Leistungswert"
    g = res.get
    r["duration_s"] = f"{g('duration'):.2f}" if isinstance(g("duration"), (int, float)) else ""
    r["completed_requests"] = g("completed")
    for src, dst in [("request_throughput", "request_throughput_rps"),
                     ("output_throughput", "output_throughput_tok_s"),
                     ("total_token_throughput", "total_token_throughput_tok_s")]:
        v = g(src)
        r[dst] = f"{v:.2f}" if isinstance(v, (int, float)) else ""
    for mtr in ["ttft", "tpot", "itl", "e2el"]:
        for stat, key in [("mean", f"mean_{mtr}_ms"), ("median", f"median_{mtr}_ms"),
                          ("p90", f"p90_{mtr}_ms"), ("p99", f"p99_{mtr}_ms")]:
            v = g(f"{stat}_{mtr}_ms")
            r[key] = f"{v:.2f}" if isinstance(v, (int, float)) else ""
    ttft = g("median_ttft_ms")
    ilen = base.get("input_len")
    if isinstance(ttft, (int, float)) and ttft > 0 and ilen:
        r["prefill_throughput_tok_s"] = f"{float(ilen) / (ttft / 1000.0):.2f}"
    pw = g("_power") or {}
    for k in ("power_mean_w_total", "power_peak_w_total", "power_nodes"):
        if pw.get(k) not in (None, ""):
            r[k] = pw[k]
    tot = g("total_token_throughput")
    if isinstance(tot, (int, float)) and pw.get("power_mean_w_total"):
        r["tokens_per_watt"] = f"{tot / float(pw['power_mean_w_total']):.3f}"
    return r


def write_csv(rows, resultsdir):
    path = os.path.join(resultsdir, f"dgxbench_{S.run_id}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        w.writerows(rows)
    buckets = {}
    for r in rows:
        if r.get("status") != "OK":
            continue
        key = (r["model_label"], r["nodes_used"], r["quant"])
        for name, col, unit in LONG_METRICS:
            val = r.get(col, "")
            if val in ("", None):
                continue
            buckets.setdefault(key, []).append(dict(
                modell=r["model_label"], checkpoint=r["repo"], quantisierung=r["quant"],
                stack=r["stack"], parallel=r["parallel"], nodes=r["nodes_used"],
                concurrency=r["max_concurrency"], workload=r["workload"], metrik_name=name,
                wert=val, einheit=unit, timestamp=r["timestamp"]))
    for (label, nodes, quant), recs in buckets.items():
        p = os.path.join(resultsdir, f"{_slug(label)}_{nodes}nodes_{_slug(quant)}_"
                                     f"{_slug(S.run_id)}.csv")
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LONG_COLS)
            w.writeheader()
            w.writerows(recs)
    return path


def ablauf(m, text):
    d = os.path.join(S.home, "logs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{_slug(m['id'])}_ablauf.log"), "a") as fh:
        fh.write(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] [{S.run_id}] "
                 f"{text}\n")


def basis(m, n, it=None, shape=None):
    pp_size, tp_size = aufteilung(n) if n else ("", "")
    b = dict(run_id=S.run_id, model_id=m["id"], model_label=m["label"], repo=m["repo"],
             quant=m.get("quant", ""), weights_gib=m["gib"], image=model_image(m), stack="vllm",
             min_nodes=m.get("min_nodes", 1), parallel=(S.parallel if n and n > 1 else "-"),
             pp=pp_size, tp=tp_size, nodes_used=n or "",
             timestamp=datetime.datetime.now().isoformat(timespec="seconds"))
    if it:
        bud = it["bud"]
        b.update(max_model_len=it["max_len"], gpu_memory_utilization=it["util"],
                 max_num_seqs=it["mns"], load_time_s=it.get("load_time_s", ""),
                 start_attempts=it.get("attempts", ""),
                 weights_gib_per_node=round(bud["weights_gib"], 2),
                 state_gib_per_node=round(bud["state_gib"], 2),
                 kv_need_gib=round(bud["kv_need_gib"], 2),
                 kv_pool_gib=round(bud["kv_pool_gib"], 2),
                 kv_avail_gib=round(bud["kv_avail_gib"], 2))
    if shape:
        b["is_hybrid"] = int(bool(shape.get("n_lin")))
    return b


def zelle(base, wl, prof):
    return dict(base, timestamp=datetime.datetime.now().isoformat(timespec="seconds"),
                profile=prof["name"], workload=wl["name"], num_prompts=prof["num_prompts"],
                max_concurrency=prof["max_concurrency"], input_len=wl["input_len"],
                output_len=wl["output_len"])


def fehler_zeilen(ctx, m, it, shape, msg):
    b = basis(m, it["n"], it, shape)
    for wl, prof in ctx["matrix"]:
        ctx["rows"].append(row_from_result(zelle(b, wl, prof), None, 0, msg))
    write_csv(ctx["rows"], ctx["resultsdir"])


def fehlende_nachtragen(ctx, m, it, shape, msg):
    da = {(r["workload"], r["profile"]) for r in ctx["rows"]
          if r["model_id"] == m["id"] and str(r["nodes_used"]) == str(it["n"])
          and r["run_id"] == S.run_id}
    b = basis(m, it["n"], it, shape)
    for wl, prof in ctx["matrix"]:
        if (wl["name"], prof["name"]) in da:
            continue
        ctx["rows"].append(row_from_result(zelle(b, wl, prof), None, 0, msg))
        ctx["done"] += 1
    write_csv(ctx["rows"], ctx["resultsdir"])


def run_matrix_for(ctx, it, shape, checks):
    head, m, n = ctx["head"], it["m"], it["n"]
    used = ctx["nodes"][:n]
    tag = f"{_slug(m['id'])}_n{n}"
    common = basis(m, n, it, shape)
    common.update(serve_log_facts(ctx["rawdir"], tag))
    common.update(checks)
    try:
        vals = [ctx["memtotal"] - f for f in mem_available_gib(used).values() if f > 0]
        if vals:
            common["mem_used_gib_per_node"] = round(sum(vals) / len(vals), 1)
    except Exception:
        pass
    for wl, prof in ctx["matrix"]:
        ctx["done"] += 1
        label = f"[{ctx['done']}/{ctx['total']}] {wl['name']}/{prof['name']}"
        base = zelle(common, wl, prof)
        if not engine_alive(head):
            log(f"  {label:<30} ÜBERSPRUNGEN: Engine ist tot")
            ctx["rows"].append(row_from_result(base, None, 0, "Engine vor dieser Messung tot"))
            write_csv(ctx["rows"], ctx["resultsdir"])
            continue
        before = xmit_bytes(used)
        res = run_bench(head, m["repo"], prof, wl, tag, ctx["rawdir"], used)
        after = xmit_bytes(used)
        row = row_from_result(base, res, max(0, after - before))
        ctx["rows"].append(row)
        write_csv(ctx["rows"], ctx["resultsdir"])
        if row["status"] == "OK":
            log(f"  {label:<30} tok/s={row['total_token_throughput_tok_s'] or '-':>8}  "
                f"TTFT_p50={row['median_ttft_ms']:>9} ms  TPOT_p50={row['median_tpot_ms']:>7} ms"
                f"  tok/W={row['tokens_per_watt'] or '-'}")
        else:
            log(f"  {label:<30} {row['status']}: {row['error'][:120]}")


def fahre_modell(ctx, items):
    head, nodes = ctx["head"], ctx["nodes"]
    m = items[0]["m"]
    need = max(i["n"] for i in items)
    active = nodes[:need]
    image = model_image(m)
    serve = m.get("serve") or {}
    shape = ctx["shapes"][m["repo"]]
    log("")
    log(f"================ {m['label']} [{m.get('quant', '')}]  Stufen "
        f"{[i['n'] for i in items]}  Image {image} ================")
    ablauf(m, f"=== {m['label']} ({m['repo']}), Stufen {[i['n'] for i in items]}, "
              f"Modus {S.parallel}, Image {image} ===")
    try:
        distribute(head, nodes, m, need)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        log(f"  FEHLER bei Download/Verteilung: {msg[:400]}")
        log(f"  -> {m['label']} wird übersprungen, der Lauf geht weiter.")
        ablauf(m, f"Verteilung fehlgeschlagen – {msg[:500]}")
        for it in items:
            fehler_zeilen(ctx, m, it, shape, f"Download/Verteilung fehlgeschlagen: {msg[:200]}")
            ctx["done"] += len(ctx["matrix"])
        teardown(nodes)
        return
    try:
        start_containers(active, head, image, ctx["raw_root"], serve)
        if need > 1:
            install_ray(active)
        ray_size = 0
        for it in items:
            n = it["n"]
            used = nodes[:n]
            pp_size, tp_size = aufteilung(n)
            bud = it["bud"]
            log("")
            log(f"-------- {m['label']} | {n} Knoten (PP={pp_size}, TP={tp_size}) "
                f"({', '.join(x.hostname for x in used)}) --------")
            log(f"  Bilanz/Knoten: Budget {bud['budget_gib']:.1f} - Gewichte "
                f"{bud['weights_gib']:.1f} - Akt {bud['act_gib']:.0f} = KV-Pool "
                f"{bud['kv_pool_gib']:.1f} GiB (State {bud['state_gib']:.1f})")
            if n > 1 and ray_size != n:
                start_ray(used, head, active)
                ray_size = n
            elif n == 1 and ray_size:
                stop_ray(active)
                ray_size = 0
            log(f"  freier RAM vor Start: {mem_available_gib(used)}")
            t0 = time.time()
            ok, err, attempts = start_server_retrying(head, used, active, m, it, serve)
            tag = f"{_slug(m['id'])}_n{n}"
            save_serve_log(head, ctx["rawdir"], tag)
            it["attempts"] = attempts
            if not ok:
                log(f"  FEHLER beim Serverstart (Versuch {attempts}): {err[:600]}")
                ablauf(m, f"{n} Knoten: Serverstart fehlgeschlagen – {err[:500]}")
                fehler_zeilen(ctx, m, it, shape, f"Serverstart fehlgeschlagen: {err[:200]}")
                ctx["done"] += len(ctx["matrix"])
                stop_server(head)
                continue
            it["load_time_s"] = round(time.time() - t0, 1)
            log(f"  Server bereit nach {it['load_time_s']:.0f} s (Versuch {attempts}).")
            ablauf(m, f"{n} Knoten: Server bereit nach {it['load_time_s']:.0f} s")
            checks = {}
            if S.smoke:
                gok, text = smoke_generate(head, m["repo"])
                with open(os.path.join(ctx["rawdir"], f"probe_{tag}.txt"), "w") as fh:
                    fh.write(text)
                checks["smoke_output"] = text[:150].replace("\n", " ")
                log(f"  Probe-Generierung: {text[:200]!r}")
                ablauf(m, f"{n} Knoten: Probe {'OK' if gok else 'FEHLER'}: {text[:300]!r}")
            if S.tool_check and m.get("tool_parser"):
                st, det = tool_probe(head, m["repo"])
                checks["tool_call_check"] = st
                log(f"  Tool-Call-Probe ({m['tool_parser']}): {st} – {det[:150]}")
                ablauf(m, f"{n} Knoten: Tool-Call-Probe {st}: {det[:300]}")
            run_matrix_for(ctx, it, shape, checks)
            save_serve_log(head, ctx["rawdir"], tag)
            stop_server(head)
    except KeyboardInterrupt:
        raise
    except Exception as e:
        msg = f"Abbruch: {type(e).__name__}: {e}"
        log(f"  FEHLER bei {m['label']}: {type(e).__name__}: {e}")
        ablauf(m, msg)
        for it in items:
            fehlende_nachtragen(ctx, m, it, shape, msg[:200])
    finally:
        try:
            stop_ray(active)
        except Exception:
            pass
        teardown(nodes)


def zusammenfassung(rows):
    ok = [r for r in rows if r["status"] == "OK"]
    say()
    say("=" * 74)
    say("  Ergebnisübersicht")
    say("=" * 74)
    if not ok:
        say("  Keine erfolgreichen Messungen.")
    else:
        say(f"  {'Modell':<32} {'Kn':>2} {'Workload':<8} {'c':>4} {'tok/s':>9} "
            f"{'TTFT p50':>9} {'TPOT p50':>9} {'tok/W':>7}")
        for r in ok:
            say(f"  {r['model_label'][:32]:<32} {r['nodes_used']:>2} {r['workload']:<8} "
                f"{r['max_concurrency']:>4} {r['total_token_throughput_tok_s']:>9} "
                f"{r['median_ttft_ms']:>9} {r['median_tpot_ms']:>9} {r['tokens_per_watt']:>7}")
        base = {}
        for r in ok:
            k = (r["model_label"], r["workload"], r["max_concurrency"])
            if k not in base or int(r["nodes_used"]) < int(base[k]["nodes_used"]):
                base[k] = r
        lines = []
        for r in ok:
            k = (r["model_label"], r["workload"], r["max_concurrency"])
            b = base[k]
            if r is not b:
                try:
                    f = (float(r["total_token_throughput_tok_s"])
                         / float(b["total_token_throughput_tok_s"]))
                except (ValueError, ZeroDivisionError):
                    continue
                lines.append(f"  {r['model_label'][:32]:<32} {r['workload']:<8} "
                             f"c{r['max_concurrency']:<4} {b['nodes_used']} -> "
                             f"{r['nodes_used']} Knoten: {f:5.3f}x")
        if lines:
            say("\n  Skalierung gegenüber der kleinsten Stufe (Gesamtdurchsatz):")
            for ln in lines:
                say(ln)
    bad = [r for r in rows if r["status"] != "OK"]
    if bad:
        say(f"\n  {len(bad)} Zeilen ohne gültigen Messwert (Status SKIPPED/FAILED/INCOMPLETE/"
            f"NO_REQUESTS) – Gründe in der Spalte 'error' der CSV.")


def baue_knoten():
    head_ip = S.head_ip or default_route_ip() or "127.0.0.1"
    nodes = [Node(ip=head_ip, user=getpass.getuser(), local=True)]
    if S.mode == "multi":
        for w in S.workers:
            nodes.append(Node(ip=w["ip"], user=w["user"], port=int(w.get("port", 22)),
                              password=PASSWORDS.get(w["ip"], "")))
    return nodes


def ssh_batch_ok(w):
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                        "-o", "ConnectTimeout=10", "-p", str(w.get("port", 22)),
                        f"{w['user']}@{w['ip']}", "true"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def ssh_schluessel_einrichten(w):
    ssh_dir = os.path.expanduser("~/.ssh")
    if not any(os.path.isfile(os.path.join(ssh_dir, k)) for k in ("id_ed25519", "id_rsa")):
        say("  Erzeuge einen SSH-Schlüssel (~/.ssh/id_ed25519, ohne Passphrase) ...")
        os.makedirs(ssh_dir, mode=0o700, exist_ok=True)
        subprocess.call(["ssh-keygen", "-q", "-t", "ed25519", "-N", "",
                         "-f", os.path.join(ssh_dir, "id_ed25519")])
    say(f"  Kopiere den Schlüssel nach {w['user']}@{w['ip']} – gleich wird einmal das "
        f"Passwort dieses Workers abgefragt.")
    subprocess.call(["ssh-copy-id", "-o", "StrictHostKeyChecking=no", "-p",
                     str(w.get("port", 22)), f"{w['user']}@{w['ip']}"])


def image_uebertragen(img, head, node):
    target = roce_route(head, node) or node.ip
    say(f"  Übertrage {img} -> {node.hostname} ({target}) ...")
    r = subprocess.run(
        f"docker save {shlex.quote(img)} | ssh -o BatchMode=yes -o StrictHostKeyChecking=no "
        f"-p {node.port} {node.user}@{target} docker load", shell=True)
    return r.returncode == 0


def verbinde_und_pruefe(interaktiv):
    if S.mode == "multi" and paramiko is None:
        say("  FEHLER: Python-Paket 'paramiko' fehlt. Installieren mit: pip install paramiko")
        return None
    nodes = baue_knoten()
    for n in nodes[1:]:
        while True:
            try:
                n.run("true", timeout=30)
                say(f"  SSH zu {n.user}@{n.ip}: OK")
                break
            except Exception as e:
                say(f"  SSH zu {n.user}@{n.ip} fehlgeschlagen: {type(e).__name__}: {e}")
                if not interaktiv:
                    return None
                i = ask_choice("Wie weiter?", ["Erneut versuchen", "Passwort neu eingeben",
                                               "Abbrechen"], 2)
                if i == 2:
                    return None
                if i == 1:
                    n.password = getpass.getpass("    SSH-Passwort (leer = SSH-Schlüssel): ")
                    PASSWORDS[n.ip] = n.password
                    for w in S.workers:
                        if w["ip"] == n.ip:
                            w["key_auth"] = not n.password
                n.close()
    say("\n  Erkunde die Knoten ...")
    tools = {}
    for n in nodes:
        try:
            tools[n.ip] = discover(n)
        except Exception as e:
            say(f"  FEHLER: {e}")
            return None
    say()
    say(f"  {'Host':<14} {'IP':<16} {'Mgmt':<10} {'RoCE':<22} {'RAM frei/ges.':<14} "
        f"{'Platte':>7}  docker")
    for n in nodes:
        t = tools[n.ip]
        roce = ",".join(p.ibdev for p in n.ports) or "-"
        say(f"  {n.hostname[:14]:<14} {n.ip:<16} {n.mgmt_if[:10]:<10} {roce[:22]:<22} "
            f"{t.get('memavail_gib', '?'):>5}/{t.get('memtotal_gib', '?'):<7} GiB "
            f"{t.get('disk_avail_gib', '?'):>4} GiB  {t.get('docker')}")
    hard, soft = [], []
    for n in nodes:
        t = tools[n.ip]
        if t.get("docker") != "ok":
            hard.append(f"{n.hostname}: docker ohne sudo nicht nutzbar "
                        f"(sudo usermod -aG docker {n.user}, dann neu anmelden)")
        if t.get("cache") != "ok":
            hard.append(f"{n.hostname}: {S.hf_cache} nicht beschreibbar")
        if t.get("nvsmi") != "ok":
            soft.append(f"{n.hostname}: nvidia-smi fehlt – keine Leistungsmessung")
    if S.mode == "multi":
        for n in nodes:
            if tools[n.ip].get("rsync") != "ok":
                hard.append(f"{n.hostname}: rsync fehlt (sudo apt install rsync)")
        for n in nodes[1:]:
            if roce_route(nodes[0], n) is None:
                soft.append(f"{nodes[0].hostname} -> {n.hostname}: kein direkter RoCE-Link, "
                            f"Kopien und NCCL laufen über das Management-Netz")
        missing = [n.hostname for n in nodes if tools[n.ip].get("hostnccl") != "ok"]
        if missing and not S.nccl_ib_disable:
            say(f"\n  Die Spark-NCCL-Bibliothek fehlt auf: {', '.join(missing)} "
                f"({S.nccl_lib}/libnccl.so.2).")
            if interaktiv and ask_yes("Trotzdem fortfahren, NCCL läuft dann über TCP-Sockets "
                                      "(langsamer, nicht vergleichbar mit RoCE)?", False):
                S.nccl_ib_disable = True
            else:
                hard.append("Spark-NCCL fehlt (siehe README, Abschnitt Voraussetzungen)")
        for w in S.workers:
            if ssh_batch_ok(w):
                continue
            say(f"\n  Head -> {w['user']}@{w['ip']}: keine passwortlose SSH-Verbindung. "
                f"Sie wird für das Kopieren der Modelle (rsync) gebraucht.")
            if interaktiv and ask_yes("SSH-Schlüssel jetzt einrichten?", True):
                ssh_schluessel_einrichten(w)
            if ssh_batch_ok(w):
                say("  Passwortlose SSH-Verbindung: OK")
            else:
                hard.append(f"Head -> {w['ip']}: keine passwortlose SSH-Verbindung")
    for p in soft:
        say(f"  HINWEIS: {p}")
    for p in hard:
        say(f"  FEHLER:  {p}")
    if hard:
        return None
    if S.mode == "multi":
        token_verteilen(nodes)
    memtotal = min(float(tools[n.ip]["memtotal_gib"]) for n in nodes)
    say(f"\n  Vorabprüfung bestanden. RAM je Knoten (kleinster Wert): {memtotal:.1f} GiB")
    return nodes, memtotal


def pruefe_images(nodes, models, interaktiv):
    need = {}
    for m in models:
        lad = ladder(m, len(nodes))
        if lad:
            img = model_image(m)
            need[img] = max(need.get(img, 0), max(lad))
    ok_all = True
    for img, nn in need.items():
        for n in nodes[:nn]:
            rc, _, _ = n.run(f"docker image inspect {shlex.quote(img)} >/dev/null 2>&1",
                             timeout=60)
            if rc == 0:
                say(f"  Image {img} auf {n.hostname}: vorhanden")
                continue
            if n.local:
                say(f"  FEHLER: Image {img} fehlt auf dem Head ({n.hostname}). "
                    f"Bitte bauen oder laden (docker pull / docker load).")
                ok_all = False
                continue
            say(f"  Image {img} fehlt auf {n.hostname}.")
            if interaktiv and ask_yes("Jetzt vom Head übertragen (docker save | docker load)?",
                                      True):
                if image_uebertragen(img, nodes[0], n):
                    continue
            ok_all = False
    return ok_all


def erfasse_knoten():
    say("  Dieser Rechner ist der HEAD-Knoten: hier läuft das Skript, hier liegen die")
    say("  Ergebnisse, von hier werden die Modelle auf die anderen DGX kopiert.")
    say()
    ips = local_ipv4()
    if ips:
        say("  Gefundene Adressen auf diesem Rechner:")
        for ifn, ip in ips:
            say(f"    {ifn:<16} {ip}")
    S.head_ip = ask("Management-IP dieses Rechners (Head)", S.head_ip or default_route_ip(),
                    check_ip)
    old = S.workers
    n = ask_int("Wie viele WEITERE DGX (Worker) gehören zum Cluster?", len(old) or 2, 1, 15)
    workers = []
    for i in range(n):
        o = old[i] if i < len(old) else {}
        say(f"\n  Worker {i + 1} von {n}:")
        used = {S.head_ip} | {w["ip"] for w in workers}
        ip = ask("  Management-IP", o.get("ip"),
                 lambda v: check_ip(v) or ("IP bereits vergeben." if v in used else None))
        user = ask("  SSH-Benutzer", o.get("user") or getpass.getuser())
        port = ask_int("  SSH-Port", o.get("port", 22), 1, 65535)
        pw = getpass.getpass("    SSH-Passwort (Enter = SSH-Schlüssel verwenden): ")
        PASSWORDS[ip] = pw
        workers.append(dict(ip=ip, user=user, port=port, key_auth=not pw))
    S.workers = workers
    say()
    i = ask_choice("Wie sollen mehrere Knoten zusammenarbeiten?", [
        "Pipeline-Parallel (PP) – jeder Knoten rechnet einen Schichtblock (robust, Standard)",
        "Tensor-Parallel (TP) – jede Schicht wird auf alle Knoten verteilt "
        "(Q- und KV-Köpfe müssen teilbar sein)"], 2 if S.parallel == "tp" else 1)
    S.parallel = "tp" if i == 1 else "pp"


def erfasse_pfade():
    def chk_models(v):
        if not os.path.isfile(v):
            return "Datei nicht gefunden."
        try:
            lade_modelle(v)
        except Exception as e:
            return f"Datei ungültig: {e}"
        return None
    S.models_path = os.path.abspath(ask("Pfad zur models.json",
                                        S.models_path or os.path.join(HERE, "models.json"),
                                        chk_models))
    lade_modelle(S.models_path)
    hint = " – muss auf ALLEN Knoten unter demselben Pfad liegen" if S.mode == "multi" else ""
    S.hf_cache = os.path.abspath(os.path.expanduser(ask(
        f"HuggingFace-Cache{hint}",
        S.hf_cache or os.path.expanduser("~/.cache/huggingface"))))
    S.image = ask("vLLM-Container-Image", S.image or DEFAULTS.get("image") or DEFAULT_IMAGE)
    if S.mode == "multi":
        S.nccl_lib = ask("Verzeichnis der Spark-NCCL-Bibliothek (libnccl.so.2) auf allen Knoten",
                         S.nccl_lib or DEFAULT_NCCL)
        S.nccl_ib_disable = False
    token_uebernehmen()
    say(f"  HF-Token: {'gespeichert in ' + S.envfile if S.envfile else 'keiner (nur öffentliche Modelle)'}"
        f" – ändern beim nächsten Programmstart.")


def waehle_modelle(mcfg, n_nodes):
    models = mcfg["models"]
    say(f"  {'Nr':>3}  {'Modell':<34} {'Quant':<12} {'GiB':>6}  {'Stufen':<9} aktiv")
    for i, m in enumerate(models, 1):
        lad = ladder(m, n_nodes)
        st = ",".join(map(str, lad)) if lad else f"–(≥{m.get('min_nodes', 1)})"
        say(f"  {i:>3}  {m['label'][:34]:<34} {m.get('quant', '')[:12]:<12} "
            f"{float(m['gib']):>6.1f}  {st:<9} {'ja' if m.get('enabled', True) else 'nein'}")
    say("\n  'Stufen' = Knotenzahlen, auf denen das Modell gemessen wird; '–' = passt nicht auf")
    say(f"  {n_nodes} DGX und wird mit Begründung übersprungen.")
    aktiv = [i for i, m in enumerate(models) if m.get("enabled", True)]
    if S.model_ids and all(any(m["id"] == x for m in models) for x in S.model_ids):
        dflt = ",".join(str(i + 1) for i, m in enumerate(models) if m["id"] in S.model_ids)
    else:
        dflt = "aktiv"

    def chk(v):
        try:
            parse_auswahl(v, len(models), aktiv)
        except ValueError:
            return "Ungültige Auswahl. Beispiele: alle | aktiv | 1,3,5-7"
        return None
    sel = parse_auswahl(ask("Welche Modelle messen? (alle | aktiv | z. B. 1,3,5-7)", dflt, chk),
                        len(models), aktiv)
    chosen = [models[i] for i in sel]
    S.model_ids = [m["id"] for m in chosen]
    return chosen


def waehle_matrix(mcfg, n_nodes):
    wls = mcfg["_workloads"]
    concs = [int(c) for c in mcfg["_concurrency"]]
    say("  Lastprofile (Workloads):")
    for w in wls:
        np_ = w.get("num_prompts")
        nps = (", ".join(f"c{k}:{v}" for k, v in np_.items()) if isinstance(np_, dict) else "auto")
        say(f"    {w['name']:<10} Eingabe {w['input_len']:>5} / Ausgabe {w['output_len']:>5} "
            f"Tokens   Prompts je Stufe: {nps}")
    say(f"  Gleichzeitige Anfragen (Concurrency): {', '.join(map(str, concs))}")
    full = not S.workloads or (set(S.workloads) == {w['name'] for w in wls}
                               and set(S.concurrency) == set(concs))
    if ask_yes("Komplette Matrix messen (alle Workloads x alle Concurrency-Stufen)?", full):
        S.workloads = [w["name"] for w in wls]
        S.concurrency = concs
    else:
        names = [w["name"] for w in wls]

        def chk(lst):
            def f(v):
                try:
                    parse_auswahl(v, len(lst), range(len(lst)))
                except ValueError:
                    return "Ungültige Auswahl."
                return None
            return f
        say("  Workloads: " + ", ".join(f"{i}) {n}" for i, n in enumerate(names, 1)))
        sel = parse_auswahl(ask("Welche Workloads?", "alle", chk(names)), len(names), [])
        S.workloads = [names[i] for i in sel]
        say("  Concurrency: " + ", ".join(f"{i}) {c}" for i, c in enumerate(concs, 1)))
        sel = parse_auswahl(ask("Welche Concurrency-Stufen?", "alle", chk(concs)), len(concs), [])
        S.concurrency = [concs[i] for i in sel]
    if n_nodes > 1:
        say()
        i = ask_choice("Welche Knotenstufen je Modell?", [
            "Ganze Leiter (z. B. 1, 2, 3 Knoten) – zeigt, was zusätzliche DGX bringen",
            "Nur die größte mögliche Knotenzahl"], 2 if S.stages == "max" else 1)
        S.stages = "max" if i == 1 else "leiter"
    else:
        S.stages = "leiter"


def zeige_plan(plan, skipped, shapes, models, nodes, matrix):
    head = nodes[0]
    dl_total = 0.0
    q = S.aufgabe == "qualitaet"
    for m in sorted(models, key=lambda x: float(x["gib"])):
        sh = shapes[m["repo"]]
        present = have_model(head, m["repo"])
        if not present:
            dl_total += float(m["gib"])
        w = sh.get("weights_gib") or float(m["gib"])
        art = "Hybrid" if sh.get("n_lin") else "Transformer"
        say(f"\n  {m['label']} [{m.get('quant', '')}]  {m['repo']}")
        say(f"    Gewichte {w:.1f} GiB ({'gemessen' if sh.get('weights_gib') else 'models.json'})"
            f", {art}, Q-Köpfe {sh.get('n_q_heads') or '?'}, KV-Köpfe "
            f"{sh.get('n_kv_heads') or '?'}{', MLA' if sh.get('mla') else ''}, "
            f"Checkpoint lokal: {'ja' if present else 'nein – wird geladen'}")
        if not present:
            z = zugang(m)
            if z == "GESPERRT":
                say(f"    ACHTUNG: kein Zugriff auf {m['repo']} – "
                    + ("Freigabe auf huggingface.co/" + m["repo"] + " beantragen."
                       if S.envfile else "gesperrtes Modell, beim Programmstart HF-Token angeben."))
            elif z == "NICHT GEFUNDEN":
                say(f"    ACHTUNG: {m['repo']} existiert auf huggingface.co nicht (Tippfehler?).")
            elif z == "OK":
                say("    Zugriff auf huggingface.co: OK")
        for it in [p for p in plan if p["m"]["id"] == m["id"]]:
            b = it["bud"]
            pp_size, tp_size = aufteilung(it["n"])
            flag = "OK" if b["fits"] else "KNAPP"
            say(f"    {it['n']} Knoten (PP={pp_size}, TP={tp_size}, util {it['util']}, "
                f"Seqs {it['mns']}, Länge {it['max_len']}): Gewichte/Knoten "
                f"{b['weights_gib']:5.1f} GiB -> KV-Pool {b['kv_pool_gib']:5.1f} GiB  [{flag}]")
            if q:
                say(f"      Suiten: {', '.join(it['suites'])}"
                    + ("" if "toolcalls" in it["suites"] or "toolcalls" not in S.q_suites
                       else "  (Tool-Calling entfällt: kein tool_parser)"))
                if it["mns"] < S.q_concurrency:
                    say(f"      HINWEIS: Server bedient nur {it['mns']} Anfragen gleichzeitig, "
                        f"{S.q_concurrency} werden geschickt – der Rest wartet, Timeout "
                        f"großzügig lassen.")
        for mm, n, why in skipped:
            if mm["id"] == m["id"]:
                say(f"    {n or '-'} Knoten: ÜBERSPRUNGEN – {why}")
    say("\n  [KNAPP] = der KV-Pool reicht nicht für alle Sequenzen in voller Länge; vLLM")
    say("  bedient dann weniger Anfragen gleichzeitig. Die Messung läuft trotzdem.")
    if dl_total:
        say(f"\n  Noch zu laden: ca. {dl_total:.0f} GiB, frei auf dem Head: "
            f"{head.disk_free:.0f} GiB.")
        if 0 <= head.disk_free < dl_total + 20:
            say("  ACHTUNG: Der Platz reicht nicht für alle Modelle. Der Lauf bricht bei dem Modell")
            say("  ab, das nicht mehr passt, und macht mit dem nächsten weiter.")
    if q:
        say(f"\n  Gesamt: {len(plan)} Modelle, je ein Serverstart auf der kleinsten passenden "
            f"Stufe, {len(skipped)} Modelle übersprungen.")
    else:
        say(f"\n  Gesamt: {len(plan)} Serverstarts, {len(plan) * len(matrix)} Messungen, "
            f"{len(skipped)} übersprungene Stufen.")


def sitzung_speichern():
    os.makedirs(S.home, exist_ok=True)
    data = asdict(S)
    path = os.path.join(S.home, f"sitzung_{S.run_id}.json")
    for p in (path, LAST_SESSION):
        with open(p, "w") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
    return path


def sitzung_laden(path):
    with open(path) as fh:
        data = json.load(fh)
    for k, v in data.items():
        if hasattr(S, k):
            setattr(S, k, v)


def bereite_lauf_vor(nodes, memtotal):
    mcfg = lade_modelle(S.models_path)
    models = [m for m in mcfg["models"] if m["id"] in S.model_ids]
    if not models:
        say("  FEHLER: keines der gewählten Modelle steht in der models.json.")
        return None
    log("Lese die config.json der Modelle (Speicherbilanz) ...")
    shapes = {}
    for m in models:
        shapes[m["repo"]] = ensure_shape_safe(nodes[0], m)
    if S.aufgabe == "qualitaet":
        plan, skipped = build_plan_q(models, shapes, memtotal, len(nodes))
        matrix = []
    else:
        plan, skipped = build_plan(models, shapes, memtotal, len(nodes))
        matrix = build_matrix(mcfg)
    return dict(mcfg=mcfg, models=models, shapes=shapes, plan=plan, skipped=skipped,
                matrix=matrix)


def schreibe_meta(rawdir, nodes, memtotal, prep):
    with open(os.path.join(rawdir, "run_meta.json"), "w") as fh:
        json.dump(dict(sitzung=asdict(S), memtotal_gib=memtotal, act_reserve_gib=ACT_RESERVE_GIB,
                       plan=[dict(repo=i["m"]["repo"], label=i["m"]["label"], nodes=i["n"],
                                  pp_tp=aufteilung(i["n"]), image=model_image(i["m"]),
                                  max_model_len=i["max_len"], max_num_seqs=i["mns"],
                                  util=i["util"], suites=i.get("suites", []))
                             for i in prep["plan"]],
                       skipped=[dict(repo=m["repo"], label=m["label"], nodes=n, grund=w)
                                for m, n, w in prep["skipped"]],
                       shapes=prep["shapes"],
                       matrix=[dict(workload=wl["name"], profile=pr["name"],
                                    input_len=wl["input_len"], output_len=wl["output_len"],
                                    num_prompts=pr["num_prompts"],
                                    max_concurrency=pr["max_concurrency"])
                               for wl, pr in prep["matrix"]],
                       nodes=[dict(hostname=n.hostname, ip=n.ip, mgmt_if=n.mgmt_if,
                                   roce=[vars(p) for p in n.ports]) for n in nodes]),
                  fh, indent=2, default=str)


def run_all(nodes, memtotal, prep):
    head = nodes[0]
    raw_root = os.path.join(S.home, "raw")
    rawdir = os.path.join(raw_root, S.run_id)
    resultsdir = os.path.join(S.home, "results")
    for d in (rawdir, resultsdir, os.path.join(S.home, "logs")):
        os.makedirs(d, exist_ok=True)
    plan, matrix = prep["plan"], prep["matrix"]
    schreibe_meta(rawdir, nodes, memtotal, prep)
    ctx = dict(head=head, nodes=nodes, memtotal=memtotal, shapes=prep["shapes"], matrix=matrix,
               raw_root=raw_root, rawdir=rawdir, resultsdir=resultsdir, rows=[], done=0,
               total=len(plan) * len(matrix))
    for m, n, why in prep["skipped"]:
        r = row_from_result(dict(basis(m, n), status="SKIPPED"), None, 0, why)
        ctx["rows"].append(r)
        ablauf(m, f"Stufe {n or '-'}: übersprungen – {why}")
    write_csv(ctx["rows"], resultsdir)
    log(f"Start: {ctx['total']} Messungen über {len(plan)} Serverstarts. Rohdaten: {rawdir}")
    groups = {}
    for it in plan:
        groups.setdefault(it["m"]["repo"], []).append(it)
    t0 = time.time()
    try:
        for items in groups.values():
            fahre_modell(ctx, items)
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer – räume auf ...")
        try:
            stop_server(head)
            stop_ray(nodes)
        except Exception:
            pass
        teardown(nodes)
        path = write_csv(ctx["rows"], resultsdir)
        log(f"Teilergebnisse: {path}")
        return 130
    path = write_csv(ctx["rows"], resultsdir)
    zusammenfassung(ctx["rows"])
    say()
    say(f"  Dauer:              {(time.time() - t0) / 3600:.1f} h")
    say(f"  Ergebnis (breit):   {path}")
    say(f"  Ergebnis (lang):    {resultsdir}/<modell>_<n>nodes_<quant>_{S.run_id}.csv")
    say(f"  Rohdaten/Logs:      {rawdir}")
    say(f"  Ablauf je Modell:   {os.path.join(S.home, 'logs')}")
    say(f"  Transferprotokoll:  {os.path.join(S.home, 'transfer_log.csv')}")
    say(f"  Report/Grafiken:    python3 {os.path.basename(__file__)} -> Auswertung erstellen")
    return 0


def pakete_fehlen(namen):
    import importlib.util
    return [p for p in namen if importlib.util.find_spec(p) is None]


def pakete_pruefen(namen, zweck, interaktiv):
    fehlt = pakete_fehlen(namen)
    if not fehlt:
        say(f"  Python-Pakete für {zweck}: OK")
        return True
    say(f"  Für {zweck} fehlen Python-Pakete: {', '.join(fehlt)}")
    if interaktiv and ask_yes(f"Jetzt installieren ({os.path.basename(sys.executable)} -m pip "
                              f"install {' '.join(fehlt)})?", True):
        r = subprocess.run([sys.executable, "-m", "pip", "install", *fehlt])
        if r.returncode == 0 and not pakete_fehlen(namen):
            return True
        say("  Installation fehlgeschlagen – siehe README, Abschnitt Voraussetzungen "
            "(virtuelle Umgebung).")
    return False


def quality_args():
    return ["--since", S.q_since, "--lcb-limit", str(S.q_lcb_limit),
            "--lcb-max-tokens", str(S.q_lcb_max_tokens), "--max-tokens", str(S.q_max_tokens),
            "--concurrency", str(S.q_concurrency), "--request-timeout", str(S.q_request_timeout),
            "--tool-trials", str(S.q_tool_trials)]


def q_pakete():
    need = ["huggingface_hub"]
    if "evalplus" in S.q_suites:
        need.append("datasets")
    return need


def daten_vorladen():
    if S.q_suites == ["toolcalls"]:
        return True
    say("  Lade die Datensätze der Suiten in den Cache (nur beim ersten Mal spürbar) ...")
    r = subprocess.run([sys.executable, QUALITY_PY, "--nur-daten", "--suite",
                        ",".join(S.q_suites)] + quality_args(),
                       env=dict(os.environ, HF_HOME=S.hf_cache))
    return r.returncode == 0


def mitschreiben(cmd, logp):
    with open(logp, "w") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, env=dict(os.environ, HF_HOME=S.hf_cache,
                                                 PYTHONUNBUFFERED="1"))
        for line in p.stdout:
            fh.write(line)
            fh.flush()
            print("    " + line.rstrip("\n"), flush=True)
        return p.wait()


def qualitaet_modell(ctx, it):
    head, nodes = ctx["head"], ctx["nodes"]
    m, n = it["m"], it["n"]
    used = nodes[:n]
    image = model_image(m)
    serve = m.get("serve") or {}
    out = os.path.join(ctx["resultsdir"], f"quality_{_slug(m['id'])}_{_slug(S.run_id)}.csv")
    pp_size, tp_size = aufteilung(n)
    log("")
    log(f"================ Qualität {m['label']} [{m.get('quant', '')}] auf {n} Knoten "
        f"(PP={pp_size}, TP={tp_size}) ================")
    ablauf(m, f"=== Qualität {m['label']} auf {n} Knoten, Suiten {it['suites']} ===")
    try:
        distribute(head, nodes, m, n)
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        log(f"  FEHLER bei Download/Verteilung: {msg[:400]} – Modell wird übersprungen.")
        ablauf(m, f"Qualität: Verteilung fehlgeschlagen – {msg[:500]}")
        teardown(nodes)
        return None, f"Verteilung fehlgeschlagen: {msg[:150]}"
    try:
        start_containers(used, head, image, ctx["raw_root"], serve)
        if n > 1:
            install_ray(used)
            start_ray(used, head, used)
        t0 = time.time()
        ok, err, attempts = start_server_retrying(head, used, used, m, it, serve)
        tag = f"{_slug(m['id'])}_n{n}_qualitaet"
        save_serve_log(head, ctx["rawdir"], tag)
        if not ok:
            log(f"  FEHLER beim Serverstart (Versuch {attempts}): {err[:600]}")
            ablauf(m, f"Qualität: Serverstart fehlgeschlagen – {err[:500]}")
            return None, f"Serverstart fehlgeschlagen: {err[:150]}"
        log(f"  Server bereit nach {time.time() - t0:.0f} s (Versuch {attempts}).")
        if S.smoke:
            gok, text = smoke_generate(head, m["repo"])
            log(f"  Probe-Generierung: {text[:200]!r}")
            ablauf(m, f"Qualität: Probe {'OK' if gok else 'FEHLER'}: {text[:300]!r}")
        cmd = [sys.executable, "-u", QUALITY_PY, "--model", m["repo"], "--label", m["label"],
               "--quant", m.get("quant", ""), "--nodes", str(n), "--run-id", S.run_id,
               "--base-url", f"http://127.0.0.1:{SERVE_PORT}/v1",
               "--suite", ",".join(it["suites"]), "--out", out] + quality_args()
        logp = os.path.join(ctx["rawdir"], f"quality_{_slug(m['id'])}.log")
        rc = mitschreiben(cmd, logp)
        save_serve_log(head, ctx["rawdir"], tag)
        ablauf(m, f"Qualität: quality.py beendet (rc={rc}), Ergebnis {out}")
        if not os.path.isfile(out):
            return None, f"quality.py ohne Ergebnis (rc={rc}), Log {logp}"
        return out, ""
    except KeyboardInterrupt:
        raise
    except Exception as e:
        log(f"  FEHLER bei {m['label']}: {type(e).__name__}: {e}")
        ablauf(m, f"Qualität: Abbruch {type(e).__name__}: {e}")
        return None, f"{type(e).__name__}: {e}"[:150]
    finally:
        try:
            stop_server(head)
            stop_ray(used)
        except Exception:
            pass
        teardown(nodes)


def lese_quality(path):
    with open(path, newline="") as fh:
        return {(r["suite"], r["metrik_name"]): r for r in csv.DictReader(fh)}


def _zahl(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def endstand_feld(d, suite):
    p = d.get((suite, "pass@1"))
    if not p or _zahl(p["wert"]) is None:
        return "—"
    txt = f"{_zahl(p['wert']):.1f}"
    a = d.get((suite, "angekommene_antworten"))
    ges = int(_zahl(p.get("n_aufgaben")) or 0)
    if a and _zahl(a["wert"]) is not None and int(_zahl(a["wert"])) < ges:
        txt += f" ⚠{int(_zahl(a['wert']))}/{ges}"
    t = d.get(("diagnose", f"abgeschnitten_{suite}"))
    if t and (_zahl(t["wert"]) or 0) >= 10:
        txt += f" ✂{_zahl(t['wert']):.0f}%"
    return txt


def endstand(ergebnisse):
    say()
    say("=" * 74)
    say("  Endstand Qualität")
    say("=" * 74)
    say(f"  {'Modell':<30} {'Kn':>2}  {'LiveCodeBench':<18} {'HumanEval+':<16} "
        f"{'MBPP+':<16} Hop max/Mittel")
    for m, n, path, grund in ergebnisse:
        if not path:
            say(f"  {m['label'][:30]:<30} {n or '-':>2}  KEIN ERGEBNIS – {grund}")
            continue
        d = lese_quality(path)
        hmax = d.get(("toolcalls", "hop_depth_max"), {}).get("wert", "")
        hmean = d.get(("toolcalls", "hop_depth_mean"), {}).get("wert", "")
        hop = f"{hmax}/{hmean}" if hmax != "" else "—"
        say(f"  {m['label'][:30]:<30} {n:>2}  {endstand_feld(d, 'livecodebench'):<18} "
            f"{endstand_feld(d, 'humaneval+'):<16} {endstand_feld(d, 'mbpp+'):<16} {hop}")
    say()
    say("  Pass@1 in %.  ⚠ n/m = nur n von m Antworten kamen an (Timeout/Verbindung) – der")
    say("  Wert ist dann eine UNTERGRENZE.  ✂ = Anteil der Antworten, die am Token-Limit")
    say("  endeten (ab 10 % angezeigt) – auch das macht den Wert zur Untergrenze.")


def run_quality(nodes, memtotal, prep):
    raw_root = os.path.join(S.home, "raw")
    rawdir = os.path.join(raw_root, S.run_id)
    resultsdir = os.path.join(S.home, "results")
    for d in (rawdir, resultsdir, os.path.join(S.home, "logs")):
        os.makedirs(d, exist_ok=True)
    schreibe_meta(rawdir, nodes, memtotal, prep)
    ctx = dict(head=nodes[0], nodes=nodes, raw_root=raw_root, rawdir=rawdir,
               resultsdir=resultsdir)
    ergebnisse = []
    for m, n, why in prep["skipped"]:
        ablauf(m, f"Qualität übersprungen – {why}")
        ergebnisse.append((m, n, None, f"übersprungen: {why[:120]}"))
    log(f"Start: Qualitätsmessung für {len(prep['plan'])} Modelle. Rohdaten: {rawdir}")
    t0 = time.time()
    try:
        for it in prep["plan"]:
            path, grund = qualitaet_modell(ctx, it)
            ergebnisse.append((it["m"], it["n"], path, grund))
    except KeyboardInterrupt:
        log("Abbruch durch Benutzer – räume auf ...")
        teardown(nodes)
        endstand(ergebnisse)
        return 130
    endstand(ergebnisse)
    say()
    say(f"  Dauer:              {(time.time() - t0) / 3600:.1f} h")
    say(f"  Ergebnisse:         {resultsdir}/quality_<modell>_{S.run_id}.csv")
    say(f"  Protokolle:         {rawdir}/quality_<modell>.log")
    say(f"  Report/Grafiken:    python3 {os.path.basename(__file__)} -> Auswertung erstellen")
    return 0


def starte_lauf(nodes, memtotal, prep):
    if S.aufgabe == "qualitaet":
        return run_quality(nodes, memtotal, prep)
    return run_all(nodes, memtotal, prep)


def starte_hintergrund(session_path):
    unit = f"dgxbench-{_slug(S.run_id)}"
    logf = os.path.join(S.home, "raw", f"{S.run_id}.log")
    os.makedirs(os.path.dirname(logf), exist_ok=True)
    cmd = (f"{shlex.quote(sys.executable)} -u {shlex.quote(os.path.abspath(__file__))} "
           f"--sitzung {shlex.quote(session_path)} --ohne-fragen > {shlex.quote(logf)} 2>&1")
    r = subprocess.run(["systemd-run", "--user", f"--unit={unit}", "--same-dir",
                        f"--setenv=HOME={os.path.expanduser('~')}", "/bin/bash", "-lc", cmd])
    if r.returncode != 0:
        say("  FEHLER: systemd-run ist fehlgeschlagen.")
        return 1
    linger = subprocess.run(["loginctl", "show-user", getpass.getuser(), "-p", "Linger"],
                            capture_output=True, text=True).stdout.strip()
    say(f"\n  Gestartet als systemd-Unit '{unit}'.")
    say(f"    Fortschritt verfolgen:  tail -f {logf}")
    say(f"    Status / Abbruchgrund:  systemctl --user status {unit}   |   "
        f"journalctl --user -u {unit}")
    say(f"    Abbrechen:              systemctl --user stop {unit}   "
        f"(danach: python3 {os.path.basename(__file__)} -> Aufräumen)")
    if linger != "Linger=yes":
        say(f"\n  ACHTUNG: 'Linger' ist für {getpass.getuser()} aus. Beim Abmelden beendet systemd")
        say(f"  den Lauf. Einmalig einschalten mit: sudo loginctl enable-linger {getpass.getuser()}")
    return 0


def waehle_qualitaet(models):
    say("  Jedes Modell wird EINMAL gemessen – auf der kleinsten Knotenstufe, auf der es mit")
    say("  der nötigen Kontextlänge läuft. Die Qualität hängt nicht von der Knotenzahl ab.")
    say()
    keys = list(SUITE_NAMEN)
    for i, k in enumerate(keys, 1):
        say(f"    {i}) {SUITE_NAMEN[k]}")
    dflt = ",".join(str(keys.index(s) + 1) for s in S.q_suites if s in keys) or "alle"

    def chk(v):
        try:
            parse_auswahl(v, len(keys), [])
        except ValueError:
            return "Ungültige Auswahl. Beispiele: alle | 1,3"
        return None
    sel = parse_auswahl(ask("Welche Suiten messen? (alle | z. B. 1,3)", dflt, chk), len(keys), [])
    S.q_suites = [keys[i] for i in sel]
    need = 4096
    if "livecodebench" in S.q_suites:
        say("\n  LiveCodeBench")
        S.q_lcb_limit = ask_int("Anzahl Aufgaben (80 ergibt etwa ±6 Prozentpunkte)",
                                S.q_lcb_limit, 5, 1000)
        S.q_since = ask("Nur Aufgaben ab Datum (JJJJ-MM-TT, Schutz gegen Kontamination)",
                        S.q_since, lambda v: None if re.fullmatch(r"\d{4}-\d{2}-\d{2}", v)
                        else "Format JJJJ-MM-TT.")
        S.q_lcb_max_tokens = ask_int("Max. Ausgabe-Tokens je Antwort (Denkmodelle brauchen viel)",
                                     S.q_lcb_max_tokens, 1024, 131072)
        need = max(need, S.q_lcb_max_tokens + 4096)
    if "evalplus" in S.q_suites:
        say("\n  HumanEval+ / MBPP+")
        S.q_max_tokens = ask_int("Max. Ausgabe-Tokens je Antwort", S.q_max_tokens, 512, 131072)
        need = max(need, S.q_max_tokens + 2048)
    if "toolcalls" in S.q_suites:
        say("\n  Tool-Calling")
        S.q_tool_trials = ask_int("Anzahl Versuche (bei 5 ist die Streuung größer als die "
                                  "Modellunterschiede)", S.q_tool_trials, 1, 200)
        ohne = [m["label"] for m in models if not m.get("tool_parser")]
        if ohne:
            say(f"  HINWEIS: Ohne 'tool_parser' in der models.json – Tool-Calling entfällt für: "
                f"{', '.join(ohne)}")
    say("\n  Server und Anfragen")
    S.q_max_len = ask_int("Kontextlänge des Servers (max-model-len)", max(S.q_max_len, need),
                          need, 262144)
    S.q_concurrency = ask_int("Gleichzeitige Anfragen (16 hat sich bewährt; mehr treibt langsame "
                              "Modelle in den Timeout)", S.q_concurrency, 1, 128)
    S.q_request_timeout = ask_int("Timeout je Anfrage in Sekunden (ein Timeout zählt als "
                                  "'nicht gelöst')", S.q_request_timeout, 600, 172800)
    say("\n  HINWEIS: Der vom Modell erzeugte Code wird auf diesem Rechner ausgeführt – in einem")
    say("  eigenen Prozess mit 4 GiB Speicher- und Zeitlimit in einem Temp-Verzeichnis, aber")
    say("  ohne Netzwerk-Isolation (wie bei EvalPlus üblich).")


def assistent(aufgabe=None):
    if aufgabe:
        S.aufgabe = aufgabe
    q = S.aufgabe == "qualitaet"
    st = Schritte(9)
    say(f"\n  Aufgabe: {'Qualitätsmessung' if q else 'Leistungsmessung'}")
    st("Betriebsart")
    i = ask_choice("Wie viele DGX Spark sollen verwendet werden?", [
        "Eine DGX (dieser Rechner, ohne Netzwerk)",
        "Mehrere DGX (Cluster, verbunden über RoCE/ConnectX-7)"], 2 if S.mode == "multi" else 1)
    S.mode = "multi" if i == 1 else "single"
    if S.mode == "single":
        st.total = 8
        S.workers = []
        S.parallel = "pp"
        S.head_ip = default_route_ip() or "127.0.0.1"
    else:
        st("Knoten des Clusters")
        erfasse_knoten()
    st("Pfade und Zugang")
    erfasse_pfade()
    st("Verbindung und Vorabprüfung")
    res = verbinde_und_pruefe(True)
    if res is None:
        say("\n  Die Vorabprüfung ist nicht bestanden. Bitte die Punkte oben beheben und neu starten.")
        return 2
    nodes, memtotal = res
    mcfg = lade_modelle(S.models_path)
    while True:
        st("Modelle auswählen")
        models = waehle_modelle(mcfg, len(nodes))
        if q:
            st("Qualitäts-Einstellungen")
            waehle_qualitaet(models)
        else:
            st("Messmatrix")
            waehle_matrix(mcfg, len(nodes))
        st("Plan und Speicherbilanz")
        prep = bereite_lauf_vor(nodes, memtotal)
        if prep is None:
            return 2
        zeige_plan(prep["plan"], prep["skipped"], prep["shapes"], prep["models"], nodes,
                   prep["matrix"])
        say()
        imgs_ok = pruefe_images(nodes, models, True)
        if q:
            imgs_ok = imgs_ok and pakete_pruefen(q_pakete(), "die Qualitätssuiten", True)
            if imgs_ok and not daten_vorladen():
                say("\n  Die Datensätze ließen sich nicht laden (Netzwerk? siehe Meldung oben).")
                imgs_ok = ask_yes("Trotzdem fortfahren? Betroffene Suiten liefern dann keinen Wert",
                                  False)
        if not prep["plan"]:
            say("\n  Der Plan ist leer – keine der gewählten Stufen ist ausführbar.")
        elif not imgs_ok:
            say("\n  Nicht alle Voraussetzungen sind erfüllt (siehe oben).")
        elif ask_yes("Plan so ausführen?", True):
            break
        if not ask_yes("Zurück zur Modellauswahl?", True):
            return 1
        st.n -= 3
    st("Laufeinstellungen")
    praefix = "qualitaet" if q else "lauf"
    S.run_id = ask("Lauf-ID (Name dieses Laufs)",
                   datetime.datetime.now().strftime(f"{praefix}_%Y%m%d_%H%M"),
                   lambda v: None if re.fullmatch(r"[A-Za-z0-9._-]+", v)
                   else "Nur Buchstaben, Ziffern, Punkt, Unterstrich, Bindestrich.")
    S.home = os.path.abspath(os.path.expanduser(ask(
        "Ausgabeverzeichnis", S.home or os.path.join(HERE, "ergebnisse"))))
    S.smoke = ask_yes("Nach jedem Serverstart eine Probe-Generierung protokollieren "
                      "(erkennt 'läuft, aber Zeichensalat')?", S.smoke)
    if not q and any(m.get("tool_parser") for m in prep["models"]):
        S.tool_check = ask_yes("Tool-Call-Parser je Modell mit einer Probeanfrage prüfen "
                               "(startet vLLM mit --enable-auto-tool-choice)?", S.tool_check)
    S.health_timeout = ask_int("Maximale Wartezeit auf den Serverstart in Sekunden",
                               S.health_timeout, 300, 14400)
    S.start_attempts = ask_int("Startversuche bei transienten Ray-Fehlern", S.start_attempts, 1, 10)
    session_path = sitzung_speichern()
    say(f"\n  Sitzung gespeichert: {session_path}")
    st("Start")
    opts = ["Jetzt im Vordergrund starten (dieses Terminal muss offen bleiben)"]
    can_bg = shutil.which("systemd-run") and all(w.get("key_auth") for w in S.workers)
    if can_bg:
        opts.append("Im Hintergrund als systemd-Unit starten (übersteht das Schließen des "
                    "Terminals)")
    opts.append("Nicht starten – nur Sitzung speichern")
    if not can_bg and S.mode == "multi":
        say("  Hintergrundstart nur mit SSH-Schlüsseln möglich (Passwörter werden nicht gespeichert).")
    i = ask_choice("Wie soll der Lauf starten?", opts, 2 if can_bg else 1)
    choice = opts[i]
    if choice.startswith("Nicht"):
        say(f"\n  Später starten mit: python3 {os.path.basename(__file__)} "
            f"--sitzung {session_path}")
        return 0
    if choice.startswith("Im Hintergrund"):
        return starte_hintergrund(session_path)
    if not (os.environ.get("TMUX") or os.environ.get("STY")):
        say("  HINWEIS: Kein tmux/screen erkannt. Bricht die SSH-Verbindung zu diesem Rechner ab,")
        say("  endet auch der Lauf.")
        if not ask_yes("Trotzdem jetzt starten?", True):
            return 0
    return starte_lauf(nodes, memtotal, prep)


def ohne_fragen():
    if S.mode == "multi" and not all(w.get("key_auth") for w in S.workers):
        say("FEHLER: --ohne-fragen braucht SSH-Schlüssel für alle Worker.")
        return 2
    lade_modelle(S.models_path)
    res = verbinde_und_pruefe(False)
    if res is None:
        return 2
    nodes, memtotal = res
    prep = bereite_lauf_vor(nodes, memtotal)
    if prep is None or not prep["plan"]:
        say("FEHLER: leerer Plan.")
        return 2
    if not pruefe_images(nodes, prep["models"], False):
        return 2
    if S.aufgabe == "qualitaet":
        if not pakete_pruefen(q_pakete(), "die Qualitätssuiten", False) or not daten_vorladen():
            return 2
    return starte_lauf(nodes, memtotal, prep)


def passwoerter_abfragen():
    for w in S.workers:
        if not w.get("key_auth") and w["ip"] not in PASSWORDS:
            PASSWORDS[w["ip"]] = getpass.getpass(f"  SSH-Passwort für {w['user']}@{w['ip']}: ")


def aufraeumen():
    if S.mode == "multi":
        if paramiko is None:
            say("  FEHLER: paramiko fehlt (pip install paramiko).")
            return 2
        passwoerter_abfragen()
    nodes = baue_knoten()
    log("Räume auf: vLLM-Server, Ray, Container ...")
    for n in nodes:
        try:
            n.run(f"docker exec {CONTAINER} ray stop --force >/dev/null 2>&1", timeout=120)
            n.run("pkill -f 'query-gpu=power.draw' >/dev/null 2>&1", timeout=30)
        except Exception as e:
            say(f"  {n.ip}: {type(e).__name__}: {e}")
    teardown(nodes)
    log("Aufgeräumt.")
    return 0


def gefundene_laeufe(results):
    laeufe = {}
    for p in sorted(os.listdir(results)):
        full = os.path.join(results, p)
        if re.fullmatch(r"dgxbench_.+\.csv", p):
            laeufe.setdefault(p[len("dgxbench_"):-4], set()).add("Leistung")
        elif p.startswith("quality_") and p.endswith(".csv"):
            try:
                with open(full, newline="") as fh:
                    for r in csv.DictReader(fh):
                        if r.get("run_id"):
                            laeufe.setdefault(r["run_id"], set()).add("Qualität")
                        break
            except OSError:
                pass
    return laeufe


def auswertung():
    if not pakete_pruefen(["pandas", "matplotlib"], "Report und Grafiken", True):
        return 2
    home = os.path.abspath(os.path.expanduser(ask(
        "Ergebnisverzeichnis", S.home or os.path.join(HERE, "ergebnisse"),
        lambda v: None if os.path.isdir(os.path.join(os.path.expanduser(v), "results"))
        else "Dort gibt es kein Unterverzeichnis 'results'.")))
    laeufe = gefundene_laeufe(os.path.join(home, "results"))
    if not laeufe:
        say("  Keine Ergebnisdateien gefunden.")
        return 1
    ids = sorted(laeufe)
    say("  Gefundene Läufe:")
    for i, k in enumerate(ids, 1):
        say(f"    {i}) {k}  ({', '.join(sorted(laeufe[k]))})")

    def chk(v):
        try:
            parse_auswahl(v, len(ids), [])
        except ValueError:
            return "Ungültige Auswahl. Beispiele: alle | 1,3"
        return None
    sel = parse_auswahl(ask("Welche Läufe auswerten? (alle | z. B. 1,3)", "alle", chk),
                        len(ids), [])
    arg = ",".join(ids[i] for i in sel)
    rc = 0
    for script in ("report.py", "plots.py"):
        say(f"\n  {script} ...")
        r = subprocess.run([sys.executable, os.path.join(HERE, script), "--home", home,
                            "--lauf", arg])
        rc = rc or r.returncode
    say(f"\n  Report:   {os.path.join(home, 'benchmark_report.md')}")
    say(f"  Grafiken: {os.path.join(home, 'grafiken')}")
    return rc


def main():
    ap = argparse.ArgumentParser(prog="dgx_bench.py")
    ap.add_argument("--sitzung", default="")
    ap.add_argument("--ohne-fragen", action="store_true")
    args = ap.parse_args()
    say("=" * 74)
    say("  DGX-Spark-Benchmark  –  Leistung und Coding-Qualität von LLMs auf 1 bis N DGX")
    say("=" * 74)
    if args.ohne_fragen:
        if not args.sitzung:
            say("FEHLER: --ohne-fragen braucht --sitzung <datei>.")
            return 2
        sitzung_laden(args.sitzung)
        token_uebernehmen()
        if S.envfile:
            say(f"  HF-Token: {S.envfile}")
        return ohne_fragen()
    token_schritt()
    if args.sitzung:
        sitzung_laden(args.sitzung)
        say(f"  Sitzung geladen: {args.sitzung} – alle Eingaben sind als Vorschlag vorbelegt.")
        if S.mode == "multi":
            passwoerter_abfragen()
        return assistent()
    opts = ["Leistungsmessung einrichten und starten (Durchsatz, Latenz, Energie)",
            "Qualitätsmessung einrichten und starten (LiveCodeBench, HumanEval+/MBPP+, "
            "Tool-Calling)"]
    if os.path.isfile(LAST_SESSION):
        opts.append("Letzte Sitzung laden (Eingaben als Vorschlag übernehmen)")
    opts += ["Auswertung erstellen (Report und Grafiken aus den Ergebnissen)",
             "Aufräumen (vLLM-Container und Ray auf allen Knoten stoppen)", "Beenden"]
    say()
    i = ask_choice("Was möchtest du tun?", opts, 1)
    choice = opts[i]
    if choice.startswith("Leistung"):
        return assistent("leistung")
    if choice.startswith("Qualität"):
        return assistent("qualitaet")
    if choice.startswith("Letzte"):
        sitzung_laden(LAST_SESSION)
        return assistent()
    if choice.startswith("Auswertung"):
        if os.path.isfile(LAST_SESSION):
            sitzung_laden(LAST_SESSION)
        return auswertung()
    if choice.startswith("Aufräumen"):
        if os.path.isfile(LAST_SESSION):
            sitzung_laden(LAST_SESSION)
        else:
            S.mode = "single"
        return aufraeumen()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        say("\n  Abgebrochen.")
        sys.exit(130)
