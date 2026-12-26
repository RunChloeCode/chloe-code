"""Local GGUF models via llama.cpp's llama-server (OpenAI-compatible on loopback).

Why: the Strata engine is CUDA-only, so a machine without an NVIDIA GPU (Chloe's
laptop) cannot run it. llama.cpp in CPU mode is the local path there. The broker
spawns llama-server for a registered model on first use, waits for readiness, and
the SAME OpenAI-compatible adapter talks to it (base_url 127.0.0.1:<port>/v1,
no auth header). No numbers are invented: a local model reports `reused`/expert
cache as null-and-labelled exactly like a remote provider - llama.cpp does not
expose the engine's counters.
"""
import atexit
import os
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

_servers = {}                      # gguf path -> {"proc": Popen, "port": int}
_lock = threading.Lock()


class LocalError(Exception):
    pass


def _free_port(start=8401):
    for p in range(start, start + 40):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise LocalError("no free loopback port for llama-server")


def find_ggufs(folder):
    """Every .gguf in a folder tree, largest first. mmproj (vision sidecar) skipped."""
    root = Path(folder)
    if not root.is_dir():
        raise LocalError("folder not found: %s" % folder)
    out = []
    for p in root.rglob("*.gguf"):
        if "mmproj" in p.name.lower():
            continue
        out.append({"path": str(p), "size": p.stat().st_size, "name": p.name})
    out.sort(key=lambda x: -x["size"])
    return out


def _ready(port, deadline):
    while time.time() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/v1/models" % port, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def ensure(spec, timeout_s=240):
    """Start llama-server for this model spec if it is not already running; return the port."""
    launcher = spec.get("launcher") or {}
    exe, gguf = launcher.get("exe"), launcher.get("gguf")
    if not exe or not gguf:
        raise LocalError("model has no local launcher")
    with _lock:
        cur = _servers.get(gguf)
        if cur and cur["proc"].poll() is None:
            return cur["port"]
    if not Path(exe).is_file():
        # A moved bundle leaves the previous import's absolute path behind; resolve the
        # bundled launcher relative to this module (app/ -> ../runtime/llamacpp).
        alt = Path(__file__).resolve().parent.parent / "runtime" / "llamacpp" / "llama-server.exe"
        if alt.is_file():
            exe = str(alt)
    if not Path(exe).is_file():
        raise LocalError("llama-server missing: %s" % exe)
    if not Path(gguf).is_file():
        raise LocalError("GGUF missing: %s" % gguf)
    port = int(launcher.get("port") or 0) or _free_port()
    ctx = int(launcher.get("ctx") or 8192)
    threads = int(launcher.get("threads") or max(4, (os.cpu_count() or 8) - 2))
    proc = subprocess.Popen([exe, "-m", gguf, "-c", str(ctx), "-t", str(threads),
                             "--host", "127.0.0.1", "--port", str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            creationflags=0x08000000)
    with _lock:
        _servers[gguf] = {"proc": proc, "port": port}
    if not _ready(port, time.time() + timeout_s):
        stop(gguf)
        raise LocalError("llama-server did not answer /v1/models within %ds" % timeout_s)
    return port


def stop(gguf):
    with _lock:
        cur = _servers.pop(gguf, None)
    if cur and cur["proc"].poll() is None:
        cur["proc"].terminate()
        try:
            cur["proc"].wait(timeout=10)
        except Exception:
            cur["proc"].kill()


def stop_all():
    for g in list(_servers):
        stop(g)


def status():
    out = {}
    with _lock:
        for gguf, cur in _servers.items():
            out[gguf] = {"port": cur["port"], "alive": cur["proc"].poll() is None}
    return out


atexit.register(stop_all)
