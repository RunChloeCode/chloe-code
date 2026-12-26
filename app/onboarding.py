"""onboarding.py — first-run onboarding state machine, health check (doctor), optional autostart.

Chloe c-210 ruling (verify/chloe-c-210.md): resumable 5-step wizard (checks -> connect -> test ->
autostart -> finish), state in chloe_onboarding.json (atomic write, secret-free), one doctor
implementation shared by GET /api/doctor and the wizard's run_checks action, autostart as a
reversible Startup-folder shortcut that is best-effort and never blocks finishing.
OnboardingMixin (c-214): the six Chloe wizard methods moved verbatim from chloe.py
(payload, choice validation, test, action/slow split, stale merge); mixed into Chloe.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import localmodels
import modelcfg
# Self-import (c-214): the moved OnboardingMixin bodies call onboarding.<fn> exactly as they
# did in chloe.py; this line exists solely to preserve body-identity — do not remove. If this
# file is ever imported under a second name (package-qualified, path-loaded, or as __main__)
# the bodies bind to the wrong copy; c-216 test_module_name_gate enforces one sys.modules entry.
import onboarding
import providers
import settings
from settings import (BUILD_ID, HERE, SETTINGS_DEFAULTS, _atomic_write_json,
                      _coerce_setting, _NO_WINDOW)

STEPS = ("checks", "connect", "test", "autostart", "finish")
STEP_TITLES = {"checks": "Check this PC", "connect": "How Chloe answers", "test": "Say hello",
               "autostart": "Start with Windows", "finish": "You're set"}
VERSION = 1
DEFAULT_FILENAME = "chloe_onboarding.json"
ONBOARD_HELLO = "Say hello in one short sentence."
LOG_PATH = HERE / "chloe_engine.log"

# bound the engine-exe hash cache: (path, size, mtime_ns) -> sha256 hex (c-210 A3 note)
_SHA_CACHE: dict = {}


# -- paths (A8: env read at call time, so probes can override in-process) ---------------
def state_path() -> Path:
    v = (os.environ.get("CHLOE_ONBOARDING_PATH") or "").strip()
    return Path(v) if v else HERE / DEFAULT_FILENAME


def startup_dir() -> Path:
    v = (os.environ.get("CHLOE_STARTUP_DIR") or "").strip()
    if v:
        return Path(v)
    appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def shortcut_path() -> Path:
    return startup_dir() / "Chloe.lnk"


def start_cmd_path() -> Path:
    return HERE / "start-chloe.cmd"


# -- state ------------------------------------------------------------------------------
def _blank_step() -> dict:
    return {"done": False, "at": 0.0, "skipped": False, "note": "", "model": ""}


def fresh_state(note: str = "") -> dict:
    now = time.time()
    return {"version": VERSION, "status": "active", "step": "checks",
            "steps": {s: _blank_step() for s in STEPS},
            "choice": {"mode": "", "model": ""},
            "autostart": {"enabled": False, "at": 0.0, "error": ""},
            "runs": 0, "started_at": now, "updated_at": now, "completed_at": 0.0,
            "note": str(note)[:200]}


def _opt_str(v, limit=200) -> str:
    if v is None or isinstance(v, (dict, list, bool)):
        return ""
    return str(v)[:limit]


def _opt_num(v) -> float:
    if isinstance(v, bool) or v is None:
        return 0.0
    try:
        n = float(v)
    except (TypeError, ValueError):
        return 0.0
    return n if n >= 0 else 0.0


def normalize_state(raw) -> dict:
    """Accept what is there, drop what is not valid. Unknown keys never survive a load."""
    state = fresh_state()
    if not isinstance(raw, dict):
        state["note"] = "reset (unreadable file)"
        return state
    if raw.get("status") in ("active", "done", "skipped"):
        state["status"] = raw["status"]
    if raw.get("step") in STEPS:
        state["step"] = raw["step"]
    steps = raw.get("steps")
    if isinstance(steps, dict):
        for s in STEPS:
            src = steps.get(s)
            if isinstance(src, dict):
                tgt = state["steps"][s]
                tgt["done"] = bool(src.get("done"))
                tgt["skipped"] = bool(src.get("skipped"))
                tgt["at"] = _opt_num(src.get("at"))
                tgt["note"] = _opt_str(src.get("note"))
                tgt["model"] = _opt_str(src.get("model"), 120)
    choice = raw.get("choice")
    if isinstance(choice, dict):
        if choice.get("mode") in ("", "builtin", "provider", "local"):
            state["choice"]["mode"] = choice["mode"]
        state["choice"]["model"] = _opt_str(choice.get("model"), 120)
    auto = raw.get("autostart")
    if isinstance(auto, dict):
        state["autostart"]["enabled"] = bool(auto.get("enabled"))
        state["autostart"]["at"] = _opt_num(auto.get("at"))
        state["autostart"]["error"] = _opt_str(auto.get("error"))
    try:
        state["runs"] = max(0, int(raw.get("runs") or 0))
    except (TypeError, ValueError):
        state["runs"] = 0
    state["started_at"] = _opt_num(raw.get("started_at"))
    state["updated_at"] = _opt_num(raw.get("updated_at"))
    state["completed_at"] = _opt_num(raw.get("completed_at"))
    state["note"] = _opt_str(raw.get("note"))
    # an active run always has an unfinished current step or is on finish; done/skipped keep step
    if state["status"] == "active" and state["step"] not in STEPS:
        state["step"] = "checks"
    return state


def load_state() -> tuple[dict, bool]:
    """Return (state, file_exists). Missing -> fresh; corrupt -> fresh active with a note."""
    p = state_path()
    if not p.is_file():
        return fresh_state(), False
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("not an object")
        return normalize_state(raw), True
    except (OSError, ValueError, TypeError):
        st = fresh_state("reset (unreadable file)")
        return st, True


def save_state(state: dict) -> None:
    p = state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(p, state)


def needs_auto_open(fresh: bool, status: str, models_count: int, key_readable: bool) -> bool:
    """c-210 A2: configuration only, never runtime liveness (the engine idle-TTL is transient).

    No file -> open only when nothing can answer: no configured models AND no readable key.
    File exists -> resume only while active. done/skipped -> never.
    """
    if fresh:
        return models_count == 0 and not key_readable
    return status == "active"


def _advance(state: dict) -> None:
    cur = state["step"]
    idx = STEPS.index(cur)
    if idx + 1 >= len(STEPS):
        raise ValueError("already at the last step; use finish")
    state["step"] = STEPS[idx + 1]


def precondition_ok(state: dict, action: str) -> tuple[bool, str]:
    """Single source of state preconditions (c-212 A4): apply() and the unlocked slow path both call it.

    Returns (ok, reason). Payload validation stays in apply(); this covers only transitions that
    depend on the current state, so the two sites cannot drift.
    """
    action = str(action or "").strip().lower()
    st = state if isinstance(state, dict) else {}
    if action == "restart":
        return True, ""
    if action == "sensors":
        return True, ""          # c-276: one-time sensor setup is valid in any state
    if action == "skip":
        if st.get("status") == "done":
            return False, "onboarding is already complete"
        return True, ""
    if st.get("status") != "active":
        return False, "onboarding is not active; restart it first"
    if action in ("run_checks", "autostart"):
        return True, ""
    if action == "choose":
        if st.get("step") != "connect":
            return False, "choose is only valid on the connect step"
        return True, ""
    if action == "test":
        if st.get("step") != "test":
            return False, "test is only valid on the test step"
        return True, ""
    if action == "skip_test":
        if st.get("step") != "test":
            return False, "skip_test is only valid on the test step"
        return True, ""
    if action == "next":
        step = st.get("step")
        if step != "autostart" and not ((st.get("steps") or {}).get(step) or {}).get("done"):
            return False, "step %s is not done yet" % step
        return True, ""
    if action == "finish":
        if st.get("step") != "finish":
            return False, "finish is only valid on the finish step"
        return True, ""
    return False, "unknown onboarding action: " + action


def apply(state: dict, action: str, payload=None) -> dict:
    """Validate and apply one action to a prepared state copy. Raises ValueError on bad input."""
    payload = payload if isinstance(payload, dict) else {}
    st = json.loads(json.dumps(state))          # deep copy; state is plain JSON
    now = time.time()
    st["updated_at"] = now
    action = str(action or "").strip().lower()
    ok, why = precondition_ok(st, action)
    if not ok:
        raise ValueError(why)

    if action == "restart":
        # A6: preserve autostart; clear steps + choice; runs += 1
        fresh = fresh_state()
        st["status"] = "active"
        st["step"] = "checks"
        st["steps"] = fresh["steps"]
        st["choice"] = fresh["choice"]
        st["runs"] = int(st.get("runs") or 0) + 1
        st["completed_at"] = 0.0
        return st

    if action == "skip":
        st["status"] = "skipped"
        return st

    step = st["step"]
    if action == "run_checks":
        ok = max(0, int(payload.get("ok") or 0))
        warn = max(0, int(payload.get("warn") or 0))
        fail = max(0, int(payload.get("fail") or 0))
        s = st["steps"]["checks"]
        s.update(done=True, at=now, note="%d ok, %d warn, %d fail" % (ok, warn, fail))
    elif action == "choose":
        mode = str(payload.get("mode") or "").strip().lower()
        model = str(payload.get("model") or "").strip()[:120]
        if mode not in ("builtin", "provider", "local"):
            raise ValueError("mode must be builtin, provider or local")
        if mode in ("builtin", "local") and not model:
            raise ValueError("model is required for mode " + mode)
        old_model = st["choice"].get("model") or ""
        st["choice"] = {"mode": mode, "model": model}
        s = st["steps"]["connect"]
        s.update(done=True, at=now, note="%s%s" % (mode, (": " + model) if model else ""))
        if model and model != old_model:
            # a different model invalidates the earlier hello check
            st["steps"]["test"] = _blank_step()
    elif action == "test":
        model = str(payload.get("model") or st["choice"].get("model") or "").strip()[:120]
        ok = bool(payload.get("ok"))
        note = _opt_str(payload.get("note"))
        s = st["steps"]["test"]
        if ok:
            s.update(done=True, skipped=False, at=now, model=model,
                     note=("hello ok: " + model)[:200] if not note else note)
        else:
            s.update(done=False, skipped=False, at=0.0, model=model, note=note)
    elif action == "skip_test":
        st["steps"]["test"].update(done=True, skipped=True, at=now, note="skipped")
    elif action == "autostart":
        res_ok = bool(payload.get("ok", True))
        en = bool(payload.get("enabled"))
        err = _opt_str(payload.get("error"))
        st["autostart"] = {"enabled": bool(en and res_ok), "at": now, "error": err}
    elif action == "next":
        cur = st["steps"][step]
        if step == "autostart":
            cur["done"] = True
            cur["at"] = now
        _advance(st)
    elif action == "finish":
        st["status"] = "done"
        st["completed_at"] = now
    else:
        raise ValueError("unknown onboarding action: " + action)
    return st


# -- autostart (Startup-folder shortcut; best-effort, reversible, idempotent) -------------
def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(str(p or "")))


def _ps(command: str, env_extra: dict | None = None, timeout: int = 15):
    """Run a fixed PowerShell fragment with paths passed via env (never string-interpolated)."""
    exe = shutil.which("powershell") or "powershell"
    env = dict(os.environ)
    env.update(env_extra or {})
    return subprocess.run(
        [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW, env=env)


def _read_lnk_target(lnk: Path) -> str:
    cmd = ("if (Test-Path -LiteralPath $env:CHLOE_PS_LNK) {"
           " $ws = New-Object -ComObject WScript.Shell;"
           " $l = $ws.CreateShortcut($env:CHLOE_PS_LNK);"
           " [Console]::Out.Write($l.TargetPath) }")
    r = _ps(cmd, {"CHLOE_PS_LNK": str(lnk)})
    return (r.stdout or "").strip()


def autostart_status() -> dict:
    supported = os.name == "nt" and start_cmd_path().is_file()
    path = shortcut_path()
    exists = path.is_file()
    ours = False
    if exists:
        try:
            ours = _norm(_read_lnk_target(path)) == _norm(start_cmd_path())
        except Exception:
            ours = False
    return {"supported": bool(supported), "enabled": bool(exists and ours), "path": str(path),
            "foreign": bool(exists and not ours), "target_ok": bool(start_cmd_path().is_file())}


def autostart_set(enabled: bool) -> dict:
    """Create/remove ONLY our Startup shortcut. Never raises; returns {ok, enabled, error, path}."""
    path = shortcut_path()
    try:
        if os.name != "nt":
            return {"ok": False, "enabled": False, "path": str(path),
                    "error": "autostart is only supported on Windows"}
        cmd = start_cmd_path()
        if not cmd.is_file():
            return {"ok": False, "enabled": False, "path": str(path),
                    "error": "start-chloe.cmd not found in %s" % cmd.parent}
        if path.is_file():
            cur = _read_lnk_target(path)
            if _norm(cur) != _norm(cmd):
                return {"ok": False, "enabled": False, "path": str(path),
                        "error": "a different Chloe.lnk already exists at %s; not touching it" % path}
        if enabled:
            if path.is_file():
                return {"ok": True, "enabled": True, "path": str(path), "error": ""}
            path.parent.mkdir(parents=True, exist_ok=True)
            ps = ("$ws = New-Object -ComObject WScript.Shell;"
                  " $l = $ws.CreateShortcut($env:CHLOE_PS_LNK);"
                  " $l.TargetPath = $env:CHLOE_PS_TGT;"
                  " $l.WorkingDirectory = $env:CHLOE_PS_WD;"
                  " $l.IconLocation = 'shell32.dll,13';"
                  " $l.Description = 'Chloe local chat (Strata engine)';"
                  " $l.Save()")
            r = _ps(ps, {"CHLOE_PS_LNK": str(path), "CHLOE_PS_TGT": str(cmd),
                         "CHLOE_PS_WD": str(cmd.parent)})
            if r.returncode != 0 or not path.is_file():
                return {"ok": False, "enabled": False, "path": str(path),
                        "error": "could not create shortcut: %s" % ((r.stderr or r.stdout or "").strip()[:160] or "unknown")}
            back = _read_lnk_target(path)
            if _norm(back) != _norm(cmd):
                return {"ok": False, "enabled": False, "path": str(path),
                        "error": "shortcut readback mismatch: %r" % back[:120]}
            return {"ok": True, "enabled": True, "path": str(path), "error": ""}
        # disable
        if not path.is_file():
            return {"ok": True, "enabled": False, "path": str(path), "error": ""}
        os.remove(path)
        if path.is_file():
            return {"ok": False, "enabled": True, "path": str(path),
                    "error": "could not remove shortcut"}
        return {"ok": True, "enabled": False, "path": str(path), "error": ""}
    except Exception as e:
        try:
            still = shortcut_path().is_file()
        except Exception:
            still = False
        return {"ok": False, "enabled": still, "path": str(path),
                "error": "%s: %s" % (type(e).__name__, str(e)[:180])}


# -- hardware sensors: one-time elevated LibreHardwareMonitor setup (c-276) ----------------
# Owner (2026-12-23): "LibreHardwareMonitor's web server is not ideal for a new user. This should
# work on its own like all other features do." LHM's web server is off by default
# (runWebServerMenuItem=false), needs elevation to read CPU/fans/board/pump sensors, and a logon
# task with highest privileges is the only way it starts silently at every logon. One elevated
# PowerShell (ONE UAC accept) runs: stop LHM -> edit config -> schtasks ONLOGON HIGHEST ->
# start LHM -> write a result JSON. The server polls the result; a stale result is rejected by
# mtime (it must not predate the spawn). Paths are baked into the generated script as PS
# single-quoted literals (env vars do not survive ShellExecute elevation).
SENSORS_TASK = "ChloeLibreHardwareMonitor"
SENSORS_URL = "http://127.0.0.1:8085/data.json"
SENSORS_TIMEOUT_S = 120
_SENSORS_PS1 = """$ErrorActionPreference = 'Stop'
$exe = __EXE__
$cfg = __CFG__
$resultPath = __RESULT__
$taskName = __TASK__
$steps = New-Object System.Collections.ArrayList

# >>> Set-LhmConfig
function Set-LhmConfig([string]$path) {
  $bytes = [System.IO.File]::ReadAllBytes($path)
  $bom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
  $text = [System.IO.File]::ReadAllText($path, [System.Text.Encoding]::UTF8)
  $pairs = @{ 'runWebServerMenuItem' = 'true'; 'listenerPort' = '8085' }
  foreach ($k in @('runWebServerMenuItem','listenerPort')) {
    $v = $pairs[$k]
    $rx = '(<add key="' + [regex]::Escape($k) + '" value=")[^"]*(")'
    if ([regex]::IsMatch($text, $rx)) {
      $text = [regex]::Replace($text, $rx, ('${1}' + $v + '${2}'))
    } else {
      $text = [regex]::Replace($text, '</appSettings>', ('<add key="' + $k + '" value="' + $v + '" />' + "`r`n  </appSettings>"))
    }
  }
  $enc = New-Object System.Text.UTF8Encoding($bom)
  [System.IO.File]::WriteAllText($path, $text, $enc)
}
# <<< Set-LhmConfig

function Write-Result([bool]$ok, [string]$err) {
  $obj = [ordered]@{ ok = $ok; steps = @($steps); error = $err; at = [DateTimeOffset]::Now.ToUnixTimeSeconds() }
  $json = $obj | ConvertTo-Json -Compress
  [System.IO.File]::WriteAllText($resultPath, $json, (New-Object System.Text.UTF8Encoding($false)))
}

try {
  Get-Process -Name 'LibreHardwareMonitor' -ErrorAction SilentlyContinue | Stop-Process -Force
  Start-Sleep -Milliseconds 900
  [void]$steps.Add('stopped')
  Copy-Item -LiteralPath $cfg -Destination ($cfg + '.bak') -Force
  Set-LhmConfig $cfg
  [void]$steps.Add('config')
  $tr = '\\"' + $exe + '\\"'
  $out = & schtasks.exe /Create /TN $taskName /TR $tr /SC ONLOGON /RL HIGHEST /F 2>&1
  if ($LASTEXITCODE -ne 0) { throw ('schtasks rc=' + $LASTEXITCODE + ' ' + ($out -join ' ')) }
  [void]$steps.Add('task')
  Start-Process -FilePath $exe
  [void]$steps.Add('started')
  Write-Result $true ''
} catch {
  Write-Result $false ($_.Exception.Message)
  exit 1
}
"""
_SENSORS_CACHE: dict = {"t": 0.0, "task": False, "listen": False}
_SENSORS_SPAWN: dict = {"t": 0.0, "timeout_s": SENSORS_TIMEOUT_S}


def _ps_quote(s) -> str:
    """PowerShell single-quoted literal (doubling embedded quotes)."""
    return "'" + str(s).replace("'", "''") + "'"


def sensors_exe() -> Path:
    env = (os.environ.get("CHLOE_LHM_EXE") or "").strip()
    if env:
        return Path(env)
    return Path.home() / "Tools" / "LibreHardwareMonitor" / "LibreHardwareMonitor.exe"


def sensors_config_path() -> Path:
    env = (os.environ.get("CHLOE_LHM_CFG") or "").strip()
    return Path(env) if env else (sensors_exe().parent / "LibreHardwareMonitor.config")


def _sensors_local_dir() -> Path:
    base = (os.environ.get("LOCALAPPDATA") or "").strip() or str(Path.home())
    return Path(base) / "Chloe"


def sensors_result_path() -> Path:
    env = (os.environ.get("CHLOE_LHM_RESULT") or "").strip()
    return Path(env) if env else (_sensors_local_dir() / "sensors_setup_result.json")


def sensors_script_path() -> Path:
    env = (os.environ.get("CHLOE_LHM_SCRIPT") or "").strip()
    return Path(env) if env else (_sensors_local_dir() / "sensors_setup.ps1")


def build_sensors_ps1(exe=None, cfg=None, result=None, task=None) -> str:
    exe = sensors_exe() if exe is None else exe
    cfg = sensors_config_path() if cfg is None else cfg
    result = sensors_result_path() if result is None else result
    task = SENSORS_TASK if task is None else task
    return (_SENSORS_PS1.replace("__EXE__", _ps_quote(exe)).replace("__CFG__", _ps_quote(cfg))
            .replace("__RESULT__", _ps_quote(result)).replace("__TASK__", _ps_quote(task)))


def _sensors_config_read(cfg: Path) -> dict:
    out = {"web": False, "ip": "", "port": ""}
    try:
        text = cfg.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return out
    for key, name in (("runWebServerMenuItem", "web"), ("listenerIp", "ip"), ("listenerPort", "port")):
        m = re.search(r'<add key="%s" value="([^"]*)"' % re.escape(key), text)
        if m:
            if name == "web":
                out[name] = m.group(1).strip().lower() == "true"
            else:
                out[name] = m.group(1).strip()
    return out


def _sensors_task_registered() -> bool:
    if os.name != "nt":
        return False
    try:
        r = subprocess.run(["schtasks", "/Query", "/TN", SENSORS_TASK, "/FO", "LIST"],
                           capture_output=True, text=True, timeout=8, creationflags=_NO_WINDOW)
        return r.returncode == 0
    except Exception:
        return False


def _sensors_listening() -> bool:
    try:
        with urllib.request.urlopen(SENSORS_URL, timeout=1.2) as r:
            return 200 <= int(getattr(r, "status", 200)) < 300
    except Exception:
        return False


def _sensors_probe(force: bool = False) -> dict:
    now = time.time()
    if force or now - float(_SENSORS_CACHE.get("t") or 0) > 5.0:
        _SENSORS_CACHE.update(t=now, task=_sensors_task_registered(), listen=_sensors_listening())
    return _SENSORS_CACHE


def _sensors_setup_state() -> dict:
    sp = _SENSORS_SPAWN
    if not sp.get("t"):
        return {"state": "idle", "steps": [], "error": "", "elapsed_s": None, "timeout_s": SENSORS_TIMEOUT_S}
    timeout_s = int(sp.get("timeout_s") or SENSORS_TIMEOUT_S)
    elapsed = round(time.time() - float(sp["t"]), 1)
    res = sensors_result_path()
    try:
        st = res.stat()
    except OSError:
        st = None
    if st is not None and st.st_mtime >= float(sp["t"]) - 1.0:
        try:
            d = json.loads(res.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return {"state": "failed", "steps": [], "error": "result unreadable: %s" % e,
                    "elapsed_s": elapsed, "timeout_s": timeout_s}
        return {"state": "ok" if d.get("ok") else "failed", "steps": list(d.get("steps") or []),
                "error": str(d.get("error") or ""), "elapsed_s": elapsed, "timeout_s": timeout_s}
    if elapsed > timeout_s:
        return {"state": "timeout", "steps": [],
                "error": "timed out after %d s — prompt not accepted" % timeout_s,
                "elapsed_s": elapsed, "timeout_s": timeout_s}
    return {"state": "running", "steps": [], "error": "", "elapsed_s": elapsed, "timeout_s": timeout_s}


def sensors_status(force: bool = False) -> dict:
    """Everything the UI/doctor needs to show the one-time sensor setup honestly. No secrets."""
    exe, cfg = sensors_exe(), sensors_config_path()
    c = _sensors_config_read(cfg)
    pr = _sensors_probe(force=force)
    listening = bool(pr.get("listen"))
    return {"supported": os.name == "nt", "exe": str(exe), "exe_present": exe.is_file(),
            "config": str(cfg), "config_present": cfg.is_file(), "config_web": bool(c.get("web")),
            "listener_ip": c.get("ip"), "listener_port": c.get("port"),
            "task": SENSORS_TASK, "task_registered": bool(pr.get("task")),
            "listening": listening, "source": "LibreHardwareMonitor" if listening else None,
            "timeout_s": SENSORS_TIMEOUT_S, "setup": _sensors_setup_state()}


def sensors_setup() -> dict:
    """Spawn the ONE elevated setup PowerShell (one UAC accept). Never raises.

    The launcher is detached (Popen, not waited on): Start-Process -Verb RunAs blocks until the
    consent prompt is answered, so waiting here would time the HTTP request out. The result file
    is the only completion signal; an unanswered prompt ends in state 'timeout' at 120 s.
    """
    if os.name != "nt":
        return {"ok": False, "state": "failed", "error": "sensor setup is only supported on Windows"}
    # C7: a second click while the prompt is open must not spawn a second launcher/schtasks.
    cur = _sensors_setup_state()
    if cur.get("state") == "running":
        return {"ok": True, "state": "running", "already": True, "elapsed_s": cur.get("elapsed_s"),
                "timeout_s": cur.get("timeout_s", SENSORS_TIMEOUT_S)}
    exe, cfg, result, script = sensors_exe(), sensors_config_path(), sensors_result_path(), sensors_script_path()
    if not exe.is_file():
        return {"ok": False, "state": "failed", "error": "LibreHardwareMonitor.exe not found at %s" % exe}
    if not cfg.is_file():
        return {"ok": False, "state": "failed", "error": "LibreHardwareMonitor.config not found at %s" % cfg}
    try:
        result.unlink()
    except FileNotFoundError:
        pass
    except OSError as e:
        return {"ok": False, "state": "failed", "error": "could not clear prior result: %s" % e}
    try:
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text(build_sensors_ps1(exe, cfg, result, SENSORS_TASK), encoding="utf-8")
    except OSError as e:
        return {"ok": False, "state": "failed", "error": "could not write setup script: %s" % e}
    spawn_t = time.time()
    _SENSORS_SPAWN.update(t=spawn_t, timeout_s=SENSORS_TIMEOUT_S)
    cmd = ("$p = Start-Process -FilePath 'powershell' -Verb RunAs -WindowStyle Hidden -PassThru "
           "-ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-WindowStyle','Hidden','-File',%s); exit 0"
           % _ps_quote(str(script)))
    try:
        _ps_detached(cmd)
    except Exception as e:
        _SENSORS_SPAWN["t"] = 0.0
        return {"ok": False, "state": "failed",
                "error": "could not show the Windows prompt: %s: %s" % (type(e).__name__, str(e)[:160])}
    return {"ok": True, "state": "running", "timeout_s": SENSORS_TIMEOUT_S, "script": str(script)}


def _ps_detached(command: str):
    """Start a PowerShell launcher without waiting (the UAC consent prompt may take minutes)."""
    exe = shutil.which("powershell") or "powershell"
    return subprocess.Popen(
        [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=_NO_WINDOW)


# -- doctor (single implementation; A1: run_checks and GET /api/doctor share it) ----------
def _tail_bytes(path: Path, n: int) -> bytes:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        fh.seek(max(0, size - n))
        return fh.read()


def parse_slots(text: str):
    """Last '-> N slots' figure in an engine log chunk, or None."""
    ms = re.findall(r"->\s*(\d+)\s+slots", text or "")
    return int(ms[-1]) if ms else None


def _sha256_prefix(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    hit = _SHA_CACHE.get(key)
    if hit:
        return hit
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    val = h.hexdigest()
    if len(_SHA_CACHE) >= 8:
        _SHA_CACHE.pop(next(iter(_SHA_CACHE)))
    _SHA_CACHE[key] = val
    return val


# c-212 F4: log vocabulary pinned by fixtures in verify/test_onboarding.py.
LOG_ERROR_RX = re.compile(r"\bERR\b|Traceback|RuntimeError|ERROR:")
LOG_TAIL_LINES = 5      # c-210 A4 scope, unchanged; this number is a guess, not measured.


def log_tail_lines(text: str, n: int = LOG_TAIL_LINES) -> list:
    """Last n non-empty stripped lines of a log chunk (behavior identical to c-210 A4 c_log)."""
    return [ln.strip() for ln in (text or "").splitlines() if ln.strip()][-n:]


def log_error_hits(lines) -> list:
    """Lines matching the ruled A4 vocabulary."""
    return [ln for ln in (lines or []) if LOG_ERROR_RX.search(ln)]


def doctor(app, port=None) -> dict:
    """Ordered health checks, each best-effort (an exception becomes a warn row, never a 500)."""
    checks: list[dict] = []

    def add(cid, label, status, detail):
        checks.append({"id": cid, "label": label, "status": status, "detail": str(detail)[:300]})

    def run(cid, label, fn):
        try:
            status, detail = fn()
        except Exception as e:
            status, detail = "warn", "check failed: %s: %s" % (type(e).__name__, str(e)[:160])
        add(cid, label, status, detail)

    def c_server():
        up = round(time.time() - float(getattr(app, "started_wall", time.time())), 1)
        note = (" (tree had uncommitted tracked changes at launch)"
                if str(BUILD_ID).endswith("-dirty") else "")
        return "ok", "127.0.0.1:%s · uptime %s s · build %s%s" % (
            port if port is not None else "?", up, BUILD_ID, note)

    def c_engine_bin():
        exe = str(app.cfg.get("engine_default") or "")
        p = Path(exe)
        if not exe or not p.is_file():
            return "warn", "missing: %s" % (exe or "(engine_default not set)")
        m = re.search(r"(\d+\.\d+\.\d+)", str(p.parent))
        ver = m.group(1) if m else "?"
        sha = _sha256_prefix(p)[:16]
        return "ok", "%s · v%s · %.1f MB · sha256:%s…" % (p.name, ver, p.stat().st_size / 1e6, sha)

    def c_models():
        models = app.cfg.get("models") or []
        problems = modelcfg.validate_config(app.cfg) or []
        local = sum(1 for m in models if m.get("launcher") or m.get("provider"))
        if problems:
            return "warn", "%d models (%d local) · problems: %s" % (len(models), local, "; ".join(problems)[:180])
        return "ok", "%d models (%d local) · engine_default set" % (len(models), local)

    def c_settings():
        if not settings.SETTINGS_PATH.is_file():
            return "ok", "no settings file yet (defaults in use)"
        raw = json.loads(settings.SETTINGS_PATH.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return "warn", "settings file is not a JSON object"
        bad, unknown = [], []
        for k, v in raw.items():
            if k not in SETTINGS_DEFAULTS:
                unknown.append(str(k))
                continue
            try:
                _coerce_setting(k, v)
            except (ValueError, TypeError):
                bad.append(str(k))
        if bad:
            return "warn", "invalid values for: %s%s" % (", ".join(bad[:8]),
                                                         (" · unknown: " + ", ".join(unknown[:5])) if unknown else "")
        return "ok", "%d settings valid%s" % (len(raw), (" · ignored unknown: %d" % len(unknown)) if unknown else "")

    def c_provider():
        enabled = bool((app.settings or {}).get("provider_enabled"))
        ks = providers.key_status("hf")
        present, readable = bool(ks.get("present")), bool(ks.get("readable"))
        if enabled and present and readable:
            return "ok", "egress enabled · hf key present and readable"
        if enabled:
            return "warn", "egress enabled but hf key %s" % ("unreadable" if present else "missing")
        if present:
            return "ok", "egress off (local-only) · hf key present%s" % ("" if readable else " (unreadable)")
        return "ok", "egress off (local-only, default) · no key set"

    def c_hardware():
        hw = app.hw() or {}
        gpus = hw.get("gpus") or []
        ram = hw.get("ram") or {}
        gtxt = ""
        if gpus:
            g = gpus[0]
            tot, used = float(g.get("mem_total_mib") or 0), float(g.get("mem_used_mib") or 0)
            gtxt = "%s · %.0f/%.0f MiB VRAM used" % (g.get("name") or "GPU", used, tot)
        rtxt = ""
        if ram:
            rtxt = " · RAM %.1f/%.1f GiB available" % ((ram.get("avail") or 0) / 1073741824.0,
                                                       (ram.get("total") or 0) / 1073741824.0)
        if not gpus:
            return "warn", "no GPU detected" + rtxt
        return "ok", gtxt + rtxt

    def c_sensors():
        st = sensors_status()
        if st["listening"]:
            return "ok", "LibreHardwareMonitor web server answering on 127.0.0.1:8085"
        if not st["exe_present"]:
            return "warn", "LibreHardwareMonitor.exe not found at %s" % st["exe"]
        bits = []
        if not st["config_web"]:
            bits.append("web server off in config")
        if not st["task_registered"]:
            bits.append("logon task not registered")
        if st["config_web"] and st["task_registered"]:
            bits.append("task registered but not answering — run schtasks /run /tn " + SENSORS_TASK)
        return "warn", "not enabled — one-time setup (" + "; ".join(bits) + ")"

    def c_engine():
        eng = app.engine
        if eng is not None:
            eng._reap()
        status = eng.status if eng else "stopped"
        if eng and status == "error":
            return "fail", "error: %s" % ((eng.error or "")[:180] or "engine failed")
        if not eng or not eng.alive():
            return "warn", "stopped (loads on demand)"
        if status != "ready":
            return "warn", "%s (pid %s)" % (status, eng.proc.pid if eng.proc else "?")
        return "ok", "ready · pid %s · model %s · ctx %s" % (eng.proc.pid if eng.proc else "?",
                                                             eng.model_id, eng.max_context)

    def c_slots():
        if not LOG_PATH.is_file():
            return "warn", "engine log missing (no load yet)"
        n = parse_slots(_tail_bytes(LOG_PATH, 262144).decode("utf-8", "replace"))
        if n is None:
            return "warn", "no '-> N slots' line in the last load"
        return "ok", "%d slots (last load in log)" % n

    def c_log():
        if not LOG_PATH.is_file():
            return "warn", "engine log missing"
        txt = _tail_bytes(LOG_PATH, 65536).decode("utf-8", "replace")
        lines = log_tail_lines(txt)
        if not lines:
            return "ok", "log empty"
        hits = log_error_hits(lines)
        if hits:
            return "warn", "error text in last %d lines: %s" % (len(lines), hits[-1][:160])
        return "ok", "no errors in last %d lines · %s" % (len(lines), lines[-1][:140])

    def c_disk():
        du = shutil.disk_usage(str(HERE.drive) + "\\")
        free = du.free / 1073741824.0
        tot = du.total / 1073741824.0
        if free < 5.0:
            return "warn", "%.1f GiB free of %.1f GiB (low)" % (free, tot)
        return "ok", "%.1f GiB free of %.1f GiB" % (free, tot)

    run("server", "Server", c_server)
    run("engine_bin", "Engine binary", c_engine_bin)
    run("models_config", "models.json", c_models)
    run("settings", "Settings", c_settings)
    run("provider_key", "Provider key", c_provider)
    run("hardware", "Hardware", c_hardware)
    run("sensors", "Hardware sensors", c_sensors)
    run("engine_state", "Engine", c_engine)
    run("slots", "Cache slots", c_slots)
    run("log_tail", "Engine log", c_log)
    run("disk", "Disk", c_disk)
    summary = {"ok": sum(1 for c in checks if c["status"] == "ok"),
               "warn": sum(1 for c in checks if c["status"] == "warn"),
               "fail": sum(1 for c in checks if c["status"] == "fail")}
    return {"ts": time.time(), "checks": checks, "summary": summary}

class OnboardingMixin:
    """First-run wizard methods mixed into Chloe (c-214; verbatim from chloe.py)."""

    # -- c-210 first-run onboarding wizard + doctor ---------------------------
    def onboarding_payload(self, port=None) -> dict:
        """GET /api/onboarding: state + available choices + autostart status. No secrets."""
        with self.onboarding_lock:
            state, exists = onboarding.load_state()
        is_fresh = not exists
        models = []
        for m in self.cfg.get("models") or []:
            kind = "local" if (m.get("launcher") or m.get("provider")) else "builtin"
            ctx = 0
            args = m.get("args") or []
            for i, a in enumerate(args[:-1]):
                if a == "--max-context":
                    try:
                        ctx = int(args[i + 1])
                    except ValueError:
                        pass
            models.append({"id": m["id"], "name": m.get("name") or m["id"],
                           "kind": kind, "context": ctx})
        ks = providers.key_status("hf")
        provider = {"enabled": bool((self.settings or {}).get("provider_enabled")),
                    "key_present": bool(ks.get("present")),
                    "key_readable": bool(ks.get("readable"))}
        eng = self.engine
        if eng is not None:
            eng._reap()
        engine = {"status": eng.status if eng else "stopped",
                  "alive": bool(eng and eng.alive()),
                  "ready": bool(eng and eng.alive() and eng.status == "ready"),
                  "model": eng.model_id if eng else None}
        auto = onboarding.needs_auto_open(bool(is_fresh), str(state.get("status") or "active"),
                                          len(models), provider["key_readable"])
        return {"state": state, "fresh": bool(is_fresh), "auto_open": bool(auto),
                "available": {"models": models, "provider": provider, "engine": engine},
                "autostart": onboarding.autostart_status(),
                "sensors": onboarding.sensors_status()}

    def _validate_onboarding_choice(self, mode: str, model: str) -> None:
        if mode not in ("builtin", "provider", "local"):
            raise ValueError("mode must be builtin, provider or local")
        try:
            spec = self.model(model) if model else None
        except KeyError:
            raise ValueError("unknown model: " + model)
        if mode == "builtin":
            if not model:
                raise ValueError("model is required for mode builtin")
            if spec.get("launcher") or spec.get("provider"):
                raise ValueError("not a built-in model: " + model)
        elif mode == "local":
            if not model:
                raise ValueError("model is required for mode local")
            if not (spec.get("launcher") or spec.get("provider")):
                raise ValueError("not a local model: " + model)
        elif mode == "provider":
            if not (self.settings or {}).get("provider_enabled"):
                raise ValueError("provider egress is disabled; enable provider_enabled first")
            ks = providers.key_status("hf")
            if not (ks.get("present") and ks.get("readable")):
                raise ValueError("no readable provider token is set")
            if model and not (spec.get("provider") and (spec.get("provider") or {}).get("id") != "local"):
                raise ValueError("not an online provider model: " + model)
        else:
            raise ValueError("mode must be builtin, provider or local")

    def onboarding_test(self, model: str) -> dict:
        """Step 3 real check: load the model and ask it to say hello. One usage row, no transcript."""
        model = str(model or "").strip()
        if not model:
            raise ValueError("model is required to run the hello check")
        try:
            spec = self.model(model)
        except KeyError:
            raise ValueError("unknown model: " + model)
        if self.paused:
            return {"ok": False, "model": model, "reason": "paused",
                    "error": "generation is paused by the owner kill switch"}
        prov = spec.get("provider") or {}
        launcher = spec.get("launcher")
        t0 = time.time()
        if prov:
            kind = "local" if launcher else "provider"
            if not launcher and not (self.settings or {}).get("provider_enabled"):
                return {"ok": False, "model": model, "kind": kind,
                        "error": "provider egress is disabled (provider_enabled false)"}
            try:
                pid = prov.get("id") or "hf"
                key = ""
                if launcher:
                    _port = localmodels.ensure(spec, timeout_s=60)
                    prov["base_url"] = "http://127.0.0.1:%d/v1" % _port
                    pid = "local"
                if not key and pid != "local":
                    key = providers.read_key(pid)
                client = providers.ProviderClient(prov)
                res = providers.chat_once(client, [{"role": "user", "content": onboarding.ONBOARD_HELLO}],
                                          key, sampling={"temperature": 0.0, "top_p": 1.0, "top_k": 1},
                                          max_tokens=16, timeout=20)
                text = str(res.get("message") or "").strip()
                ok = bool(text)
                return {"ok": ok, "model": model, "kind": kind, "text": text[:300],
                        "finish": res.get("finish"), "wall_s": round(time.time() - t0, 2),
                        "error": "" if ok else "empty reply"}
            except Exception as e:
                return {"ok": False, "model": model, "kind": kind,
                        "error": ("%s: %s" % (type(e).__name__, e))[:300],
                        "wall_s": round(time.time() - t0, 2)}
        eng = self.engine
        if eng is not None:
            eng._reap()
            if eng.busy or getattr(eng, "suggesting", False):
                return {"ok": False, "model": model, "kind": "builtin", "reason": "busy",
                        "error": "engine is busy; finish the current answer first"}
        timed_out = [False]
        try:
            guard_s = float(os.environ.get("CHLOE_ONBOARD_TEST_WALL_S", "60") or 60)
        except ValueError:
            guard_s = 60.0

        def _stop():
            timed_out[0] = True
            try:
                e = self.engine
                if e is not None:
                    e.request_stop()
            except Exception:
                pass

        timer = threading.Timer(guard_s, _stop)
        timer.daemon = True
        timer.start()
        last_ids = [None]

        def _tok(ids):
            last_ids[0] = ids

        def _ignore(_status):
            pass

        try:
            result = self.generate(
                model, [{"role": "user", "content": onboarding.ONBOARD_HELLO}],
                {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 0},
                16, "off", _tok, _ignore, telemetry=False, allow_fold=False, notes=False,
                conv=None, skip_transcript=True, caller="probe")
            text = ""
            if last_ids[0]:
                try:
                    text = self.langs[model].decode(last_ids[0])
                except Exception:
                    text = ""
            text = re.sub(r"<\|[^|>]{0,32}\|>", "", text or "").strip()
            if not text:
                text = str(getattr(self, "_answer_buf", "") or "").strip()
            finish = result.get("finish") or ""
            ok = bool(text) and finish in ("stop", "length")
            cur = self.engine
            status = cur.status if cur else "stopped"
            err = ""
            if not ok:
                err = ("timed out after %.0f s" % guard_s) if timed_out[0] else ("no usable answer (finish %s)" % finish)
            return {"ok": ok, "model": model, "kind": "builtin", "text": text[:300],
                    "finish": finish, "tokens": result.get("tokens"),
                    "ttft_s": result.get("first_token_s"),
                    "wall_s": round(time.time() - t0, 2), "status": status, "error": err,
                    "reason": "timeout" if (not ok and timed_out[0]) else ""}
        except Exception as e:
            cur = self.engine
            return {"ok": False, "model": model, "kind": "builtin",
                    "reason": "timeout" if timed_out[0] else "error",
                    "error": ("%s: %s" % (type(e).__name__, e))[:300],
                    "wall_s": round(time.time() - t0, 2),
                    "status": cur.status if cur else "stopped"}
        finally:
            timer.cancel()

    def onboarding_action(self, body: dict, port=None) -> dict:
        """POST /api/onboarding actions (owner-gated by the handler).

        c-212 F1: slow actions (run_checks / test / autostart) release onboarding_lock while the
        slow work runs, then re-acquire, reload state and merge through onboarding.apply, so a
        concurrent Skip/restart is never clobbered (apply re-validates every transition; A4
        precondition shared via onboarding.precondition_ok). autostart additionally holds
        autostart_lock across PowerShell + state write (A2) so shortcut and state cannot diverge.
        """
        action = str((body or {}).get("action") or "").strip().lower()
        if not action:
            raise ValueError("action is required")
        if action == "sensors":
            # c-276: one-time elevated LHM setup; allowed in ANY onboarding state (not a step).
            res = onboarding.sensors_setup()
            payload = self.onboarding_payload(port)
            payload["sensors_setup"] = res
            payload["sensors"] = onboarding.sensors_status(force=True)
            return payload
        if action in ("run_checks", "test", "autostart"):
            with self.onboarding_lock:
                state, _fresh = onboarding.load_state()
                ok, why = onboarding.precondition_ok(state, action)
                if not ok:
                    raise ValueError(why)
            return self._onboarding_slow_action(action, body, state, port)
        with self.onboarding_lock:
            state, _fresh = onboarding.load_state()
            if action in ("restart", "skip"):
                state = onboarding.apply(state, action)
                onboarding.save_state(state)
                return self.onboarding_payload(port)
            extra = {}
            if action == "choose":
                mode = str((body or {}).get("mode") or "").strip().lower()
                model = str((body or {}).get("model") or "").strip()
                self._validate_onboarding_choice(mode, model)
                state = onboarding.apply(state, "choose", {"mode": mode, "model": model})
            elif action == "skip_test":
                state = onboarding.apply(state, "skip_test")
            elif action in ("next", "finish"):
                state = onboarding.apply(state, action)
            else:
                raise ValueError("unknown onboarding action: " + action)
            onboarding.save_state(state)
        payload = self.onboarding_payload(port)
        payload.update(extra)
        return payload

    def _onboarding_slow_action(self, action: str, body: dict, snapshot: dict, port=None) -> dict:
        """c-212 F1: run slow work unlocked, then reload + apply under onboarding_lock."""
        extra = {}
        if action == "run_checks":
            d = onboarding.doctor(self, port=port)
            extra["checks"] = d["checks"]
            extra["summary"] = d["summary"]
            transition_payload = {"ok": d["summary"]["ok"], "warn": d["summary"]["warn"],
                                  "fail": d["summary"]["fail"]}
        elif action == "test":
            model = str((body or {}).get("model") or snapshot.get("choice", {}).get("model") or "").strip()
            res = self.onboarding_test(model)
            extra["test"] = res
            transition_payload = {"ok": bool(res.get("ok")), "model": model,
                                  "note": str(res.get("error") or "")}
        else:  # autostart: A2 - hold autostart_lock across PowerShell + state write
            with self.autostart_lock:
                res = onboarding.autostart_set(bool((body or {}).get("enabled")))
                extra["autostart_result"] = res
                transition_payload = {"ok": bool(res.get("ok")),
                                      "enabled": bool(res.get("enabled")),
                                      "error": str(res.get("error") or "")}
                return self._onboarding_merge_slow(action, transition_payload, extra, port)
        return self._onboarding_merge_slow(action, transition_payload, extra, port)

    def _onboarding_merge_slow(self, action: str, transition_payload: dict, extra: dict,
                               port=None) -> dict:
        """Re-acquire onboarding_lock, reload state, apply; concurrent winner is never clobbered."""
        stale, stale_reason = False, ""
        with self.onboarding_lock:
            state, _fresh = onboarding.load_state()
            try:
                state = onboarding.apply(state, action, transition_payload)
            except ValueError as e:
                # A5: visible stale branch - concurrent Skip/restart/finish won; persist nothing.
                stale, stale_reason = True, str(e)
                try:
                    sys.stderr.write("onboarding: stale %s not merged: %s\n" % (action, stale_reason))
                    sys.stderr.flush()
                except Exception:
                    pass
            else:
                onboarding.save_state(state)
        payload = self.onboarding_payload(port)
        payload.update(extra)
        if stale:
            payload["stale"] = True
            payload["stale_reason"] = stale_reason
        return payload
