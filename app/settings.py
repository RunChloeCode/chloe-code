"""settings.py — settings defaults/limits/coercion, paths, tiny helpers (Stage 8, cut 5a)."""
import json
import os
import sys
import secrets
import subprocess
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


SETTINGS_PATH = HERE / "chloe_settings.json"
# A queued request must be able to wait out the longest work it can be queued behind.
# There is no server-side generation cap (the 900 s figure used by the harness is its own
# observation cap, not a server bound): this floor is derived from the longest CLEAN
# generation measured on this box - 809.3 s (verify/probe_degenerate.jsonl) - plus headroom.
# The old 300 s bound answered "busy" while the server was still happily generating the very
# work the request was queued behind (clean walls 231.5-809.3 s, measured), which is the
# contradiction M4/V2 surfaced. Overridable upward via the validated `queue_max_s` setting;
# a value below this floor is rejected at the settings write, never applied (Chloe's ruling,
# 2026-12-16).
# Chloe's D2 (2026-12-16): the typed 503 over a genuinely-over-cap queue wait must stay
# covered. CHLOE_QUEUE_MAX_S is a TEST-ONLY hook (verify/test_queue_bound.py starts a scratch
# server with a tiny bound to exercise the 503); it deliberately bypasses the settings floor
# validation, so it is never a production path and must not be set on a live server.
QUEUE_MAX_S = int(os.environ.get("CHLOE_QUEUE_MAX_S", "900") or 900)
# c-62 perf A/B: CHLOE_NOOP_ONTOKEN=1 makes the per-token handler a no-op (bounds Python headroom).
NOOP_ONTOKEN = os.environ.get("CHLOE_NOOP_ONTOKEN", "") == "1"
# Backpressure probe (c-62 item 6): reader-side wait on the SSE token queue.
PUT_BLOCK = {"calls": 0, "blocked": 0, "block_ms": 0.0, "max_ms": 0.0}

SETTINGS_DEFAULTS = {"shared": False, "thinking": "high", "temperature": 1.0,
                     "top_p": 0.95, "top_k": 20, "max_tokens": None, "seed": None,
                     # c-329: telemetry is SIDECAR-ONLY — the line is reported on `done`
                     # (`telemetry` / `telemetry_text`) and never written into the prompt
                     # (a changing tail costs the whole prefix cache: reused 0 / 3,513 ms vs
                     # sidecar reused 7,132 / 88 ms, c-328 E1). False suppresses the sidecar.
                     # `telemetry_every` was retired with the prompt injection (c-329).
                     "telemetry": False, "notes": True,
                     # (c-276) the °C/°F display unit is a per-browser ui preference (chloe.ui), not a server setting
                     # Per-client request rate cap for /api/generate and /v1 (requests per 60 s). 0 = off.
                     "rate_limit_per_min": 0,
                     # A queued request waits at most this long (seconds). None = the
                     # QUEUE_MAX_S floor (900 = the measured longest clean generation plus
                     # headroom). A value below the floor is rejected at the write: a queue
                     # shorter than the work it waits for is the contradiction this setting
                     # exists to remove.
                     "queue_max_s": None,
                     # Provider egress is OPT-IN (Chloe's D-P2 amendment, 2026-12-16): the
                     # machine's default posture stays local; external models refuse with a
                     # typed error until the owner enables this deliberately.
                     "provider_enabled": False,
                     # Agent runtime settings. These MUST be declared here: _load_settings
                     # drops unknown keys, so a key the code reads but the defaults omit is
                     # silently unconfigurable - which is how the state dir and approval TTL
                     # were ignored in the first end-to-end park test.
                     "agent_root": "",                 # prefill for the run root
                     "agent_state_dir": "",            # "" = %PROGRAMDATA%\chloe\state
                     "approval_ttl_s": 900,            # how long a parked command waits
                     "auto_compress": True, "compress_at": 0.8,
                     # Loop breaker mode. report = detect only (default); count3/progress
                     # are available for measurement but can cut legitimate answers.
                     "loop_mode": "report",
                     # c-208 next-prompt suggestion: after a finished UI turn, one bounded prediction
                     # request on the idle engine (POST /api/suggest); the composer shows it as ghost
                     # text, Tab/Right accepts, Esc dismisses. Default on (Chloe c-208 ruling).
                     "prompt_suggestion": True}
EFFORTS = ("off", "low", "high", "xhigh")

# Who is speaking. Written by the handler that KNOWS the transport, never inferred at
# record time - the missing caller is what let 136 probes be recorded as the owner's
# speech. "ui" is deliberately NOT the default: absent means unknown, and unknown is
# the honest answer. Chloe's ruling 3, 2026-12-14.
CALLERS = ("ui", "duet", "review", "engineer", "probe", "harness")


def caller_of(handler, body) -> str:
    raw = str((body or {}).get("caller") or handler.headers.get("X-Chloe-Caller") or "")
    raw = raw.strip().lower()
    return raw if raw in CALLERS else "unknown"


def _num(s):
    try:
        return float(str(s).strip())
    except (TypeError, ValueError):
        return None


def _safe_int(v, default: int = 0) -> int:
    """Coerce a measurement to int without letting a malformed field kill a record."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


SETTINGS_LIMITS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.05, 0.999),
    "top_k": (1, 64),
    "max_tokens": (1, 32768),
    "seed": (0, 2**31 - 1),
    "compress_at": (0.0, 0.95),
    "rate_limit_per_min": (0, 10000),
    "approval_ttl_s": (5, 86400),
    # Engine idle release. 0 disables it (the old behaviour: hold the engine until the process dies).
    # Default 600 s: the owner's briefs take 47-120 s and reading one takes minutes, so a 10-minute window
    # almost never pays a cold start (~12 s arena path), while a forgotten session releases 35 GiB RAM and
    # 20.5 GiB VRAM instead of holding them for hours.
    "engine_idle_ttl_s": (0, 86400),
    "queue_max_s": (1, 86400),
}


def _coerce_setting(key, v):
    """Validate one setting. Raises ValueError, which do_POST turns into a 400."""
    if key in ("shared", "telemetry", "notes", "auto_compress", "provider_enabled", "prompt_suggestion"):
        if isinstance(v, bool):
            return v
        raise ValueError(f"{key} must be true or false")
    if key == "thinking":
        if v in EFFORTS:
            return v
        raise ValueError("thinking must be one of " + ", ".join(EFFORTS))
    if key == "loop_mode":
        if v in ("report", "count3", "progress"):
            return str(v)
        raise ValueError("loop_mode must be one of report, count3, progress")
    # STRING SETTINGS THAT ARE NOT NUMERIC.
    #
    # DEFECT FOUND by running the restore path (2026-12-18): agent_root and agent_state_dir are declared as ""
    # in SETTINGS_DEFAULTS but were never handled here, so they fell through to the numeric branch below and
    # raised f"{key} must be a number". restore_data() coerces EVERY key in SETTINGS_DEFAULTS, so it hit
    # agent_root on the first pass and refused EVERY backup -- including the one it had just taken. The UI posts
    # the bundle straight back (web/app.js:434), so backup/restore was broken for every user, and only a
    # non-default settings file with reachable keys would have shown it. Nine keys could hit this path.
    if key in ("agent_root", "agent_state_dir"):
        if v is None:
            return ""
        if isinstance(v, (str, int, float)) and not isinstance(v, bool):
            return str(v)
        raise ValueError(f"{key} must be a path string")
    if v is None or v == "":
        if key in ("max_tokens", "seed", "queue_max_s"):
            return None
        raise ValueError(f"{key} must be a number")
    if isinstance(v, bool):
        raise ValueError(f"{key} must be a number")
    n = _num(v)
    if n is None:
        raise ValueError(f"{key} must be a number")
    if key == "max_tokens" and n == 0:
        return None                 # 0 = "until done", same as unset
    lo, hi = SETTINGS_LIMITS[key]
    if not lo <= n <= hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    if key == "queue_max_s" and n < QUEUE_MAX_S:
        # The invariant is queue wait >= the work it waits for; QUEUE_MAX_S is the floor
        # derived from the measured longest clean generation. A smaller queue gives up on
        # work the server is still generating - the exact contradiction this removes.
        raise ValueError(f"queue_max_s must be >= {QUEUE_MAX_S} "
                         f"(the measured longest-generation floor)")
    return int(n) if key in ("top_k", "max_tokens", "seed",
                             "queue_max_s", "rate_limit_per_min") else float(n)


def _atomic_write_json(path: Path, obj):
    """Write via a temp file + os.replace, so a crash can't truncate the settings."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str):
    """Replace a text file atomically (used by restore/archive, never by the turn writer)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _restart_process():
    """Replace this process image with a fresh server, preserving argv and env."""
    try:
        os.execv(sys.executable, [sys.executable] + sys.argv)
    except Exception:
        traceback.print_exc()
        os._exit(1)


_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

API_KEY_FILE = HERE / "chloe_api_key.txt"
OWNER_TOKEN_FILE = HERE / "chloe_owner_token.txt"
ADMIN_AUDIT = HERE / "admin_audit.jsonl"
# The owner lock is a local authority gate, not an OS boundary: it controls what this
# process will do for a caller, and it records who asked. Sliding idle timeout, in memory
# only, so a server restart returns to locked. Override for tests with CHLOE_OWNER_IDLE_S.
OWNER_IDLE_S = max(1, int(os.environ.get("CHLOE_OWNER_IDLE_S", str(15 * 60)) or 900))


def owner_token(create: bool = True) -> str:
    """The token the owner presents once to unlock. Separate from the API key."""
    env = (os.environ.get("CHLOE_OWNER_TOKEN") or "").strip()
    if env:
        return env
    try:
        k = OWNER_TOKEN_FILE.read_text(encoding="utf-8").strip()
        if k:
            return k
    except OSError:
        pass
    if not create:
        return ""
    k = "owner-" + secrets.token_urlsafe(32)
    OWNER_TOKEN_FILE.write_text(k + "\n", encoding="utf-8")
    return k


def audit_event(action: str, target: str = "", before=None, after=None,
                result: str = "ok", client: str = "") -> None:
    """Append one owner/admin action. Never pass a key or token in before/after."""
    entry = {"t": round(time.time(), 2), "action": str(action), "target": str(target),
             "before": before, "after": after, "result": str(result),
             "client": str(client or "")[:120]}
    try:
        with open(ADMIN_AUDIT, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
    except Exception:
        traceback.print_exc()



def api_key(create: bool = True) -> str:
    """The key an OpenAI-compatible client presents to talk to Chloe.

    Precedence: CHLOE_API_KEY in the environment, then chloe_api_key.txt beside this file, then
    (if create) a freshly generated one written there. "She generates" it literally: the first run
    that needs a key makes one, and every request that lacks it is refused with 401.
    """
    env = (os.environ.get("CHLOE_API_KEY") or "").strip()
    if env:
        return env
    try:
        k = API_KEY_FILE.read_text(encoding="utf-8").strip()
        if k:
            return k
    except OSError:
        pass
    if not create:
        return ""
    k = "chloe-" + secrets.token_urlsafe(24)
    API_KEY_FILE.write_text(k + "\n", encoding="utf-8")
    return k


def rotate_api_key() -> str:
    """Replace the stored key. Old clients are refused from the next request on."""
    k = "chloe-" + secrets.token_urlsafe(24)
    API_KEY_FILE.write_text(k + "\n", encoding="utf-8")
    return k


USAGE_LOG = Path(os.environ.get("CHLOE_USAGE_LOG") or (HERE / "usage_log.jsonl"))
CACHE_EVENTS = Path(os.environ.get("CHLOE_CACHE_EVENTS") or (HERE / "cache_events.jsonl"))


# Windows: child console programs (git, nvidia-smi, powershell, the engine) must not flash a
# console window when chloe.py itself has no console (started detached / by a hidden launcher).


def _build_id(root=None) -> str:
    """c-212 F2: short git hash of HEAD the running process was launched from.

    Appends "-dirty" when tracked files differ from HEAD at launch (`git diff --quiet HEAD --`;
    untracked files are ignored on purpose: untracked noise is worse than the staleness it hides).
    Failure split (c-212 A6b): rev-parse fails -> "unknown" (identity unknown); diff fails ->
    bare hash (identity known, dirtiness unknown).
    """
    base = str(HERE if root is None else root)
    try:
        r = subprocess.run(["git", "-C", base, "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW)
    except Exception:
        return "unknown"
    head = (r.stdout or "").strip()
    if r.returncode != 0 or not head:
        return "unknown"
    try:
        d = subprocess.run(["git", "-C", base, "diff", "--quiet", "HEAD", "--"],
                           capture_output=True, text=True, timeout=5, creationflags=_NO_WINDOW)
    except Exception:
        return head
    if d.returncode == 1:
        return head + "-dirty"
    return head


BUILD_ID = _build_id()
