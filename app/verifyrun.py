"""c-231 V: the verify subsystem — read-only recipe detection + bounded runner.

Owner-only in v1 (the agent may read the persisted run record; it has no tool to invoke a run).
Fixes Chloe's five pre-first-run findings (c230_verdict.md) plus R1-R8 (chloe-c-231.md):

  * read-only proof: python runs `-m pytest -q -p no:cacheprovider` with
    PYTHONDONTWRITEBYTECODE=1; the root tree is snapshotted (rel path + kind + size + sha256,
    dirs included) before and after. The proof covers the ROOT SUBTREE ONLY (`.git` excluded
    and recorded in tree_scope); writes outside the root (npm cache, tmp, coverage) are not
    observed. A negative-control unit test shows the proof can fail (read_only: false).
  * Windows argv: argv[0] is resolved with shutil.which at detection, recorded as
    resolved_argv0 and executed. c-240 R8: the python interpreter is resolved PER ROOT —
    candidate ladder root venvs (.venv, venv, env, .env) -> PATH python3/python/py -> server
    sys.executable; each candidate is probed in the recipe's own invocation shape
    (`<cand> -m pytest --version`, 8 s timeout, stdin closed, PYTHONDONTWRITEBYTECODE=1,
    cwd=root) and the first exit-0 probe wins (dedupe keeps the first occurrence, so ladder
    order determines `source`). Detection stays symbolic (`<python>` argv[0]) and the chosen
    interpreter is rebound into recipe.argv / argv_executed / resolved_argv0. No interpreter
    with pytest -> tool_missing (recipe still reported), never a known-failing run.
  * tool_missing: recipe detected but argv[0] not resolvable -> status `tool_missing`,
    code `tool_missing`, recipe still reported — never `no_recipe`.
  * vacuous pass: exit 0 with parsed tests_run == 0 -> status `pass` + pass_empty: true +
    flags ["pass_empty"]. Exit 0 with unparsable output (node/make) -> pass_empty false,
    tests_unparsed true, flags ["tests_unparsed"] (null != 0, R1).
  * truncation + tree-kill: output drained on a reader thread into a 64 KB TAIL buffer (the
    last cap bytes are kept, so pytest's summary line survives truncation and counts still
    parse — A2); overflow sets truncated: true and keeps draining. Timeout -> taskkill /F /T
    /PID on Windows (killpg on POSIX); a bounded join records reaped/pipe_closed (R4:
    killed != pipe closed). A timeout can never classify as pass: timeout forces status
    timeout, exit_code None (never the kill rc) and flags ["timeout"] (A1).
  * concurrency: runs are serialised by a process-wide lock `_RUN_LOCK` around snapshot ->
    run -> snapshot, so the read-only proof never interleaves between two runs (A3).
  * pytest exit 5 / "no tests ran" with nonzero exit -> error, code `no_tests_collected` (R2).
  * argv[0] resolved at detection but gone at run -> error, code `argv0_unresolved_at_run`
    (R5); other spawn failures -> `spawn_failed`.
  * retention: keep last VERIFY_KEEP_RUNS runs (pruned on save); count exposed; archival
    deferred and stated in the list response (R6).
  * exit_code is always a present key (None on no_recipe/tool_missing) (R8).
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

VERIFY_TIMEOUT_S = 120.0
VERIFY_MAX_OUTPUT_BYTES = 64 * 1024
VERIFY_KEEP_RUNS = 50
VERIFY_OUTPUT_TAIL_CHARS = 8000
STATUSES = ("pass", "fail", "error", "timeout", "no_recipe", "tool_missing")
RECIPE_KINDS = ("python", "node", "make")
TREE_EXCLUDE = (".git",)                 # recorded in tree_scope, not assumed
NPM_PLACEHOLDER_RX = re.compile(r"no test specified", re.I)

DEFERRALS = {
    "node_pm": "npm only for node (yarn/pnpm deferred)",
    "make": "make only for make (no portable substitute)",
    "archival": ("keep last %d runs globally (all recipes share one store), pruned on save; "
                 "indefinite archival deferred") % VERIFY_KEEP_RUNS,
    "concurrency": "runs serialised by a process-wide lock (single-server v1)",
}
_RUN_LOCK = threading.Lock()          # A3: snapshot -> run -> snapshot is never interleaved
PYTHON_PLACEHOLDER = "<python>"       # symbolic argv[0] until per-root resolution (c-240 R8)
PYTHON_PROBE_TIMEOUT_S = 8.0          # probe `-m pytest --version`; a hanging stub times out
PYTHON_VENV_DIRS = (".venv", "venv", "env", ".env")
PYTHON_PATH_NAMES = ("python3", "python", "py")     # via shutil.which; py exists on Windows
INTERPRETER_NOTE = ("python = per-root interpreter resolution: root venvs (.venv, venv, env, "
                    ".env) -> PATH python3/python/py -> server sys.executable; first candidate "
                    "whose `-m pytest --version` probe exits 0; none -> tool_missing")
TREE_SCOPE_NOTE = ("root subtree only: every entry under root except the exclude list, "
                   "hashed rel|kind|size|sha256 before/after; writes outside root "
                   "(npm cache, tmp, coverage) are not observed")


class VerifyError(Exception):
    def __init__(self, code, message):
        Exception.__init__(self, message)
        self.code = code
        self.message = message


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---- tree snapshot / hash (read-only proof) ------------------------------------------------

def tree_snapshot(root, exclude=TREE_EXCLUDE):
    """[(rel, kind, size, digest)] sorted. kind: d=dir, f=file, l=symlink (not followed)."""
    root = Path(root)
    out = []
    excl = {e.lower() for e in (exclude or ())}
    for dirpath, dirnames, filenames in os.walk(str(root), topdown=True, followlinks=False):
        rel_dir = os.path.relpath(dirpath, str(root))
        rel_dir = "" if rel_dir == "." else rel_dir.replace("\\", "/")
        keep = []
        for d in dirnames:
            rel = (rel_dir + "/" + d) if rel_dir else d
            if rel.split("/")[0].lower() in excl:
                continue
            p = os.path.join(dirpath, d)
            if os.path.islink(p):
                out.append((rel, "l", 0, os.readlink(p)))
            else:
                out.append((rel, "d", 0, ""))
                keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            rel = (rel_dir + "/" + fn) if rel_dir else fn
            if rel.split("/")[0].lower() in excl:
                continue
            p = os.path.join(dirpath, fn)
            try:
                if os.path.islink(p):
                    out.append((rel, "l", 0, os.readlink(p)))
                    continue
                st = os.stat(p)
                out.append((rel, "f", int(st.st_size), _sha256_file(p)))
            except OSError as e:
                out.append((rel, "f", -1, "unreadable:%s" % type(e).__name__))
    out.sort()
    return out


def tree_hash(entries):
    h = hashlib.sha256()
    for rel, kind, size, digest in entries:
        h.update(("%s|%s|%s|%s\n" % (rel, kind, size, digest)).encode("utf-8", "replace"))
    return h.hexdigest()


def _changed_paths(before, after):
    b = {e[0]: e for e in before}
    a = {e[0]: e for e in after}
    changed = []
    for rel in sorted(set(b) | set(a)):
        if b.get(rel) != a.get(rel):
            changed.append(rel)
    return changed


# ---- detection ladder (read-only, no shell) ------------------------------------------------

def _read_text(path, limit=2_000_000):
    try:
        with open(str(path), "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except OSError:
        return ""


def _python_recipe(root):
    root = Path(root)
    argv = [PYTHON_PLACEHOLDER, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    p = root / "pytest.ini"
    if p.is_file():
        return {"kind": "python", "argv": list(argv),
                "source_file": "pytest.ini", "why": "pytest.ini present"}
    p = root / "pyproject.toml"
    if p.is_file() and "[tool.pytest" in _read_text(p):
        return {"kind": "python", "argv": list(argv),
                "source_file": "pyproject.toml", "why": "pyproject.toml has [tool.pytest..."}
    p = root / "tox.ini"
    if p.is_file() and "[pytest]" in _read_text(p):
        return {"kind": "python", "argv": list(argv),
                "source_file": "tox.ini", "why": "tox.ini has [pytest]"}
    tdir = root / "tests"
    if tdir.is_dir():
        try:
            hits = sorted(f.name for f in tdir.iterdir()
                          if f.is_file() and f.name.startswith("test_") and f.name.endswith(".py"))
        except OSError:
            hits = []
        if hits:
            return {"kind": "python", "argv": list(argv),
                    "source_file": "tests/" + hits[0],
                    "why": "tests/ carries %d test_*.py file(s)" % len(hits)}
    return None


def _node_recipe(root):
    p = Path(root) / "package.json"
    if not p.is_file():
        return None
    try:
        pkg = json.loads(_read_text(p) or "{}")
    except ValueError:
        return None
    if not isinstance(pkg, dict):
        return None
    scripts = pkg.get("scripts")
    if not isinstance(scripts, dict):
        return None
    cmd = scripts.get("test")
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    if NPM_PLACEHOLDER_RX.search(cmd):
        return None      # npm's default "Error: no test specified" placeholder is NOT a recipe
    return {"kind": "node", "argv": ["npm", "test", "--silent"],
            "source_file": "package.json",
            "why": "scripts.test present and not the npm placeholder"}


def _make_targets(root):
    p = Path(root) / "Makefile"
    if not p.is_file():
        return None, []
    targets = []
    for line in _read_text(p).splitlines():
        m = re.match(r"^(test|check)\s*:(?!=)", line)
        if m:
            targets.append(m.group(1))
    ordered = [t for t in ("test", "check") if t in targets]
    return (ordered[0] if ordered else None), ordered


def _make_recipe(root):
    target, targets = _make_targets(root)
    if not target:
        return None
    return {"kind": "make", "argv": ["make", target],
            "source_file": "Makefile", "why": "Makefile target %s:" % target}


_DETECT = {"python": _python_recipe, "node": _node_recipe, "make": _make_recipe}


def detect_recipe(root, only=None):
    """Ladder: python -> node -> make -> typed no_recipe. `only` forces one branch (override)."""
    root = Path(root)
    if only:
        r = _DETECT[only](root)
        if r:
            r = dict(r)
            r["why"] = "override %s: %s" % (only, r["why"])
            return r
        return {"kind": "none", "argv": [], "source_file": None,
                "why": "override %s: %s recipe not detected" % (only, only)}
    notes = []
    for kind in RECIPE_KINDS:
        r = _DETECT[kind](root)
        if r:
            return r
        notes.append("no %s recipe" % kind)
    why = "no pytest config/tests, no non-placeholder package.json scripts.test, no Makefile test/check target"
    return {"kind": "none", "argv": [], "source_file": None, "why": why}


def candidate_key(path):
    """Dedupe key for an interpreter path: normcase(realpath(path)) (c-246 B4, pinned).

    A symlink/junction to the venv python realpaths to the same target and dedupes; the
    first occurrence in ladder order keeps its `source`.

    c-248 audit: ntpath.realpath preserves UNC and extended-length prefixes on this Python
    (3.12/3.14), so the same file reached as `\\\\?\\C:\\x\\py.exe` vs `C:\\x\\py.exe` (or
    `\\\\?\\UNC\\server\\share\\x` vs `\\\\server\\share\\x`) keyed differently. Strip the
    extended-length / device prefixes before realpath, most specific first (case-insensitive)
    so `\\\\?\\UNC\\` does not degrade to a relative `UNC\\...` path. UNC stays UNC (distinct
    from a local `C:\\server\\...`). Trailing-dot, non-existent 8.3 short forms and relative
    cwd-dependence remain documented boundaries (pinned in test_verifyrun.py).
    """
    s = str(path)
    low = s.lower()
    if low.startswith("\\\\?\\unc\\"):
        s = "\\\\" + s[8:]
    elif low.startswith("\\\\?\\") or low.startswith("\\\\.\\"):
        s = s[4:]
    try:
        return os.path.normcase(os.path.realpath(s))
    except OSError:
        return os.path.normcase(os.path.abspath(s))


def python_candidates(root, which=None):
    """Ordered interpreter candidates for a python recipe (c-240 R8; B4 key c-246).

    Ladder: root venvs (.venv, venv, env, .env -> Scripts/python.exe | bin/python), then PATH
    python3/python/py, then the server sys.executable. Dedupe keeps the FIRST occurrence, so
    ladder order determines `source`; order is deterministic (no set iteration in the path);
    `which` is injectable for tests.
    """
    which = which or shutil.which
    rel = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    cands = []
    if root is not None:
        root = Path(root)
        for dn in PYTHON_VENV_DIRS:
            p = root / dn / rel[0] / rel[1]
            if p.is_file():
                cands.append({"path": str(p), "source": "root_venv:" + dn})
    for name in PYTHON_PATH_NAMES:
        p = which(name)
        if p and os.path.isfile(p):
            cands.append({"path": p, "source": "PATH:" + name})
    if sys.executable and os.path.isfile(sys.executable):
        cands.append({"path": sys.executable, "source": "server"})
    out, seen = [], set()
    for c in cands:
        key = candidate_key(c["path"])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def probe_python_pytest(path, root=None, timeout_s=None):
    """Capability probe in the recipe's own invocation shape: `<cand> -m pytest --version`.

    stdin closed, PYTHONDONTWRITEBYTECODE=1, cwd=root (same shape as the real run, so a local
    pytest shadow is seen). Returns dict with has_pytest + outcome
    (pytest | no_pytest | timeout | error). A timeout is a candidate outcome, never an error.
    """
    timeout_s = PYTHON_PROBE_TIMEOUT_S if timeout_s is None else float(timeout_s)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    out = {"path": str(path), "has_pytest": False, "rc": None, "outcome": "error",
           "error": None, "version": None, "duration_s": 0.0,
           "probe_argv": [str(path), "-m", "pytest", "--version"]}
    try:
        r = subprocess.run([str(path), "-m", "pytest", "--version"], capture_output=True,
                           text=True, timeout=timeout_s, stdin=subprocess.DEVNULL, env=env,
                           cwd=str(root) if root is not None else None)
        out["rc"] = int(r.returncode)
        out["duration_s"] = round(time.time() - t0, 3)
        if r.returncode == 0:
            out["has_pytest"] = True
            out["outcome"] = "pytest"
            lines = (r.stdout or r.stderr or "").strip().splitlines()
            out["version"] = lines[0][:80] if lines else ""
        else:
            out["outcome"] = "no_pytest"
            lines = ((r.stderr or "") + "\n" + (r.stdout or "")).strip().splitlines()
            out["error"] = lines[-1][:160] if lines else ("rc=%d" % r.returncode)
    except subprocess.TimeoutExpired:
        out["outcome"] = "timeout"
        out["error"] = "probe exceeded %.1fs" % timeout_s
        out["duration_s"] = round(time.time() - t0, 3)
    except OSError as e:
        out["outcome"] = "error"
        out["error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
        out["duration_s"] = round(time.time() - t0, 3)
    return out


def resolve_python(root, candidates=None, probe=None, which=None):
    """Resolve the python interpreter for `root`: first candidate whose probe exits 0.

    Returns {executable, source, version, candidates (probed so far), probed, total_candidates,
    dedupe}. `candidates` and `probe` are injectable for tests; probing stops at the first pass.
    """
    if candidates is None:
        candidates = python_candidates(root, which=which)
    if probe is None:
        def probe(p):
            return probe_python_pytest(p, root=root)
    tried = []
    chosen = None
    for c in candidates:
        res = probe(c["path"]) or {}
        entry = {"path": c["path"], "source": c["source"],
                 "has_pytest": bool(res.get("has_pytest")),
                 "outcome": res.get("outcome"), "rc": res.get("rc"),
                 "duration_s": res.get("duration_s"), "error": res.get("error")}
        if res.get("version"):
            entry["version"] = res["version"]
        tried.append(entry)
        if entry["has_pytest"]:
            chosen = entry
            break
    return {"executable": chosen["path"] if chosen else None,
            "source": chosen["source"] if chosen else None,
            "version": chosen.get("version") if chosen else None,
            "candidates": tried, "probed": len(tried),
            "total_candidates": len(candidates),
            "dedupe": "first occurrence wins (ladder order determines source)"}


def probe_tool(recipe, which=None):
    which = which or shutil.which
    kind = recipe.get("kind")
    if kind == "python":
        return resolve_python(None, which=which)["executable"]
    if kind == "node":
        return which("npm")
    if kind == "make":
        return which("make")
    return None


def _tool_version(argv, timeout_s=5.0):
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s,
                           stdin=subprocess.DEVNULL)
        return (r.stdout or r.stderr or "").strip().splitlines()[0][:80]
    except Exception:
        return None


def build_env_manifest(root, recipe, resolved_argv0):
    env = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "os": platform.platform(),
        "root": str(root),
        "recipe": recipe,
        "resolved_argv0": resolved_argv0,
        "interpreter_note": INTERPRETER_NOTE,
        "deferrals": dict(DEFERRALS),
        "env_added": {"PYTHONDONTWRITEBYTECODE": "1"},
    }
    if recipe.get("kind") == "node" and resolved_argv0:
        env["node"] = _tool_version(["node", "--version"]) if shutil.which("node") else None
        env["npm"] = _tool_version([resolved_argv0, "--version"])
    return env


# ---- classification ------------------------------------------------------------------------

_PYTEST_TOKEN_RX = re.compile(
    r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected)\b")


def parse_pytest_counts(output):
    """Parsed pytest tail -> counts dict, or None when the output is not parsable."""
    text = output or ""
    toks = {}
    for m in _PYTEST_TOKEN_RX.finditer(text):
        key = m.group(2)
        if key == "error":
            key = "errors"
        toks[key] = int(m.group(1))
    no_tests = "no tests ran" in text
    if not toks and not no_tests:
        return None
    c = {"passed": toks.get("passed", 0), "failed": toks.get("failed", 0),
         "errors": toks.get("errors", 0), "skipped": toks.get("skipped", 0),
         "xfailed": toks.get("xfailed", 0), "xpassed": toks.get("xpassed", 0),
         "deselected": toks.get("deselected", 0), "no_tests_ran": bool(no_tests)}
    c["tests_run"] = (c["passed"] + c["failed"] + c["errors"] + c["skipped"]
                      + c["xfailed"] + c["xpassed"])
    c["source"] = "pytest-tail"
    return c


def classify(exit_code, output, timed_out=False, counts=None, spawn_error=None,
             tool_missing=False, no_recipe=False):
    """Single place that turns an outcome into status/code/flags.

    pass_empty ONLY when tests_run == 0 exactly; tests_unparsed when exit 0 with no counts
    (null != 0, R1). Non-zero unparsable -> error/nonzero_exit; pytest "no tests ran" with a
    non-zero exit -> error/no_tests_collected (R2).
    """
    out = {"status": None, "code": None, "flags": [], "pass_empty": False,
           "tests_unparsed": False}
    if no_recipe:
        out["status"] = "no_recipe"
        out["code"] = "no_recipe"
        return out
    if tool_missing:
        out["status"] = "tool_missing"
        out["code"] = "tool_missing"
        return out
    if spawn_error:
        out["status"] = "error"
        out["code"] = ("argv0_unresolved_at_run" if isinstance(spawn_error, FileNotFoundError)
                       else "spawn_failed")
        return out
    if timed_out:
        out["status"] = "timeout"
        out["code"] = "timeout"
        out["flags"] = ["timeout"]        # A1: never pass, never inherit the kill rc
        return out
    if exit_code == 0:
        out["status"] = "pass"
        if counts is not None and counts.get("tests_run") == 0:
            out["pass_empty"] = True
            out["flags"] = ["pass_empty"]
        elif counts is None:
            out["tests_unparsed"] = True
            out["flags"] = ["tests_unparsed"]
        return out
    if counts is not None and (counts.get("failed", 0) > 0 or counts.get("errors", 0) > 0):
        out["status"] = "fail"
        out["code"] = "tests_failed"
        return out
    if counts is not None and counts.get("no_tests_ran") and counts.get("tests_run") == 0:
        out["status"] = "error"
        out["code"] = "no_tests_collected"
        return out
    out["status"] = "error"
    out["code"] = "nonzero_exit"
    return out


# ---- process runner -------------------------------------------------------------------------

def _kill_tree(pid):
    """Kill the whole process tree. Returns dict {method, rc, note}."""
    if os.name == "nt":
        tk = shutil.which("taskkill") or "taskkill"
        try:
            r = subprocess.run([tk, "/F", "/T", "/PID", str(int(pid))],
                               capture_output=True, stdin=subprocess.DEVNULL, timeout=15)
            return {"method": "taskkill /F /T", "rc": int(r.returncode), "pid": int(pid),
                    "note": "npm.CMD runs via cmd.exe /c; /T covers grandchildren"}
        except Exception as e:
            return {"method": "taskkill /F /T", "rc": None, "pid": int(pid),
                    "note": "kill raised %s" % type(e).__name__}
    try:
        os.killpg(os.getpgid(int(pid)), 9)
        return {"method": "killpg", "rc": 0, "pid": int(pid), "note": "SIGKILL process group"}
    except Exception as e:
        return {"method": "killpg", "rc": None, "pid": int(pid),
                "note": "kill raised %s" % type(e).__name__}


def execute_recipe(root, recipe, resolved_argv0=None, timeout_s=None,
                   max_output_bytes=None):
    """Run one recipe. Returns the raw outcome dict (classification is separate)."""
    root = Path(root)
    timeout_s = VERIFY_TIMEOUT_S if timeout_s is None else float(timeout_s)
    cap = VERIFY_MAX_OUTPUT_BYTES if max_output_bytes is None else int(max_output_bytes)
    argv = list(recipe.get("argv") or [])
    if resolved_argv0:
        argv = [resolved_argv0] + argv[1:]
    argv_executed = argv
    before = tree_snapshot(root, TREE_EXCLUDE)
    t_before_hash = tree_hash(before)
    out = {"exit_code": None, "timed_out": False, "duration_s": 0.0,
           "truncated": False, "output_bytes": 0, "output": "",
           "argv_executed": argv_executed, "spawn_error": None, "kill": None,
           "pipe_closed": None, "reaped": None,
           "tree_before": t_before_hash, "tree_after": None, "read_only": None,
           "tree_changed": [], "tree_entries": len(before)}
    if not argv:
        out["spawn_error"] = None
        out["tree_after"] = t_before_hash
        out["read_only"] = True
        return out
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    buf = bytearray()
    state = {"total": 0, "truncated": False}
    lock = threading.Lock()
    t0 = time.time()
    try:
        proc = subprocess.Popen(argv_executed, cwd=str(root), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, shell=False, **kw)
    except OSError as e:
        out["spawn_error"] = e
        out["duration_s"] = round(time.time() - t0, 3)
        after = tree_snapshot(root, TREE_EXCLUDE)
        out["tree_after"] = tree_hash(after)
        out["tree_changed"] = _changed_paths(before, after)
        out["read_only"] = out["tree_after"] == t_before_hash
        return out

    def _reader():
        try:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                with lock:
                    state["total"] += len(chunk)
                    buf.extend(chunk)
                    if len(buf) > cap:
                        del buf[: len(buf) - cap]      # A2: keep the TAIL, summary survives
                    if state["total"] > cap:
                        state["truncated"] = True
        except (ValueError, OSError):
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    th = threading.Thread(target=_reader, name="verify-reader", daemon=True)
    th.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        out["kill"] = _kill_tree(proc.pid)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    out["duration_s"] = round(time.time() - t0, 3)
    th.join(timeout=5.0)
    pipe_closed = not th.is_alive()
    if timed_out:
        out["kill"]["pipe_closed"] = pipe_closed
        out["kill"]["reaped"] = bool(pipe_closed)
        out["pipe_closed"] = pipe_closed
        out["reaped"] = bool(pipe_closed)
    else:
        if not pipe_closed:
            out["kill"] = {"method": "none", "rc": None, "pid": int(proc.pid),
                           "note": "child exited but the output pipe stayed open",
                           "pipe_closed": False, "reaped": False}
            out["reaped"] = False
        out["pipe_closed"] = pipe_closed
    out["timed_out"] = timed_out
    out["exit_code"] = None if timed_out else proc.returncode
    with lock:
        raw = bytes(buf)
        total = state["total"]
        truncated = state["truncated"]
    out["truncated"] = bool(truncated)
    out["output_bytes"] = int(total)
    out["output"] = raw.decode("utf-8", "replace")
    after = tree_snapshot(root, TREE_EXCLUDE)
    out["tree_after"] = tree_hash(after)
    out["tree_changed"] = _changed_paths(before, after)
    out["read_only"] = (out["tree_after"] == t_before_hash)
    return out


# ---- persistence ----------------------------------------------------------------------------

def verify_dir(agent_state_dir) -> Path:
    return Path(agent_state_dir) / "verify" / "runs"


def _safe_run_id(run_id):
    s = str(run_id or "").strip()
    if not s or s in (".", "..") or any(ch in s for ch in "/\\:") or ".." in s:
        raise ValueError("bad run id")
    return s


def _atomic_write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(str(tmp), str(path))


def save_verify_run(agent_state_dir, record):
    """Persist the record, then prune to VERIFY_KEEP_RUNS newest. Returns the path."""
    d = verify_dir(agent_state_dir)
    d.mkdir(parents=True, exist_ok=True)
    rid = _safe_run_id(record["id"])
    p = d / (rid + ".json")
    _atomic_write_json(p, record)
    items = []
    try:
        for f in d.iterdir():
            if f.is_file() and f.suffix == ".json":
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                    items.append((float(rec.get("created_at") or 0), f.name))
                except (OSError, ValueError):
                    items.append((os.path.getmtime(str(f)), f.name))
    except OSError:
        items = []
    items.sort(reverse=True)
    for _ts, name in items[VERIFY_KEEP_RUNS:]:
        if name == p.name:
            continue
        try:
            os.remove(str(d / name))
        except OSError:
            pass
    return p


def _summarize(rec):
    return {"id": rec.get("id"), "created_at": rec.get("created_at"),
            "root": rec.get("root"), "status": rec.get("status"),
            "code": rec.get("code"), "flags": rec.get("flags") or [],
            "tests_run": rec.get("tests_run"), "exit_code": rec.get("exit_code"),
            "duration_s": rec.get("duration_s"), "truncated": rec.get("truncated"),
            "read_only": rec.get("read_only"), "recipe_kind": (rec.get("recipe") or {}).get("kind")}


def list_verify_runs(agent_state_dir, limit=20):
    d = verify_dir(agent_state_dir)
    recs = []
    if d.is_dir():
        for f in sorted(d.iterdir()):
            if not (f.is_file() and f.suffix == ".json"):
                continue
            try:
                recs.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    recs.sort(key=lambda r: (r.get("created_at") or 0, r.get("id") or ""), reverse=True)
    return {"runs": [_summarize(r) for r in recs[:int(limit)]],
            "latest": recs[0] if recs else None,
            "count": len(recs), "keep_runs": VERIFY_KEEP_RUNS,
            "retention": DEFERRALS["archival"],
            "store": str(d)}


def get_verify_run(agent_state_dir, run_id):
    try:
        rid = _safe_run_id(run_id)
    except ValueError:
        return None
    p = verify_dir(agent_state_dir) / (rid + ".json")
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ---- public entry ---------------------------------------------------------------------------

def run_verify(root, recipe_id=None, state_dir=None, timeout_s=None, max_output_bytes=None,
               run_id=None):
    """Detect (or use the owner-selected recipe), run, classify and persist one verify run.

    Raises VerifyError for bad input (bounded codes `bad_root` / `bad_recipe`). Every other
    outcome is a record with a status from STATUSES; exit_code is always a present key.
    """
    rid_in = (recipe_id or "").strip().lower()
    if rid_in in ("", "auto"):
        only = None
    elif rid_in in RECIPE_KINDS:
        only = rid_in
    else:
        raise VerifyError("bad_recipe", "recipe_id must be one of auto/python/node/make")
    try:
        rootp = Path(str(root)).resolve()
    except (OSError, ValueError):
        raise VerifyError("bad_root", "root is not a usable path")
    if not rootp.is_dir():
        raise VerifyError("bad_root", "root is not an existing directory")
    if state_dir is None:
        import agentstate
        state_dir = agentstate.default_state_dir()
    rid = _safe_run_id(run_id) if run_id else (
        "v-%s-%s" % (time.strftime("%Y%m%d-%H%M%S"), uuid.uuid4().hex[:6]))
    recipe = detect_recipe(rootp, only=only)
    interpreter = None
    if recipe.get("kind") == "python":
        interpreter = resolve_python(rootp)
        resolved = interpreter["executable"]
    elif recipe.get("kind") != "none":
        resolved = probe_tool(recipe)
    else:
        resolved = None
    if resolved and recipe.get("kind") == "python":
        recipe = dict(recipe)
        recipe["argv"] = [resolved] + list(recipe.get("argv") or [])[1:]
    rec = {
        "id": rid, "created_at": time.time(), "root": str(rootp),
        "recipe": recipe, "recipe_source": ("override" if only else "auto"),
        "timeout_s": VERIFY_TIMEOUT_S if timeout_s is None else float(timeout_s),
        "max_output_bytes": (VERIFY_MAX_OUTPUT_BYTES if max_output_bytes is None
                             else int(max_output_bytes)),
        "status": None, "code": None, "flags": [], "pass_empty": False,
        "tests_unparsed": False, "truncated": False, "exit_code": None,
        "duration_s": 0.0, "output_bytes": 0, "output_tail": "",
        "output_tail_chars": VERIFY_OUTPUT_TAIL_CHARS,
        "counts": None, "tests_run": None,
        "resolved_argv0": None, "argv_executed": None, "env": None,
        "interpreter": interpreter,
        "tree_scope": {"hashed": "all entries under root", "exclude": list(TREE_EXCLUDE),
                       "note": TREE_SCOPE_NOTE},
        "tree_before": None, "tree_after": None, "read_only": None, "tree_changed": [],
        "tree_entries": None,
        "kill": None, "pipe_closed": None,
        "interpreter_note": INTERPRETER_NOTE, "deferrals": dict(DEFERRALS),
        "retention": DEFERRALS["archival"],
    }
    rec["resolved_argv0"] = resolved
    rec["env"] = build_env_manifest(rootp, recipe, resolved)
    if interpreter:
        rec["env"]["interpreter"] = {"executable": resolved,
                                     "source": interpreter.get("source"),
                                     "version": interpreter.get("version")}
    if recipe.get("kind") == "none":
        cls = classify(None, "", no_recipe=True)
        rec.update(cls)
        rec["argv_executed"] = []
    elif resolved is None:
        cls = classify(None, "", tool_missing=True)
        rec.update(cls)
        rec["argv_executed"] = list(recipe.get("argv") or [])
        if recipe.get("kind") == "python":
            tried = (interpreter or {}).get("candidates") or []
            detail = ", ".join("%s[%s]" % (c.get("source"), c.get("outcome"))
                               for c in tried) or "-"
            timeout_n = sum(1 for c in tried if c.get("outcome") == "timeout")
            if tried and timeout_n == len(tried):
                # B2: an all-timeout ladder did NOT prove pytest absent — say so.
                why = ("no python interpreter answered the pytest probe within %.1fs "
                       "(tried %d: %s — timed out, not proven pytest-free)" % (
                           PYTHON_PROBE_TIMEOUT_S, len(tried), detail))
            elif timeout_n:
                why = ("no python interpreter with pytest found (tried %d: %s; %d timed out "
                       "after %.1fs — slow candidate, not proven pytest-free)" % (
                           len(tried), detail, timeout_n, PYTHON_PROBE_TIMEOUT_S))
            else:
                why = "no python interpreter with pytest found (tried %d: %s)" % (
                    len(tried), detail)
            rec["recipe"]["why"] = "%s; tool_missing: %s" % (recipe.get("why"), why)
        else:
            rec["recipe"]["why"] = "%s; tool_missing: %s not found on PATH" % (
                recipe.get("why"), recipe["argv"][0])
    else:
        rec["concurrency"] = DEFERRALS["concurrency"]
        with _RUN_LOCK:
            raw = execute_recipe(rootp, recipe, resolved_argv0=resolved,
                                 timeout_s=rec["timeout_s"],
                                 max_output_bytes=rec["max_output_bytes"])
        counts = parse_pytest_counts(raw["output"])
        cls = classify(raw["exit_code"], raw["output"], timed_out=raw["timed_out"],
                       counts=counts, spawn_error=raw["spawn_error"])
        rec.update(cls)
        rec["exit_code"] = raw["exit_code"]
        rec["duration_s"] = raw["duration_s"]
        rec["truncated"] = raw["truncated"]
        rec["output_bytes"] = raw["output_bytes"]
        rec["output_tail"] = raw["output"][-VERIFY_OUTPUT_TAIL_CHARS:]
        rec["counts"] = counts
        rec["tests_run"] = counts.get("tests_run") if counts is not None else None
        rec["argv_executed"] = raw["argv_executed"]
        rec["tree_before"] = raw["tree_before"]
        rec["tree_after"] = raw["tree_after"]
        rec["read_only"] = raw["read_only"]
        rec["tree_changed"] = raw["tree_changed"]
        rec["tree_entries"] = raw["tree_entries"]
        rec["kill"] = raw["kill"]
        rec["pipe_closed"] = raw["pipe_closed"]
        if counts is None:
            rec["tests_run"] = None
    rec["store"] = None
    try:
        p = save_verify_run(state_dir, rec)
        rec["store"] = str(p)
    except OSError as e:
        rec["persist_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
    return rec
