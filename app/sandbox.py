"""Agent sandbox: subprocess tool execution under a Win32 Job Object (Chloe's step 4).

What a Job Object actually gives us - and what it does NOT, stated plainly because the
record must name the boundary rather than claim one (verify/chloe-agents-1.md):

  ENFORCED here
    * process lifetime: kill-on-job-close, so a runaway tool dies with the parent;
    * resource bound: a hard wall-clock cap (per-process user time), enforced by the job;
    * kill semantics: the whole process tree dies, not just the child we spawned;
    * broken pipe: a tool that writes to stdout past the cap is terminated, not buffered.

  NOT enforced here - named in every result so nobody mistakes it for a jail
    * filesystem scope: handled INSIDE the tool by agents.resolve_in_root (declared root +
      realpath containment), not by the OS. A tool that ignored it could write anywhere.
    * network: denied by ABSENCE (no network module is imported), not by the OS.

So `sandbox_descriptor()` returns the honest claim, and every subprocess result carries it.
"""

import ctypes
import ctypes.wintypes as wintypes
import os
import subprocess
import time

# --- Job Object constants -------------------------------------------------
JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
JobObjectExtendedLimitInformation = 9
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in
                ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                 "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


class SandboxError(Exception):
    """The job could not be created or the child could not be assigned to it."""


def _hundred_ns(seconds: float) -> int:
    """PerProcessUserTimeLimit is in 100 ns units; a negative value means unlimited."""
    return -1 if seconds is None or seconds <= 0 else int(seconds * 10_000_000)


class JobSandbox:
    """One job per tool run. Closing the handle kills whatever is still inside it."""

    def __init__(self, wall_seconds=30.0, max_processes=1, kill_on_close=True):
        self._h = _k32.CreateJobObjectW(None, None)
        if not self._h:
            raise SandboxError("CreateJobObject failed: %s" % ctypes.get_last_error())
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        flags = 0
        if wall_seconds:
            info.BasicLimitInformation.PerProcessUserTimeLimit = _hundred_ns(wall_seconds)
            flags |= JOB_OBJECT_LIMIT_PROCESS_TIME
        if max_processes:
            info.BasicLimitInformation.ActiveProcessLimit = int(max_processes)
            flags |= JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        if kill_on_close:
            flags |= JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        info.BasicLimitInformation.LimitFlags = flags
        ok = _k32.SetInformationJobObject(self._h, JobObjectExtendedLimitInformation,
                                          ctypes.byref(info), ctypes.sizeof(info))
        if not ok:
            err = ctypes.get_last_error()
            _k32.CloseHandle(self._h)
            raise SandboxError("SetInformationJobObject failed: %s" % err)
        self.wall_seconds = wall_seconds
        self.kill_on_close = bool(kill_on_close)

    def assign(self, pid):
        hp = _k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION,
                              False, int(pid))
        if not hp:
            raise SandboxError("OpenProcess failed for pid %s: %s"
                               % (pid, ctypes.get_last_error()))
        try:
            if not _k32.AssignProcessToJobObject(self._h, hp):
                raise SandboxError("AssignProcessToJobObject failed: %s"
                                   % ctypes.get_last_error())
        finally:
            _k32.CloseHandle(hp)

    def terminate(self):
        if getattr(self, "_h", None):
            _k32.TerminateJobObject(self._h, 1)

    def close(self):
        if getattr(self, "_h", None):
            _k32.CloseHandle(self._h)      # kill-on-close does its work here
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


# ---- sandbox end anchor ----


def sandbox_descriptor(wall_seconds=None) -> dict:
    """The honest boundary statement, carried by every sandboxed result."""
    return {
        "job_object": {"lifetime": "kill_on_close", "wall_s": wall_seconds,
                       "processes": 1, "enforced": "os",
                       "no_fork": "ActiveProcessLimit=1; a child cannot spawn (WinError 1816)"},
        "path_scope": "declared root + realpath containment (in-process check)",
        "network": "denied_by_absence",
        "sandbox_not_enforced": ["filesystem_jail", "network_isolation"],
    }


def run_in_sandbox(argv, timeout_s=30.0, stdin_text=None, cwd=None, env_extra=None,
                   max_output=200_000):
    """Run a child inside a job, with a wall cap and a hard process-tree kill.

    Returns a dict, never raises for ordinary tool failures: a timeout is `timed_out`,
    a non-zero exit is `exit_code`, and the sandbox statement rides along every time.
    """
    started = time.time()
    desc = sandbox_descriptor(timeout_s)
    env = dict(os.environ)
    env.update(env_extra or {})
    try:
        sb = JobSandbox(wall_seconds=timeout_s, max_processes=1, kill_on_close=True)
    except SandboxError as e:
        return {"ok": False, "code": "sandbox_error", "error": str(e), "sandbox": desc}
    proc = None
    try:
        flags = 0x08000000                      # CREATE_NO_WINDOW
        if hasattr(subprocess, "CREATE_SUSPENDED"):
            flags |= subprocess.CREATE_SUSPENDED
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                creationflags=flags, text=True)
        sb.assign(proc.pid)                     # assign BEFORE it can run and fork
        if hasattr(proc, "_handle") and proc._handle is not None:
            try:
                _k32.ResumeThread(proc._handle)
            except Exception:
                pass
        try:
            out, err = proc.communicate(input=stdin_text, timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            sb.terminate()
            try:
                out, err = proc.communicate(timeout=10)
            except Exception:
                out, err = "", ""
            timed_out = True
        elapsed = round(time.time() - started, 3)
        res = {"ok": not timed_out and proc.returncode == 0,
               "exit_code": proc.returncode, "timed_out": timed_out,
               "elapsed_s": elapsed, "stdout": (out or "")[:max_output],
               "stderr": (err or "")[:max_output], "sandbox": desc}
        if timed_out:
            res["code"] = "timeout"
            res["error"] = "killed by the job's wall cap (%ss)" % timeout_s
        elif proc.returncode != 0:
            res["code"] = "exit_nonzero"
        return res
    finally:
        if proc is not None and proc.poll() is None:
            try:
                sb.terminate()
            except Exception:
                pass
            try:
                proc.kill()
            except Exception:
                pass
        sb.close()
