"""engine.py — the Engine class (strata.exe child), Stage 8 cut 5b-i (verbatim from chloe.py)."""
import ctypes
import itertools
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
import queue

from settings import PUT_BLOCK, _NO_WINDOW
from watchers import HUNG_AFTER_S
# c-289 dedupe: the Win32 job-object structs live once, in sandbox.py (a leaf module: it imports
# only ctypes/os/subprocess/time). Direction accepted as debt: engine.py imports sandbox.py;
# sandbox.py does not import engine.py, so there is no cycle. Only _Ext is named in engine.py;
# _Ext embeds the other two structs from sandbox.
from sandbox import _JOBOBJECT_EXTENDED_LIMIT_INFORMATION as _Ext

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE / "chloe_engine.log"
READY_TIMEOUT_S = 15 * 60          # degraded-RAM loads have taken ~6 min here

# c-208 amendment A2 (Chloe): an engine's identity is a monotonic epoch, never id(eng) - CPython
# recycles ids after GC, so a restarted engine could collide with its freed predecessor's id().
_EPOCH_SEQ = itertools.count(1)

# c-391: the legacy Strata engine switch. strata-dsv41 (the DeepSeek shape engine, 0.1.94) is retired from
# Strata 0.2.14+ (strata_control/retired.py: "Strata ran DeepSeek-V4.1-Flash up to 0.2.13 on an engine of its
# own (strata-dsv41). This version does not") but the engine binary still ships in the install tree. A model
# spec whose "engine" is that legacy engine starts ONLY when CHLOE_LEGACY_STRATA=1 is set; without it
# start() refuses before any process is spawned.
LEGACY_STRATA_SWITCH = "CHLOE_LEGACY_STRATA"
_LEGACY_ENGINE_MARKS = ("strata-dsv41", "shapes/dsv41")


def legacy_strata_on() -> bool:
    return os.environ.get(LEGACY_STRATA_SWITCH, "").strip().lower() in ("1", "true", "yes", "on")


def is_legacy_engine(spec: dict) -> bool:
    e = str(spec.get("engine") or "").replace("\\", "/").lower()
    return any(m in e for m in _LEGACY_ENGINE_MARKS)



def _bind_child_to_parent(proc):
    """Windows: make the engine die when this process dies, however it dies.

    main() stops the engine in a finally block, but that only runs on a graceful
    exit -- a TerminateProcess or a hard console close skips it.

    THIS FUNCTION USED TO FAIL SILENTLY, and that is why the engine survived for hours holding 20.9 GiB of
    VRAM while its parent was gone. Two defects, both from GitHub-confirmed traps:

    1. No ctypes prototypes. Without argtypes a HANDLE parameter is declared C int (32-bit signed), so a handle
       above 2^31 is truncated and AssignProcessToJobObject fails. It passed in a test only because the handle
       values happened to be small.
    2. The job handle was inheritable. KILL_ON_JOB_CLOSE fires when the LAST handle to the job closes; if the
       child inherits it, the refcount never reaches zero and the job silently never closes. Microsoft's own
       docs name this trap. We clear HANDLE_FLAG_INHERIT before the child is assigned.

    Chloe's verification rule, which is the reason this is not trusted to luck: "Verify by enumerating
    strata.exe's handle table and confirming no job handle present -- not by observing a successful kill."
    A successful kill proves nothing if the leak is intermittent; the handle table is the actual invariant.
    """
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # DEFECT 1 FIX: declare the prototypes. Handles are pointers on x64; without this they are truncated
        # to 32 bits and the call fails on any handle above 2^31.
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = ctypes.c_void_p
        k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                                ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.SetHandleInformation.argtypes = [ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD]
        k32.SetHandleInformation.restype = wintypes.BOOL

        job = k32.CreateJobObjectW(None, None)
        if not job:
            raise OSError("CreateJobObjectW failed, err %d" % ctypes.get_last_error())
        info = _Ext()
        info.BasicLimitInformation.LimitFlags = 0x2000   # KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            raise OSError("SetInformationJobObject failed, err %d" % ctypes.get_last_error())
        # DEFECT 2 FIX: the job handle must NOT be inheritable, or the child holds a reference and the job
        # never closes, so KILL_ON_JOB_CLOSE silently does nothing.
        HANDLE_FLAG_INHERIT = 0x1
        if not k32.SetHandleInformation(job, HANDLE_FLAG_INHERIT, 0):
            raise OSError("SetHandleInformation failed, err %d" % ctypes.get_last_error())
        handle = getattr(proc, "_handle", None)
        handle = int(handle) if handle is not None else int(proc.pid)
        if not k32.AssignProcessToJobObject(job, handle):
            raise OSError("AssignProcessToJobObject failed, err %d" % ctypes.get_last_error())
        return job
    except Exception as e:
        # NO MORE SILENCE. A job object that fails to bind is indistinguishable from one that works, which is
        # exactly how this survived: the engine leaked for hours and nothing said so.
        try:
            sys.stderr.write("!!! engine lifetime binding FAILED: %s -- the engine will not be killed when "
                             "this process dies. Expect a stray strata.exe holding VRAM on abnormal exit.\n" % e)
            sys.stderr.flush()
        except Exception:
            pass
        return None


def note_decode_peak(prev, stats) -> float | None:
    """c-278: running max of decode tok/s from one request's stats (None until a positive sample).

    Only positive decode_tok_s counts (0 / negative / absent are not a peak). `prev` is the
    Engine's carried max; a fresh Engine (every model load/reload) starts at None.
    """
    try:
        v = (stats or {}).get("decode_tok_s")
        v = float(v) if v is not None else None
    except (TypeError, ValueError):
        v = None
    if v is None or v <= 0:
        return prev
    if prev is None or v > float(prev):
        return v
    return float(prev)


class Engine:
    """One strata.exe --serve process, spoken to over its stdio line protocol."""

    def __init__(self, spec: dict, on_log=None):
        self.spec = spec
        self.model_id = spec["id"]
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue = queue.Queue()
        self.logf = None
        self.status = "stopped"          # stopped | starting | ready | error
        self.max_context = 0
        self.error = ""
        self.last_info = ""
        self.gen_lock = threading.Lock()
        # Only a turn that failed to consume the engine's DONE can leave a stale one
        # behind. Sanitising unconditionally cost 0.3 s of quiet-wait on EVERY request
        # (and another 0.3 s after a clean turn), all of it inside the reported TTFT.
        self._dirty = False
        self.busy = False
        # c-208: True while this engine is running a next-prompt prediction (single-flight, the web
        # UI's POST /api/suggest).  A real /api/generate that arrives sees it and STOPs the prediction
        # instead of queueing behind it; epoch is the engine's monotonic identity (amendment A2).
        self.suggesting = False
        self.epoch = next(_EPOCH_SEQ)
        self._reader: threading.Thread | None = None
        self.on_load_progress = None      # callable(elapsed_s) while waiting for READY
        self.on_log = on_log
        self.started_at = 0.0
        # live state for the Monitor view. The engine's own per-request numbers
        # (reused tokens, prefill/decode speed, expert-cache hits) are not on
        # stdout — the engine reports them on stderr, so they are parsed back
        # out of the log after each request's DONE (see _read_stats).
        self.live = {"state": "stopped", "prompt_done": 0, "prompt_total": 0,
                     "generated": 0, "tok_s": None, "phase": None}
        self.tok_s_peak = None            # c-278: running max decode tok/s since load (reset = new Engine on model reload)
        self.STATS_RE = re.compile(
            r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms "
            r"\(([\d.]+) tok/s\), (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")
        self.HIT_RE = re.compile(r"decode expert cache hit rate: ([\d.]+)%")
        # The engine already logs the paging path; it was simply never parsed.
        self.LOOK_RE = re.compile(
            r"decode expert cache hit rate: [\d.]+% \((\d+) hits / (\d+) lookups\)")
        self.TIER_RE = re.compile(
            r"expert tiers: GPU (\d+) hits this request; since the start RAM (\d+) blobs, "
            r"files (\d+) blobs ([\d.]+) MB read")
        # c-224: the engine's own conversation-cache line, per request. Three mechanisms,
        # one verb each — collapse them and the panel is lying again:
        #   restored N tokens (checkpoint)  /  borrowed N tokens from a parked conversation
        #   read N tokens back from the SSD tier
        # (parked N tokens is the reply being parked for a LATER turn, not a restore for this one.)
        # c-289: `took` = pre-flush reclaim from the SSD writer's RAM buffer (still in RAM,
        # source generate.cpp "took N tokens back from the SSD writer"); distinct from `read`
        # (post-flush SSD tier read), both observed in the same 0.1.89 session. Kind = mechanism.
        self.CONV_RE = re.compile(r"conversation cache: (restored|borrowed|read|took) (\d+) tokens")
        self.CONV_KIND = {"restored": "checkpoint", "borrowed": "parked", "read": "ssd",
                          "took": "writer-buffer"}

    # -- lifecycle ---------------------------------------------------------
    def start(self):
        self._reap()
        if self.status in ("starting", "ready"):
            return
        self.status = "starting"
        self.live["state"] = "starting"
        self.error = ""
        if is_legacy_engine(self.spec) and not legacy_strata_on():
            self._fail("legacy strata engine (strata-dsv41) is switched off: set CHLOE_LEGACY_STRATA=1 to allow it")
            return
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        try:
            if LOG_PATH.is_file() and LOG_PATH.stat().st_size > 20 * 1024 * 1024:
                os.replace(LOG_PATH, LOG_PATH.with_suffix(".log.1"))
        except OSError:
            pass
        self.logf = open(LOG_PATH, "a", encoding="utf-8", errors="replace")
        self.logf.write(f"\n=== chloe start {self.model_id} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        self.logf.flush()
        args = [self.spec["engine"], "--serve", *self.spec["args"]]
        # Extra engine arguments for an A/B arm, supplied in the SPAWN environment. This exists so a
        # diagnostic arm can add an engine flag (e.g. --no-capture) WITHOUT editing models.json, which is
        # the shipped configuration. It is deliberately env-only: the shipped config never changes, and a
        # run that wants a different engine argv says so in its own environment.
        #   CHLOE_ENGINE_ARGS="--no-capture"
        _extra = os.environ.get("CHLOE_ENGINE_ARGS", "").strip()
        if _extra:
            _added = _extra.split()
            args = args + _added
            try:
                self.logf.write("=== extra engine args from CHLOE_ENGINE_ARGS: %s ===\n"
                                % " ".join(_added))
                self.logf.flush()
            except Exception:
                pass
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.logf, text=True, encoding="utf-8", errors="replace",
            bufsize=1, cwd=str(HERE), creationflags=_NO_WINDOW)
        self.gens = 0                          # tokens/s in turn 1 is a cold-expert-cache number
        self.samples = []                      # Monitor ring: one entry per committed request
        self.tok_s_peak = None                 # c-278: running max decode tok/s since model load (None = none yet)
        self._job = _bind_child_to_parent(self.proc)
        self.started_at = time.time()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()
        self._await_ready()

    def _pump(self):
        proc = self.proc
        try:
            for line in proc.stdout:
                self.lines.put(line)
        except (OSError, ValueError):
            pass
        self.lines.put(None)

    def _fail(self, msg: str):
        """Mark the load failed and take the child down with it.

        Without this the engine kept running (and holding VRAM) after an ERR
        line or a READY timeout, and the next start() overwrote self.proc.
        """
        self.status = "error"
        self.live["state"] = "error"
        self.error = msg
        proc, self.proc = self.proc, None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.logf:
            try:
                self.logf.close()
            except OSError:
                pass
            self.logf = None

    def _reap(self):
        """Notice a dead child before anyone asks it to generate.

        Without this a crashed/killed engine kept reporting "ready", which made
        /api/start a silent no-op: the only way back was Stop then Load, and
        nothing told the user that.
        """
        proc = self.proc
        if proc is None:
            return
        if self.status not in ("starting", "ready"):
            return
        code = proc.poll()
        if code is None:
            return
        if code > 0x7FFFFFFF:                 # Windows reports -1 as 4294967295
            code -= 0x100000000
        self._fail(f"engine process exited unexpectedly (exit code {code})")

    def _await_ready(self):
        t0 = time.monotonic()
        deadline = t0 + READY_TIMEOUT_S
        last_progress = 0.0
        while time.monotonic() < deadline:
            try:
                line = self.lines.get(timeout=1.0)
            except queue.Empty:
                if self.on_load_progress and time.monotonic() - last_progress >= 2.0:
                    last_progress = time.monotonic()
                    try:
                        self.on_load_progress(int(last_progress - t0))
                    except Exception:
                        pass
                if self.proc and self.proc.poll() is not None:
                    self._fail(f"engine exited early (code {self.proc.returncode}); see chloe_engine.log")
                    return
                continue
            if line is None:
                self._fail("engine output closed before READY")
                return
            if line.startswith("READY"):
                f = line.split()
                try:
                    self.max_context = int(f[1])
                except (IndexError, ValueError):
                    self.max_context = 0
                self.status = "ready"
                self.live["state"] = "ready"
                return
            if line.startswith("ERR"):
                self._fail(line[4:].strip()[:300])
                return
            if line.startswith("INFO "):
                self.last_info = line.strip()[:200]
        spent = "%.0f s" % READY_TIMEOUT_S if READY_TIMEOUT_S < 120 else "%.0f min" % (READY_TIMEOUT_S / 60)
        self._fail(f"engine did not say READY within {spent} - see {LOG_PATH.name}")

    def stop(self):
        """Quit the engine (graceful, then kill)."""
        proc = self.proc
        self.status = "stopped"
        self.live["state"] = "stopped"
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
        finally:
            self.proc = None
            if self.logf:
                try:
                    self.logf.close()
                except OSError:
                    pass
                self.logf = None
            # drain whatever the dying engine still queued
            try:
                while True:
                    self.lines.get_nowait()
            except queue.Empty:
                pass

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    # -- generation ----------------------------------------------------------
    def send_line(self, text: str):
        proc = self.proc
        if proc is None or proc.stdin is None or proc.stdin.closed:
            raise RuntimeError("engine is not running")
        proc.stdin.write(text + "\n")
        proc.stdin.flush()

    def generate(self, prompt_ids: list[int], max_new: int, keys: str,
                 on_token, on_status=None) -> dict:
        """Send one GEN request; call on_token(text_so_far) per token; return DONE info."""
        if not self.alive():
            raise RuntimeError("engine is not running")
        with self.gen_lock:
            self.busy = True
            if self._dirty:
                self._sanitize()
                self._dirty = False
            self.live.update(state="reading", prompt_done=0, prompt_total=0,
                             generated=0, tok_s=None, phase=None)
            offset = self._log_offset()
            try:
                self.send_line(f"GEN {int(max_new)}{keys} {','.join(str(int(t)) for t in prompt_ids)}")
            except RuntimeError:
                self.busy = False
                raise
            ids: list[int] = []
            finish = "unknown"
            end_ids = self._end_ids_for_spec()   # was rebuilt per token
            t0 = time.monotonic()
            first_tok_s = None
            first_abs = 0.0
            stop_sent = 0.0
            # The reader thread must keep draining the engine's stdout. Writing SSE from
            # it means a slow client back-pressures the pipe and stalls the engine, so
            # tokens are handed to a bounded queue and written by their own thread.
            # Bounded (1024) on purpose: a dead-slow client still back-pressures eventually,
            # but memory cannot grow without limit and bursts are absorbed.
            wq = None
            wthread = None
            werr: list = []
            if on_token:
                wq = queue.Queue(maxsize=1024)
                wids: list[int] = []

                def _writer():
                    while True:
                        item = wq.get()
                        if item is None:
                            return
                        wids.append(item)
                        try:
                            on_token(wids)
                        except BaseException as e:      # client gone: tell the reader
                            werr.append(e)
                            return

                wthread = threading.Thread(target=_writer, name="sse-writer", daemon=True)
                wthread.start()
            try:
                _last_out = time.monotonic()
                while True:
                    try:
                        line = self.lines.get(timeout=1.0)
                        _last_out = time.monotonic()
                    except queue.Empty:
                        if not self.alive():
                            raise RuntimeError("engine died mid-request; see chloe_engine.log")
                        if stop_sent and time.monotonic() - stop_sent > 30:
                            raise RuntimeError("engine did not answer STOP within 30 s")
                        if time.monotonic() - _last_out > HUNG_AFTER_S:
                            # Watchdog: an alive process that says nothing for HUNG_AFTER_S is
                            # a hung engine, not a slow one (measured worst prefill 33 s at
                            # 124k tokens; 180 s default gives >5x headroom). Stop it so the
                            # next request starts a fresh one instead of hanging forever.
                            self.stop()
                            raise RuntimeError(
                                "engine hung: no output for %d s; stopped it. The next "
                                "request will start a fresh engine." % int(HUNG_AFTER_S))
                        continue
                    if line is None:
                        raise RuntimeError("engine closed its output mid-request")
                    if line.startswith("T "):
                        try:
                            tid = int(line[2:].strip())
                        except ValueError:
                            continue
                        ids.append(tid)
                        if first_tok_s is None:
                            first_tok_s = time.monotonic() - t0
                            first_abs = time.monotonic()
                            self.live["phase"] = "decode"
                        self.live["generated"] = len(ids)
                        self.live["tok_s"] = round(len(ids) / max(time.monotonic() - first_abs, 0.001), 1)
                        if wq is not None:
                            _tq = time.perf_counter()
                            wq.put(tid)          # O(1); the writer keeps its own id list
                            _dtq = (time.perf_counter() - _tq) * 1000.0
                            PUT_BLOCK["calls"] += 1
                            if _dtq > 1.0:
                                PUT_BLOCK["blocked"] += 1
                            PUT_BLOCK["block_ms"] += _dtq
                            if _dtq > PUT_BLOCK["max_ms"]:
                                PUT_BLOCK["max_ms"] = _dtq
                            if werr:
                                raise werr[0]
                        if tid in end_ids:
                            # The engine answers STOP with its own DONE — stay in the
                            # loop and consume it, or it poisons the next request.
                            self.send_line("STOP")
                            stop_sent = time.monotonic()
                    elif line.startswith("PP "):
                        f = line.split()
                        if len(f) >= 3:
                            try:
                                self.live["prompt_done"] = int(f[1])
                                self.live["prompt_total"] = int(f[2])
                            except ValueError:
                                pass
                        if on_status:
                            on_status(line.strip()[:120])
                    elif line.startswith("DONE"):
                        f = line.split()
                        finish = f[5] if len(f) > 5 else "stop"
                        break
                    elif line.startswith("ERR"):
                        raise RuntimeError("engine: " + line[4:].strip()[:300])
                    # INFO/BSTAT/PSTAT/BT/BDONE etc: control chatter, ignored
            except BaseException:
                try:
                    self.send_line("STOP")
                except (OSError, RuntimeError, ValueError):
                    pass
                if not self._drain_until_done():
                    self._dirty = True      # a DONE may still be queued for the next turn
                self._sanitize()
                self._dirty = False
                self.live["state"] = "error" if self.status == "error" else "idle"
                raise
            finally:
                if wq is not None:
                    # None goes on AFTER every queued token, so the writer flushes the
                    # whole answer before generate() returns and the caller reads it.
                    try:
                        wq.put(None, timeout=5)
                    except Exception:
                        pass
                    if wthread is not None:
                        wthread.join(timeout=10)
                self.busy = False
            # No sanitize here: this path consumed DONE, so nothing dangerous is
            # queued. Trailing INFO/BSTAT chatter is ignored by the reader anyway.
            self.live["state"] = "idle" if self.status == "ready" else self.live["state"]
            stats = self._read_stats(offset)
            # c-278: server-side running max decode tok/s in the record (chloe-c-278 Q2: wire
            # path stats.decode_tok_s_peak). None until the first positive decode sample; reset
            # when a fresh Engine is created for a model load/reload (and by a server restart).
            if stats:
                self.tok_s_peak = note_decode_peak(self.tok_s_peak, stats)
                if self.tok_s_peak is not None:
                    stats["decode_tok_s_peak"] = round(float(self.tok_s_peak), 1)
        span = max(time.monotonic() - t0, 0.001)
        decode_span = max(time.monotonic() - first_abs, 0.001) if first_abs else span
        return {"finish": finish, "tokens": len(ids),
                "seconds": round(span, 2),
                "first_token_s": round(first_tok_s, 2) if first_tok_s is not None else None,
                # TTFT PROVENANCE (Chloe, 2026-12-18). This figure is measured by the ENGINE's own reader against
                # the moment GEN was written -- it EXCLUDES model page-in, which the server's wall clock includes.
                # The two regimes differ, so a row must record which timer produced the number or the pooled
                # figure is the median_reuse_pct fault again: one name, two populations.
                "_ttft_source": "engine_gen_to_first_token",
                # two spans, named: tok_s includes TTFT, tok_s_decode does not (the
                # live pill uses the decode span, so the two used to disagree silently)
                "tok_s": round(len(ids) / span, 2),
                "tok_s_decode": round(len(ids) / decode_span, 2),
                "stats": stats}

    def _log_offset(self):
        try:
            if self.logf:
                self.logf.flush()
                return self.logf.tell()
        except (OSError, ValueError):
            pass
        return None

    def _read_stats(self, offset):
        """The engine's own per-request numbers from its stderr log: tokens,
        reused (conversation-cache hits), prefill/decode ms and tok/s, expert
        cache hit rate. None when the log has not caught up yet."""
        if offset is None:
            return None
        try:
            with open(LOG_PATH, "rb") as f:
                f.seek(max(0, offset - 64))
                text = f.read(1 << 20).decode("utf-8", "replace")
            out = {}
            m = self.STATS_RE.search(text)
            if m:
                out = {"prompt_tokens": int(m.group(1)), "reused": int(m.group(2)),
                       "read": int(m.group(3)), "prefill_ms": int(m.group(4)),
                       "prefill_tok_s": float(m.group(5)),
                       "output_tokens": int(m.group(6)), "decode_ms": int(m.group(7)),
                       "decode_tok_s": float(m.group(8))}
                # Free invariant on data already parsed: reused + read must equal the
                # prompt total. If it ever fails, the regex is over-fitting a different
                # log format and `reused` means nothing - which would make every
                # prompt_reused figure a second mislabelled field.
                out["reuse_consistent"] = (out["reused"] + out["read"] == out["prompt_tokens"])
            m = self.CONV_RE.search(text)
            if m:
                # c-224: two fields, never one int alone — the panel renders the kind.
                out["conv_restored"] = int(m.group(2))
                out["conv_restore_kind"] = self.CONV_KIND.get(m.group(1), m.group(1))
            m = self.HIT_RE.search(text)
            if m:
                out["cache_hit_pct"] = float(m.group(1))
            m = self.LOOK_RE.search(text)
            if m:
                out["expert_hits"] = int(m.group(1))
                out["expert_lookups"] = int(m.group(2))
            m = self.TIER_RE.search(text)
            if m:
                total_mb = float(m.group(4))
                prev = getattr(self, "_disk_mb_prev", None)
                out["expert_gpu_hits"] = int(m.group(1))
                out["expert_ram_blobs"] = int(m.group(2))
                out["expert_file_blobs"] = int(m.group(3))
                # the log counter is cumulative since load; the turn cost is the delta
                out["expert_disk_mb"] = round(total_mb - prev, 1) if prev is not None else None
                out["expert_disk_mb_total"] = total_mb
                self._disk_mb_prev = total_mb
            return out or None
        except OSError:
            return None

    def _end_ids_for_spec(self) -> set[int]:
        # the language object owns the end ids; the app passes them in via closure
        return getattr(self, "_end_ids", set())

    def request_stop(self):
        try:
            if self.busy:
                self.send_line("STOP")
        except (OSError, RuntimeError, ValueError):
            pass

    def _sanitize(self, quiet_s: float = 0.3, max_s: float = 5.0) -> int:
        """Drop leftover protocol lines so every GEN consumes exactly one DONE.

        Stale lines appear when a request ends on a path that doesn't consume the
        engine's DONE (early STOP on an end token, or a client disconnect whose
        drain timed out). Left in the queue, the next request would instantly
        'finish' on the previous request's DONE — zero tokens, wrong answer.
        """
        dropped = 0
        end = time.monotonic() + max_s
        while time.monotonic() < end:
            try:
                line = self.lines.get(timeout=quiet_s)
            except queue.Empty:
                break
            if line is None:
                self.lines.put(None)      # keep the death marker visible
                break
            dropped += 1
        if dropped:
            self.last_info = f"dropped {dropped} stale protocol line(s) before this request"
        return dropped

    def _drain_until_done(self) -> bool:
        """True when the engine's DONE/ERR was consumed; False if it was left behind."""
        end = time.monotonic() + 10          # was 60 s; held gen_lock that whole time
        while time.monotonic() < end:
            try:
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if not self.alive():
                    return False
                continue
            if line is None or line.startswith(("DONE", "ERR")):
                return True
        return False

    def tail_log(self, n: int = 60) -> list[str]:
        try:
            with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().splitlines()
            return lines[-n:]
        except OSError:
            return []
