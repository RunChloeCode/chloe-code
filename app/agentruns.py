"""Run persistence and resume — Chloe's last ruling, and the one that makes a timeout a PARK.

Her conditions, each enforced here rather than described:
  * resume FROM THE PENDING CALL with prior tool results intact — never replay, because replay
    re-executes side effects (a write written twice, a command run twice) and conflates run
    state with the conversation cache;
  * a PREFIX HASH on the record; a resume whose current prefix no longer matches parks again
    as `stale_resume` instead of silently resuming on a diverged prefix;
  * the resumed transcript must append the prior content BYTE-IDENTICALLY, or every resume
    pays the cold path instead of reusing the prefix.

Records live in the agent state store (%PROGRAMDATA%\\chloe\\state\\runs), outside every
declarable root.
"""
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

AGENT_RUN_KEEP = 50          # c-242: persisted panel run records kept on disk (API shows 20)
SUMMARY_MAX = 2000
PANEL_TODO_ITEM_MAX = 20
PANEL_TODO_TEXT_MAX = 200
# c-242: the declared persisted subset. Must cover every field runsView reads (unit-pinned):
# run_id (or id), state, phase, stop_reason, todos, todo_state, elapsed_s, persisted.
# calls/results are NOT persisted (unbounded tool args/outputs stay memory-only).
PANEL_FIELDS = ("run_id", "state", "phase", "reason", "stop_reason", "summary",
                "started", "updated", "elapsed_s", "turns", "todos", "todo_state",
                "checkpoint", "usage", "grant", "sandbox", "recovered", "persisted")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def prefix_hash(messages) -> str:
    """Hash of the transcript prefix EXACTLY as sent, so a resume can prove it is the same.

    Byte-identical matters: the prefix cache only reuses when the new prompt extends the old
    one exactly, so a resume that re-renders whitespace or reorders keys pays the cold path.
    """
    return hashlib.sha256(_canon(list(messages)).encode("ascii")).hexdigest()[:32]


class RunStore:
    """Durable run records: one JSON file per run, written atomically."""

    def __init__(self, dir_path):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id):
        return self.dir / (str(run_id) + ".json")

    def save(self, record: dict):
        rec = dict(record)
        rec["updated_at"] = time.time()
        p = self._path(rec["run_id"])
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)
        return rec

    def load(self, run_id):
        p = self._path(run_id)
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def list_runs(self, state=None):
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if state is None or rec.get("state") == state:
                out.append(rec)
        return out

    def delete(self, run_id):
        try:
            self._path(run_id).unlink()
        except OSError:
            pass


PARKED = "awaiting_approval"
RESUMABLE = (PARKED, "stale_resume")


def park(store, run_id, messages, pending_request_id, sandbox=None, policy=None,
         meta=None):
    """Record a run that stopped waiting for an owner, so it can be resumed later.

    The record carries the transcript so far (the PREFIX), its hash, the pending request, and
    the resume token. Nothing is inferred at resume time: everything needed is on disk.

    An EMPTY transcript is refused rather than parked. `prefix_hash([])` is a real value, so
    a park with no messages would resume against a meaningless prefix - it would either
    wrongly accept a diverged transcript or wrongly refuse the real one.
    """
    msgs = list(messages or [])
    if not msgs:
        raise ValueError("refusing to park %s with an empty transcript: there is no prefix "
                         "to resume from" % run_id)
    rec = dict(meta or {})
    rec.update({"run_id": run_id, "state": PARKED,
                "messages": msgs,
                "prefix_hash": prefix_hash(msgs),
                "pending_request_id": pending_request_id,
                "sandbox": sandbox or {}, "policy": policy or {},
                "created_at": rec.get("created_at") or time.time()})
    return store.save(rec)


def resume_ready(store, run_id, current_messages=None):
    """Can this run be resumed? Returns (ok, code, record).

    `code` is `stale_resume` when the current transcript no longer matches the recorded
    prefix - the honest failure, because resuming on a diverged prefix would silently mix two
    different conversations.
    """
    rec = store.load(run_id)
    if not rec:
        return False, "no_such_run", None
    if rec.get("state") not in RESUMABLE:
        return False, "not_parked", rec
    if rec.get("state") == "stale_resume":
        # Already proven stale once. It stays refused until re-parked: resuming it now would
        # silently mix two different transcripts.
        return False, "stale_resume", rec
    if current_messages is not None:
        if prefix_hash(current_messages) != rec.get("prefix_hash"):
            rec = dict(rec, state="stale_resume",
                       stale_at=time.time(),
                       reason="the transcript prefix changed since this run was parked")
            store.save(rec)
            return False, "stale_resume", rec
    return True, "", rec


def resume_prompt(rec, tool_result_text):
    """The exact prompt for a resumed call: prior prefix + the tool result, BYTE-IDENTICAL.

    Appending `tool_result_text` unchanged is what lets the engine reuse the prefix. Anything
    clever here (re-wrapping, re-ordering, re-serialising) costs a cold decode every resume.
    """
    msgs = list(rec.get("messages") or [])
    msgs.append({"role": "tool", "content": tool_result_text})
    return msgs


# ---- c-242: persistent panel run records (plan survives restart, by design) ----------------

def _safe_panel_run_id(run_id):
    s = str(run_id or "").strip()
    if not s or s in (".", "..") or any(ch in s for ch in "/\\:") or ".." in s:
        raise ValueError("bad run id")
    return s


def _jsonable(v):
    """Explicit coercion to plain JSON values (Path->str, set/tuple->list, to_dict, else str)."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, dict):
        return dict((str(k), _jsonable(val)) for k, val in v.items())
    if isinstance(v, (list, tuple, set)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "to_dict"):
        return _jsonable(v.to_dict())
    return str(v)


def panel_projection(rec):
    """Exactly PANEL_FIELDS, coerced and bounded (todos <=20 x 200 chars, summary <=2000)."""
    out = {}
    for k in PANEL_FIELDS:
        v = rec.get(k)
        if k == "todos":
            items = []
            for t in (v or [])[:PANEL_TODO_ITEM_MAX]:
                if isinstance(t, dict):
                    items.append({"text": str(t.get("text") or "")[:PANEL_TODO_TEXT_MAX],
                                  "status": str(t.get("status") or "pending")})
                else:
                    items.append({"text": str(t)[:PANEL_TODO_TEXT_MAX], "status": "pending"})
            v = items
        elif k == "summary":
            v = str(v or "")[:SUMMARY_MAX]
        elif k in ("run_id", "state", "phase", "reason", "stop_reason", "todo_state"):
            v = None if v is None else str(v)
        elif k in ("recovered", "persisted"):
            v = bool(v)
        out[k] = _jsonable(v)
    return out


class PanelRunStore:
    """One JSON file per panel run record under <state>/agent_runs (atomic, pruned by started).

    Load ignores non-`*.json` files (a crash-orphaned `.tmp` is never parsed). A record still
    in state 'running' is relabelled stopped/interrupted/recovered and written back — ONLY
    state/stop_reason/recovered/reason change; started/updated are preserved verbatim.
    """
    def __init__(self, state_dir):
        self.dir = Path(state_dir) / "agent_runs"

    def _path(self, run_id):
        return self.dir / (_safe_panel_run_id(run_id) + ".json")

    def _write(self, rec):
        proj = panel_projection(rec)
        self.dir.mkdir(parents=True, exist_ok=True)
        p = self._path(proj["run_id"])
        tmp = p.with_name("%s.%d.%s.tmp" % (p.name, os.getpid(), uuid.uuid4().hex[:8]))
        tmp.write_text(json.dumps(proj, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(str(tmp), str(p))
        return p, proj

    def save(self, rec):
        rec["persisted"] = True                    # written as persisted:true on disk
        p, proj = self._write(rec)
        self._prune(keep_id=proj["run_id"])
        return proj

    def _prune(self, keep_id):
        items = []
        try:
            files = list(self.dir.glob("*.json"))     # *.json only — never a .tmp
        except OSError:
            return
        for f in files:
            if f.name == keep_id + ".json":
                continue                              # never prune the record just saved
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                st = float(d.get("started") or 0)
            except (OSError, ValueError):
                try:
                    st = float(f.stat().st_mtime)
                except OSError:
                    st = 0.0
            items.append((st, f.name))
        items.sort(reverse=True)
        for _st, name in items[AGENT_RUN_KEEP - 1:]:
            try:
                os.remove(str(self.dir / name))
            except OSError:
                pass

    def load(self, limit=None):
        recs = []
        if not self.dir.is_dir():
            return {}
        for f in sorted(self.dir.glob("*.json")):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict) or not rec.get("run_id"):
                continue
            rec["persisted"] = True
            if rec.get("state") == "running":
                rec["state"] = "stopped"
                rec["stop_reason"] = "interrupted"
                rec["recovered"] = True
                rec["reason"] = "server restarted while the run was active"
                try:
                    self._write(rec)                  # started/updated preserved
                except OSError:
                    pass
            recs.append(rec)
        recs.sort(key=lambda r: (float(r.get("started") or 0), str(r.get("run_id") or "")))
        if limit is not None:
            recs = recs[-int(limit):]
        return dict((r["run_id"], r) for r in recs)


def persist_panel_record(store, rec):
    """Save rec via store; never raises. Sets persisted true/false + persist_error on rec."""
    if store is None or rec is None:
        return False
    try:
        rec["persisted"] = True
        store.save(rec)
        rec.pop("persist_error", None)
        return True
    except Exception as e:
        rec["persisted"] = False
        rec["persist_error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
        return False
