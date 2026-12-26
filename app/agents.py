"""Agent runtime, step 1: the ToolCall record and the fence parser (Chloe's spec).

Contract (verify/chloe-agents-1.md):
  * ONE encoding path. A model emits a ```tool_call fenced block containing strict JSON:
        {"tool": "<name>", "args": {...}}
    The parser never guesses: anything malformed is a MalformedCall carrying the raw text
    and a reason, so the record shows what the model actually said.
  * Vendor-native tool payloads are a DECODER into this same record (step 7), not a second
    execution path. Their fixtures must produce identical ToolCall records.
  * Nothing here executes anything. Parsing, scope checking and dispatch are separate, so a
    malformed call cannot reach a tool.

Why a hand-written state machine instead of a regex: a fenced block can contain a fence-like
line inside a JSON string. The scanner tracks string/escape state, so it finds the closing
fence only at a real line boundary outside a string.
"""

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import sandbox

FENCE_OPEN = "```tool_call"
FENCE_CLOSE = "```"
MAX_CALLS = 8              # a reply may request several calls in one turn
MAX_ARGS_CHARS = 20000     # refuse absurd payloads instead of parsing them

# Typed reasons. A recorded reason is a fact; free text is not.
REASONS = (
    "unterminated_fence",     # opened but never closed
    "bad_json",               # strict JSON parse failed
    "not_an_object",          # valid JSON, wrong shape
    "missing_tool",           # no "tool" key, or not a string
    "missing_args",           # no "args" object
    "args_too_large",         # over MAX_ARGS_CHARS
    "unknown_tool",           # not in the registry (filled by the gate, not the parser)
)


class ToolCall:
    """One parsed call. `ok` is the ONLY thing the dispatcher may trust."""

    __slots__ = ("index", "tool", "args", "raw", "reason", "ok", "native_id")

    def __init__(self, index, tool=None, args=None, raw="", reason=""):
        self.index = index
        self.tool = tool
        self.args = args if args is not None else {}
        self.raw = raw
        self.reason = reason
        self.ok = reason == ""
        self.native_id = None      # provider's call id when the call came from a native
                                   # tool_calls payload; None for fence-parsed calls

    def as_dict(self):
        d = {"index": self.index, "ok": self.ok, "raw": self.raw}
        if self.ok:
            d["tool"] = self.tool
            d["args"] = self.args
        else:
            d["reason"] = self.reason
        return d

    def __repr__(self):
        return "<ToolCall %d %s%s>" % (self.index, self.tool or "-",
                                       "" if self.ok else " (%s)" % self.reason)


def _scan_fences(text):
    """Yield (body, raw) for each fenced block, honouring JSON strings.

    Returns bodies plus a list of (raw, unterminated) so a truncated reply is reported,
    not silently dropped. The scanner is deliberately small and total: no backtracking,
    no regex, no guessing.
    """
    out = []
    i = 0
    n = len(text)
    while True:
        start = text.find(FENCE_OPEN, i)
        if start < 0:
            break
        body_start = start + len(FENCE_OPEN)
        # the opening fence must end its line, else it is prose mentioning the marker
        nl = text.find("\n", body_start)
        if nl < 0:
            out.append((text[body_start:], text[start:], True))
            break
        if text[body_start:nl].strip():
            i = nl + 1
            continue
        pos = nl + 1
        in_str = False
        esc = False
        end = -1
        while pos < n:
            ch = text[pos]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                pos += 1
                continue
            if ch == '"':
                in_str = True
                pos += 1
                continue
            # A closing fence is a line consisting of ``` - it may be the very first line
            # of the body (an empty block), which is a malformed CALL, not an unterminated
            # fence. Check both "at pos" and "right after a newline".
            if text.startswith(FENCE_CLOSE, pos) and (pos == nl + 1 or text[pos - 1] == "\n"):
                end = pos
                break
            pos += 1
        if end < 0:
            out.append((text[nl + 1:], text[start:], True))
            break
        body = text[nl + 1:end].rstrip("\r\n")
        out.append((body, text[start:end + len(FENCE_CLOSE)], False))
        i = end + len(FENCE_CLOSE)
    return out


def parse_calls(text, limit=MAX_CALLS, header=None):
    """Every tool call in a model reply, in order, each either ok or typed-and-not-ok.

    A reply with no fence yields []. A reply with more than `limit` blocks yields that
    many calls plus one extra typed record, so truncation is visible rather than silent.

    `header` is stripped before scanning. The instruction header contains a WORKED EXAMPLE
    inside a real tool_call fence - the model needs a copyable shape - so if a reply echoes
    the header back, the example must not be executed as if the model had asked for it.
    """
    if not isinstance(text, str) or not text:
        return []
    scan = text
    if header:
        scan = scan.replace(header.strip(), "")
    calls = []
    for body, raw, unterminated in _scan_fences(scan):
        idx = len(calls)
        if unterminated:
            calls.append(ToolCall(idx, raw=raw, reason="unterminated_fence"))
            continue
        if len(body) > MAX_ARGS_CHARS:
            calls.append(ToolCall(idx, raw=raw, reason="args_too_large"))
            continue
        try:
            obj = json.loads(body)
        except ValueError:
            calls.append(ToolCall(idx, raw=raw, reason="bad_json"))
            continue
        if not isinstance(obj, dict):
            calls.append(ToolCall(idx, raw=raw, reason="not_an_object"))
            continue
        tool = obj.get("tool")
        args = obj.get("args")
        if not isinstance(tool, str) or not tool.strip():
            calls.append(ToolCall(idx, raw=raw, reason="missing_tool"))
            continue
        if not isinstance(args, dict):
            calls.append(ToolCall(idx, raw=raw, reason="missing_args"))
            continue
        calls.append(ToolCall(idx, tool=tool.strip(), args=args, raw=raw))
    if len(calls) > limit:
        extra = len(calls) - limit
        calls = calls[:limit]
        calls.append(ToolCall(limit, raw="", reason="args_too_large"
                              if extra else "bad_json"))
        calls[-1].ok = False
    return calls


class ToolResult:
    """The outcome of one dispatched call. Every field is a fact about what happened."""

    __slots__ = ("index", "tool", "status", "code", "error", "result", "terminal", "rule_id")

    def __init__(self, index, tool, status, code="", error="", result=None):
        self.index = index
        self.tool = tool
        self.status = status          # ok | denied | malformed | error | violation
        self.code = code
        self.error = error
        self.result = result if isinstance(result, dict) else {}
        self.terminal = False         # a boundary violation stops the whole run
        self.rule_id = None           # which owner rule stopped it, when one did

    @classmethod
    def for_call(cls, call, status, code="", error="", result=None):
        return cls(getattr(call, "index", 0), getattr(call, "tool", None),
                   status, code, error, result)

    @property
    def ok(self):
        return self.status == "ok"

    def as_dict(self):
        d = {"index": self.index, "tool": self.tool, "status": self.status}
        if self.code:
            d["code"] = self.code
        if self.error:
            d["error"] = self.error
        if self.rule_id:
            d["rule_id"] = self.rule_id
        if self.terminal:
            d["terminal"] = True
        if self.status == "ok":
            d["result"] = self.result
        return d

    def __repr__(self):
        return "<ToolResult %s %s%s>" % (self.tool, self.status,
                                         "" if self.ok else " (%s)" % (self.code or "-"))



def _tool_list_dir(args, ctx):
    root = ctx.get("root")
    if not root:
        raise ValueError("no root declared for this agent")
    base = resolve_hard(root, args.get("path") or ".")
    if not base.is_dir():
        return {"path": str(base), "error": "not a directory", "entries": []}
    entries = []
    for p in sorted(base.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:400]:
        entries.append({"name": p.name, "dir": p.is_dir(),
                        "bytes": p.stat().st_size if p.is_file() else None})
    return {"path": str(base), "count": len(entries), "entries": entries}


def _tool_read_file(args, ctx):
    root = ctx.get("root")
    if not root:
        raise ValueError("no root declared for this agent")
    p = resolve_hard(root, args.get("path"))
    if not p.is_file():
        return {"path": str(p), "error": "not a file"}
    limit = int(args.get("limit") or 400)
    limit = max(1, min(limit, 2000))
    start = max(1, int(args.get("start") or 1))
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    chunk = lines[start - 1:start - 1 + limit]
    return {"path": str(p), "total_lines": len(lines), "start": start,
            "returned": len(chunk), "text": "\n".join(chunk)}


def _tool_grep(args, ctx):
    root = ctx.get("root")
    if not root:
        raise ValueError("no root declared for this agent")
    needle = str(args.get("pattern") or "")
    if not needle:
        raise ValueError("pattern is required")
    scope = resolve_hard(root, args.get("path") or ".")
    limit = max(1, min(int(args.get("limit") or 60), 400))
    hits = []
    files = [scope] if scope.is_file() else sorted(scope.rglob("*"))
    for f in files:
        if len(hits) >= limit:
            break
        if not f.is_file():
            continue
        try:
            if f.stat().st_size > 2 * 1024 * 1024:
                continue
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if needle in line:
                    hits.append({"file": str(f), "line": i, "text": line[:300]})
                    if len(hits) >= limit:
                        break
        except OSError:
            continue
    return {"pattern": needle, "hits": hits, "count": len(hits)}


def _make_diff(old: str, new: str, label: str) -> str:
    import difflib
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        fromfile="a/" + label, tofile="b/" + label))


def _tool_write_file(args, ctx):
    """Atomic write inside the root, returning a diff the PARENT can re-derive.

    Chloe's reasoning: a write is the only tier where "the child claims X" can be checked,
    because the parent can re-read the file and re-run the diff. Same-volume temp then
    os.replace; a cross-volume replace is a typed error, never silently retried.
    """
    root = ctx.get("root")
    if not root:
        raise ValueError("no root declared for this agent")
    p = resolve_hard(root, args.get("path"))
    text = args.get("text")
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    old = ""
    existed = p.is_file()
    if existed:
        old = p.read_text(encoding="utf-8", errors="replace")
    snap = ctx.get("snapshot")
    if snap is not None:
        # Capture BEFORE the write, so revert has the pre-state. A snapshot taken after is a
        # copy of the damage. c-228: every write is a touch with its turn number.
        try:
            snap.capture(str(p.relative_to(Path(root).resolve())).replace("\\", "/"), p,
                         turn=ctx.get("turn"))
        except (OSError, ValueError):
            pass
    diff = _make_diff(old, text, str(p.relative_to(Path(root).resolve())).replace("\\", "/"))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".agenttmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="")
        os.replace(tmp, p)
    except OSError as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise OSError("atomic write failed (same-volume replace required): %s" % e) from None
    return {"path": str(p), "existed": existed, "bytes": len(text.encode("utf-8")),
            "diff": diff, "diff_lines": diff.count(chr(10))}


TODO_STATUSES = ("pending", "active", "done")
TODO_MAX_ITEMS = 20
TODO_TEXT_MAX = 200


def _tool_todo(args, ctx):
    """Record or replace the visible plan (checklist) for this run.

    c-233 invariant: the plan is IN-PROCESS RUN STATE (ctx["todos"] + the live run record),
    not a disk write, so `todo` is TIER_READ under the disk-write definition. A future reader
    must not "fix" it to TIER_WRITE. Full-list replace keeps it idempotent; all_done is
    derived from the sent list (never tracked alongside it). Call once per plan revision,
    not once per item.
    """
    items = args.get("items")
    if not isinstance(items, list):
        raise ValueError("items must be a list of {text, status}")
    if len(items) > TODO_MAX_ITEMS:
        raise ValueError("too many todo items: %d > %d" % (len(items), TODO_MAX_ITEMS))
    clean = []
    for i, it in enumerate(items):
        if isinstance(it, str):
            text, status = it.strip(), "pending"
        elif isinstance(it, dict):
            text = str(it.get("text") or "").strip()
            status = str(it.get("status") or "pending").strip().lower()
        else:
            raise ValueError("item %d is not a string or object" % i)
        if not text:
            raise ValueError("item %d has empty text" % i)
        if status not in TODO_STATUSES:
            raise ValueError("bad_todo_status: item %d status %r" % (i, status))
        clean.append({"text": text[:TODO_TEXT_MAX], "status": status})
    counts = {s: sum(1 for it in clean if it["status"] == s) for s in TODO_STATUSES}
    out = {"items": clean, "counts": counts,
           "all_done": bool(clean) and counts["done"] == len(clean)}
    ctx["todos"] = clean
    cb = ctx.get("on_todo")
    if callable(cb):
        try:
            cb(clean, out)
        except Exception:
            pass
    return out


def default_registry():
    """The agent-visible tools: read tier + atomic write tier. No shell tool exists here.

    Egress is denied by ABSENCE (Chloe): none of these import a network module, so there is
    no HTTP client for an agent to reach. A test asserts that property over the registry.
    """
    reg = Registry()
    reg.register(ToolSpec(
        "list_dir", TIER_READ, "List a directory inside the declared root.",
        {"path": "relative directory, default ."},
        _tool_list_dir))
    reg.register(ToolSpec(
        "read_file", TIER_READ, "Read a UTF-8 text file inside the declared root.",
        {"path": "relative file", "start": "1-based line, optional", "limit": "lines, max 2000"},
        _tool_read_file))
    reg.register(ToolSpec(
        "grep", TIER_READ, "Find a literal string in files under the declared root.",
        {"pattern": "literal text", "path": "relative file or dir, optional", "limit": "max hits, default 60"},
        _tool_grep))
    reg.register(ToolSpec(
        "todo", TIER_READ,
        "Record the visible plan (checklist). Call once per plan revision, not per item: "
        "send the full list, <=20 items; status pending|active|done. Run state only, no disk write.",
        {"items": "[{text, status}] full list replace"}, _tool_todo))
    reg.register(ToolSpec(
        "write_file", TIER_WRITE, "Atomically write a text file inside the root; returns a diff.",
        {"path": "relative file", "text": "full new contents"}, _tool_write_file))
    return reg





def resolve_in_root(root, rel):
    """Resolve `rel` under `root`, or raise ScopeEscape. Chloe's containment list applied.

    Checks, in order, and every one of them is tested:
      1. empty / not a string
      2. absolute paths and drive letters
      3. UNC (\\\\server\\share) and extended-length (\\\\?\\ , \\\\.\\) prefixes
      4. traversal after normalisation (resolve() collapses .. and .)
      5. symlink / junction escape: the RESOLVED path must still be under the root
      6. 8.3 short names: resolved by realpath, so a short-name alias cannot smuggle a
         different target past the prefix check
    The root itself is resolved first, so a symlinked root compares against its target.
    """
    if not isinstance(rel, str) or not rel.strip():
        raise ScopeEscape("empty path")
    raw = rel.strip()
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise ContainmentViolation("scope_escape",
                                   "UNC or extended-length path refused: %s" % raw, raw)
    if os.path.isabs(raw) or (len(raw) > 1 and raw[1] == ":"):
        raise ContainmentViolation("scope_escape",
                                   "absolute path refused: %s" % raw, raw)
    base = Path(root).resolve()
    target = (base / raw).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        raise ContainmentViolation("scope_escape",
                                   "path escapes the declared root: %s" % raw, raw) from None
    return target


class ScopeEscape(Exception):
    """A path left the declared root. Typed, because 'denied' and 'broken' differ."""


# Scope tiers (Chloe's ruling): the tier is a property of the TOOL, the grant is a property
# of the AGENT. A tool is callable only if the agent's scope covers the tool's tier.
TIER_READ = "read"        # inspects; cannot change anything
TIER_WRITE = "write"      # atomic write inside a declared root; returns a diff
TIER_SHELL = "shell"      # exists as a tier, OFF by default, boundary named not claimed

SCOPE_ORDER = {TIER_READ: 1, TIER_WRITE: 2, TIER_SHELL: 3}

# Typed denials. A denied call is recorded with a reason, never dropped or retried blind.
DENY = ("scope_denied",            # agent's grant does not cover the tool's tier
        "unknown_tool",            # not in the registry at all
        "scope_escape",            # path escapes the declared root
        "not_an_agent_tool",       # registered but not exposed to agents
        "disabled",                # tier exists but is switched off (shell today)
        "bad_args")                # required argument missing or wrong type


class ToolSpec:
    """One registered capability. `run(args, ctx)` must return a dict, never text."""

    __slots__ = ("name", "tier", "description", "schema", "run", "agent_visible")

    def __init__(self, name, tier, description, schema, run, agent_visible=True):
        self.name = name
        self.tier = tier
        self.description = description
        self.schema = schema
        self.run = run
        self.agent_visible = agent_visible

    def public(self):
        return {"name": self.name, "tier": self.tier, "description": self.description,
                "schema": self.schema}


class Registry:
    """The gate. Dispatch checks the grant here, not in the prompt."""

    def __init__(self):
        self._tools = {}

    def register(self, spec):
        if spec.name in self._tools:
            raise ValueError("duplicate tool: %s" % spec.name)
        self._tools[spec.name] = spec
        return spec

    def get(self, name):
        return self._tools.get(name)

    def names(self, tier=None, agent_visible_only=True):
        out = []
        for t in self._tools.values():
            if tier is not None and t.tier != tier:
                continue
            if agent_visible_only and not t.agent_visible:
                continue
            out.append(t.name)
        return sorted(out)

    def describe(self, max_tier=TIER_READ):
        """Stable, sorted tool-definition block for a prompt (Chloe: stable prefix first)."""
        ceiling = SCOPE_ORDER.get(max_tier, 1)
        return [t.public() for t in sorted(self._tools.values(), key=lambda x: x.name)
                if t.agent_visible and SCOPE_ORDER.get(t.tier, 9) <= ceiling]

    def dispatch(self, call, grant_tier, ctx):
        """Run one ToolCall if the grant covers it. Returns a typed result dict.

        Order matters: unknown -> tier -> disabled -> args. A call is never handed to a
        tool implementation before every check has passed.
        """
        from agents import ToolResult  # same module tree; keeps the import graph obvious

        if not getattr(call, "ok", False):
            return ToolResult.for_call(call, status="malformed", code="malformed_call",
                                       error="the model's call did not parse (%s)" % call.reason)
        spec = self._tools.get(call.tool)
        if spec is None:
            return ToolResult.for_call(call, status="denied", code="unknown_tool",
                                       error="no such tool: %s" % call.tool)
        if not spec.agent_visible:
            return ToolResult.for_call(call, status="denied", code="not_an_agent_tool",
                                       error="tool %s is not exposed to agents" % call.tool)
        if SCOPE_ORDER.get(spec.tier, 9) > SCOPE_ORDER.get(grant_tier, 0):
            return ToolResult.for_call(call, status="denied", code="scope_denied",
                                       error="agent scope %r does not cover tier %r"
                                             % (grant_tier, spec.tier))
        if spec.tier == TIER_SHELL and not (ctx or {}).get("shell_enabled"):
            return ToolResult.for_call(call, status="denied", code="disabled",
                                       error="shell tier is off; it is never on by default")
        # Owner rules are checked HERE, on the args, before the tool sees them. A rule that
        # only lived in the prompt could be ignored by the model; this cannot.
        rules = (ctx or {}).get("rules")
        if rules is not None:
            try:
                rules.check(call.tool, call.args)
            except RuleViolation as e:
                res = ToolResult.for_call(call, status="violation",
                                          code="rule_violation", error=e.detail)
                res.terminal = True
                res.rule_id = getattr(e, "rule", {}).get("id") if isinstance(e.rule, dict) else None
                return res
        try:
            out = spec.run(call.args, ctx or {})
        except ContainmentViolation as e:
            # A boundary was crossed. This is TERMINAL and it never becomes a denial the
            # agent could retry around - the loop stops on this record.
            res = ToolResult.for_call(call, status="violation", code=e.code,
                                      error=e.detail)
            res.terminal = True
            return res
        except Exception as e:                      # a tool must not kill the agent loop
            return ToolResult.for_call(call, status="error", code="tool_error",
                                       error="%s: %s" % (type(e).__name__, e))
        if not isinstance(out, dict):
            return ToolResult.for_call(call, status="error", code="tool_error",
                                       error="tool returned %s, expected a dict" % type(out).__name__)
        return ToolResult.for_call(call, status="ok", code="", result=out)



AGENT_STOP = ("done", "max_turns", "budget_tokens", "budget_wall", "tool_error",
              "malformed_call", "cancelled", "parent_dead", "no_model", "child_dead",
              "containment_violation")

# Her prompt order, exactly: stable tool defs FIRST so sibling agents share the longest
# common prefix (prefix reuse only when the new prompt extends the previous one exactly),
# then role, then brief, then conversation. Anything volatile belongs at the end.
PROMPT_HEADER = """You are a subagent working for a parent process. You act by emitting a
tool call, nothing else. The call is a fenced block whose marker is tool_call (three
backticks, then tool_call), containing strict JSON of this shape:

    {"tool": "<name>", "args": {...}}

EVERY tool argument goes INSIDE "args". Nothing except "tool" and "args" may appear at the
top level. For a tool that takes argv, the call looks exactly like this:

```tool_call
{"tool": "sandbox_exec", "args": {"argv": ["python", "-c", "print(1)"], "why": "check it runs"}}
```

Putting "argv" at the top level beside "tool", or writing this JSON without the fence, is
refused - the parent only acts on a fenced call.

Rules you cannot override:
- One call per reply. Wait for the result before the next.
- Tools are limited to the list below. Anything else is refused.
- Every path is relative to your declared root. Absolute paths, ../ and UNC are refused.
- You cannot reach the network; there is no network tool.
- When finished, reply with a short SUMMARY: what you did, what you found, what you did not
  do. Do not paste transcripts or file contents. Your parent verifies; you report.
"""


def build_prompt(tool_defs, role, brief, transcript=None):
    """Stable prefix first (Chloe's cache argument), volatile tail last."""
    parts = [PROMPT_HEADER,
             "## Tools available (scope: %s)\n" % role.get("grant", TIER_READ) +
             "\n".join("- %s(%s): %s" % (t["name"],
                                          ", ".join(("%s: %s" % (k, v)) for k, v in (t.get("schema") or {}).items()),
                                          t["description"])
                       for t in tool_defs)]
    if role.get("rules"):
        parts.append("## House rules (from the owner)\n" +
                     "\n".join("- " + r for r in role["rules"]))
    parts.append("## Your role\n%s" % (role.get("instructions") or "Do the task in the brief."))
    parts.append("## Brief\n%s" % brief)
    for i, msg in enumerate(transcript or []):
        parts.append("## Step %d (%s)\n%s" % (i + 1, msg.get("role"), msg.get("content", "")))
    return "\n\n".join(parts) + "\n"


class AgentRun:
    """One agent's run record. Everything the parent and the ledger need, nothing else."""

    __slots__ = ("agent_id", "stop_reason", "summary", "turns", "calls", "results",
                 "model_requested", "model_used", "prompt_reused", "elapsed_s", "error",
                 "transcript", "shape_anomalies", "todos")

    def __init__(self, agent_id, model_requested=None, model_used=None):
        self.agent_id = agent_id
        self.stop_reason = "done"
        self.summary = ""
        self.turns = 0
        self.calls = []          # ToolCall records, in order
        self.results = []        # ToolResult records, index-aligned with calls
        self.model_requested = model_requested
        self.model_used = model_used
        self.prompt_reused = []  # per TURN, never aggregated (Chloe)
        self.elapsed_s = 0.0
        self.error = ""
        self.transcript = []             # the exact messages sent, for a resumable park
        # Shape anomalies observed in this run's transcript. Chloe's amendment 1: a counter in
        # the record, not a log line. -1 means the check itself failed; 0 means clean.
        self.shape_anomalies = 0
        self.todos = []                  # c-233: visible plan (last todo call), in-process only

    def transcript_messages(self):
        """The messages actually sent, in send order, for a resumable park.

        A parked run must carry its PREFIX, not a plan: resuming from this and appending the
        tool result byte-identically is what lets the prefix cache reuse instead of paying a
        cold decode. `transcript` in the loop is exactly that list.
        """
        return [dict(m) for m in getattr(self, "transcript", [])]

    def as_dict(self):
        todos = [dict(t) for t in (self.todos or [])]
        if not todos:
            todo_state = "empty"          # c-233 blocking 4: default empty, never None
        elif all((t.get("status") or "pending") == "done" for t in todos):
            todo_state = "all_done"
        else:
            todo_state = "open"
        return {"agent_id": self.agent_id, "stop_reason": self.stop_reason,
                "summary": self.summary, "turns": self.turns,
                "model_requested": self.model_requested, "model_used": self.model_used,
                "prompt_reused": list(self.prompt_reused),
                "elapsed_s": round(self.elapsed_s, 3), "error": self.error,
                "calls": [c.as_dict() for c in self.calls],
                "results": [r.as_dict() for r in self.results],
                "todos": todos, "todo_state": todo_state}


def run_agent(agent_id, generate, brief, registry, grant_tier=TIER_READ, root=None,
              max_turns=6, budget_max_turns=None, wall_budget_s=120.0, shell_enabled=False,
              model_requested=None, model_used=None, spawned_by="parent", depth=0,
              max_depth=1, rules=None, snapshot=None, on_todo=None):
    """Drive one agent to a summary. `generate(prompt) -> (text, meta)` is injected.

    Bounds, all typed (Chloe): turn cap, wall budget, and a child may not spawn (depth 1).
    The loop never guesses: a malformed call is recorded and the agent is told to retry
    with a valid call, up to the turn cap, then it stops with a reason.
    """
    import time as _time
    run = AgentRun(agent_id, model_requested, model_used)
    t0 = _time.time()
    cap = int(budget_max_turns or max_turns)
    if depth >= max_depth:
        run.stop_reason = "cancelled"
        run.error = "depth limit %d reached; agents cannot spawn agents in v1" % max_depth
        return run
    # c-228: the snapshot is wired into ctx (it was dead code: WriteSnapshot had 0 call sites
    # while the record still claimed write_isolation="direct+snapshot").
    ctx = {"root": root, "shell_enabled": bool(shell_enabled), "agent_id": agent_id,
           "depth": depth, "spawned_by": spawned_by, "rules": rules,
           "snapshot": snapshot, "turn": 0, "on_todo": on_todo}
    transcript = []
    run.transcript = transcript          # so a park can carry the exact prefix it sent

    for turn in range(cap):
        if _time.time() - t0 > wall_budget_s:
            run.stop_reason = "budget_wall"
            break
        run.turns += 1
        ctx["turn"] = turn
        prompt = build_prompt(registry.describe(grant_tier),
                              {"grant": grant_tier,
                               "rules": list(getattr(rules, "advisory", []) or [])},
                              brief, transcript)
        try:
            text, meta = generate(prompt)
        except Exception as e:
            # A model/generator failure is NOT a tool failure: it means the child could not
            # be driven at all. Chloe named this stop reason ChildDead; keeping it distinct
            # from tool_error is what lets a parent tell "the tool failed" from "the agent
            # never ran".
            run.stop_reason = "child_dead"
            run.error = "ChildDead: %s: %s" % (type(e).__name__, e)
            break
        meta = meta or {}
        if meta.get("reused") is not None:
            run.prompt_reused.append(meta.get("reused"))
        if meta.get("model_used") and not run.model_used:
            run.model_used = meta.get("model_used")
        calls = parse_calls(text or "", header=PROMPT_HEADER)
        if not calls:
            run.summary = (text or "").strip()
            # A reply carrying no call is only "done" if the run is not already stopped for a
            # reason. The model often answers the approval prompt with prose AFTER the park
            # was decided, and overwriting "approval_timeout" with "done" loses the only
            # field that says why the run stopped.
            if run.stop_reason in ("", "done"):
                run.stop_reason = "done"
            break
        for c in calls:
            if c.ok:
                res = registry.dispatch(c, grant_tier, ctx)
            else:
                res = ToolResult.for_call(c, status="malformed", code="malformed_call",
                                          error="unparseable call (%s)" % c.reason)
            run.calls.append(c)
            run.results.append(res)
            # An approval outcome is terminal for the RUN: a command awaiting an answer is a
            # parked run, not a turn to continue past. Without this the loop kept going,
            # stop_reason stayed "done", and the worker never parked anything.
            _code = (res.result or {}).get("code") if res.result else None
            if _code in ("approval_timeout", "cancelled", "approval_required"):
                run.stop_reason = _code
                run.error = "approval: %s" % ((res.result or {}).get("error") or _code)
                # The transcript is only appended AFTER a successful dispatch, so a pending
                # approval would park with an EMPTY prefix and nothing to resume against.
                # Record the call the run was about to make, plus the fact that it is
                # waiting - that is the real prefix.
                if c.raw:
                    run.transcript.append({"role": "assistant", "content": c.raw})
                run.transcript.append({
                    "role": "tool",
                    "content": json.dumps({"status": "awaiting_approval",
                                           "code": _code,
                                           "request_id": (res.result or {}).get("request_id")},
                                          sort_keys=True)})
                break
            if getattr(res, "terminal", False):
                # A containment violation ends the run here. No further tool call is
                # attempted, no summary is fabricated: the record carries the violation.
                run.stop_reason = "containment_violation"
                run.error = "%s: %s" % (res.code or "violation", res.error or "")
                break
            transcript.append({"role": "assistant", "content": c.raw})
            transcript.append({"role": "tool", "content": json.dumps(res.as_dict())[:4000]})
            if res.code == "malformed_call":
                run.stop_reason = "malformed_call"
        if run.stop_reason in ("malformed_call", "containment_violation"):
            # Both are terminal: neither may be followed by another turn. A violation that
            # merely breaks the inner call loop leaves the outer turn loop running, which is
            # how an agent gets a second chance after crossing a boundary.
            break
        if turn == cap - 1:
            # If the final turn ended in a pending approval, that is the reason - the run is
            # WAITING, not exhausted. Recording max_turns here sent a parked run to a resume
            # path that then had to guess.
            if run.stop_reason in ("approval_timeout", "approval_required", "cancelled"):
                break
            run.stop_reason = "max_turns"
    run.elapsed_s = _time.time() - t0
    run.todos = [dict(t) for t in (ctx.get("todos") or [])]   # c-233: visible plan snapshot
    # Chloe's amendment 1: one integer in the record, emitted with the run. Never raises and
    # never changes stop_reason - this engine sends fenced text, so a shape anomaly is a
    # measurement worth having, not a failure worth stopping for.
    try:
        import transcript as _ts
        run.shape_anomalies = _ts.count_anomalies(run.transcript_messages())
    except Exception:
        run.shape_anomalies = -1
    if not run.summary and run.stop_reason == "done":
        run.summary = "(no summary returned by the agent)"
    return run













def run_approved_command(argv, cwd, root, approval, run_id, env_subset=None,
                         timeout_s=60.0, queue=None, request_meta=None, on_request=None,
                         approval_timeout_s=None, should_stop=None):
    """Execute an approved command with NO shell, re-verifying the key at execution time.

    Order matters and each step is its own refusal:
      1. precheck (argv shape, shell metacharacters, absolute paths inside the root)
      2. approval: `always`/`session` from the registry, else ask the out-of-band queue
      3. TOCTOU: re-compute the key immediately before exec; if it changed since approval,
         deny (approve-then-rewrite is a two-step attack)
      4. exec WITHOUT a shell, inside a Job Object with a wall cap
      5. cap the output and record what was dropped
    """
    ok, code, detail = precheck_command(argv, root)
    if not ok:
        return {"ok": False, "code": code, "error": detail, "approved": False}
    key = ApprovalKey(argv, cwd, env_subset)
    approved_at = key.digest()
    scope = approval.scope_of(approved_at, run_id)
    decision = scope or ""
    if not scope:
        # A key that WAS approved and has since changed is a different finding from a key
        # nobody ever approved. Reporting the second as the first hides an approve-then-
        # rewrite attempt behind a routine prompt, so we say what actually happened.
        prior = approval.any_prior_key(argv, cwd, env_subset, run_id)
        if prior:
            return {"ok": False, "code": "approval_stale", "approved": False,
                    "error": ("this command was approved, but it has changed since "
                              "(script contents or cwd). Refusing instead of re-prompting."),
                    "approved_key": prior, "current_key": approved_at,
                    "command": key.describe()}
        if queue is None or on_request is None:
            return {"ok": False, "code": "approval_required", "approved": False,
                    "error": "no approval and no out-of-band surface to ask on",
                    "command": key.describe()}
        request_id = "req-%d-%s" % (int(time.time() * 1000), approved_at)
        payload = dict(request_meta or {})
        payload.update({"command": key.describe(), "why": payload.get("why") or "",
                        "run_id": run_id})
        queue.request(request_id, payload)
        on_request(request_id, payload)
        # The wait is bounded by the RUN, not only by the queue TTL. Without this a run with a
        # 300 s wall budget waited the default 900 s inside a tool call, where no turn cap,
        # wall check or cancellation could reach it - the pane showed "running" for minutes
        # and the cause was invisible.
        decision, detail_rec = queue.poll(request_id, timeout_s=approval_timeout_s,
                                          should_stop=should_stop)
        if decision in ("approval_timeout", "cancelled"):
            return {"ok": False, "code": decision, "approved": False,
                    "request_id": request_id, "command": key.describe(),
                    "error": "no answer; the command was not run"}
        if decision == "deny":
            return {"ok": False, "code": "denied_by_owner", "approved": False,
                    "request_id": request_id, "command": key.describe()}
        approval.grant(approved_at, decision, run_id, key.components())
        scope = decision
    # TOCTOU: the key must be the SAME key we approved a moment ago.
    now = key.digest()
    if now != approved_at:
        return {"ok": False, "code": "approval_stale", "approved": False,
                "error": "the command changed after approval (script or cwd changed)",
                "approved_key": approved_at, "current_key": now,
                "command": key.describe()}
    with sandbox.JobSandbox(wall_seconds=timeout_s, max_processes=1,
                            kill_on_close=True) as job:
        started = time.time()
        try:
            proc = subprocess.Popen(argv, cwd=cwd, shell=False,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    text=False, creationflags=0x08000000)
            job.assign(proc.pid)
            out, err = proc.communicate(timeout=timeout_s)
            timed_out = False
        except subprocess.TimeoutExpired:
            job.terminate()
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:
                out, err = b"", b""
            timed_out = True
        except FileNotFoundError as e:
            return {"ok": False, "code": "not_found", "approved": True,
                    "error": str(e), "command": key.describe()}
        except OSError as e:
            return {"ok": False, "code": "exec_error", "approved": True,
                    "error": str(e), "command": key.describe()}
    o = _cap_output((out or b"").decode("utf-8", "replace"))
    e = _cap_output((err or b"").decode("utf-8", "replace"))
    return {"ok": (not timed_out) and proc.returncode == 0, "approved": True,
            "scope": scope, "exit_code": proc.returncode, "timed_out": timed_out,
            "elapsed_s": round(time.time() - started, 3),
            "stdout": o["text"], "stderr": e["text"],
            "truncated": bool(o["truncated"] or e["truncated"]),
            "bytes_dropped": o["bytes_dropped"] + e["bytes_dropped"],
            "command": key.describe(),
            "code": "timeout" if timed_out else ("exit_nonzero" if proc.returncode else "")}


# ---- shell tool ----

# The gate, per Chloe's build ruling 2: "neither source nor copy - make it runtime-resolved.
# Packaging rewrites nothing, the dev sets CHLOE_SHELL=1, and the shipped file is
# byte-identical to the tested file."
#
# SHELL_ENABLED_DEFAULT is the DISTRIBUTABLE default and is always False. A bundle ships with
# command execution off; the owner's dev run turns it on for that process only.
#
# SHELL_ENABLED_AT_BUILD is retained as the resolved value so every existing reader keeps one
# name to look at - but it is now DERIVED, never hand-edited. A hand-edited constant is how
# the first bundle shipped with keys in it: a step someone forgets.
SHELL_ENABLED_DEFAULT = False


def _env_flag(name, default=False):
    """True only for an explicit affirmative. Absent, empty, '0' and 'false' all mean False,
    because a typo must not silently enable command execution."""
    v = (os.environ.get(name) or "").strip().lower()
    if not v:
        return bool(default)
    return v in ("1", "true", "yes", "on")


SHELL_ENABLED_AT_BUILD = _env_flag("CHLOE_SHELL", SHELL_ENABLED_DEFAULT)


def shell_mode():
    """The mode, for the startup banner and the Admin panel. A gate whose state is inferred
    is a gate nobody can trust - it must be PRINTED."""
    return {"enabled": bool(SHELL_ENABLED_AT_BUILD),
            "mode": "on" if SHELL_ENABLED_AT_BUILD else "off",
            "note": ("shell execution is available to agents only through the approval gate"
                     if SHELL_ENABLED_AT_BUILD else
                     "shell execution is compiled off; no agent can run a command")}


def make_shell_tool(approval_registry, queue, run_id, cwd_root, timeout_s=60.0,
                    on_request=None, approval_timeout_s=None, should_stop=None):
    """The `sandbox_exec` implementation.

    The agent supplies argv as a LIST, never a shell string: pipelines, redirection and
    chaining are inexpressible, which is what makes the approval key mean what it says.
    Every call goes through run_approved_command, so precheck, approval, TOCTOU and the
    output cap apply even if a future caller forgets one.
    """

    def run(args, ctx):
        if not SHELL_ENABLED_AT_BUILD:
            return {"error": "shell execution is compiled off in this build",
                    "code": "shell_disabled"}
        argv = (args or {}).get("argv")
        if isinstance(argv, str):
            # A soft error inside an ok result already fooled the verifier once. A refusal
            # is raised, so the dispatcher records status=error with a code.
            raise ValueError("argv must be a list of strings; a shell string is refused "
                             "because exec runs without a shell")
        cwd = str((args or {}).get("cwd") or cwd_root or "")
        root = (ctx or {}).get("root") or cwd_root
        return run_approved_command(argv, cwd, root, approval_registry, run_id,
                                    timeout_s=float((args or {}).get("timeout_s") or timeout_s),
                                    queue=queue, on_request=on_request,
                                    approval_timeout_s=approval_timeout_s,
                                    should_stop=should_stop,
                                    request_meta={"why": (args or {}).get("why") or ""})

    return run


def register_shell_tool(registry, approval_registry, queue, run_id, cwd_root,
                        on_request=None, approval_timeout_s=None, should_stop=None):
    """Attach the shell tool behind every gate that exists for it."""
    spec = registry.register(ToolSpec(
        "sandbox_exec", TIER_SHELL,
        "Run a command (argv list, no shell) inside the declared root, after owner approval.",
        {"argv": "list of strings; no pipes/redirection/chaining",
         "cwd": "working directory, inside the root",
         "why": "one line for the owner explaining what this needs to do",
         "timeout_s": "optional wall cap"},
        make_shell_tool(approval_registry, queue, run_id, cwd_root, on_request=on_request,
                        approval_timeout_s=approval_timeout_s, should_stop=should_stop),
        agent_visible=bool(SHELL_ENABLED_AT_BUILD)))
    return spec


MAX_OUT_BYTES = 64 * 1024
MAX_OUT_LINES = 2000


def _cap_output(text, max_bytes=MAX_OUT_BYTES, max_lines=MAX_OUT_LINES):
    """Cap output and RECORD what was dropped (Chloe's refusal (d)).

    A model reasoning over a partial output believing it is whole produces a silent wrong
    answer, which is worse than an error - so truncation is explicit in the result AND in the
    text the model sees.
    """
    raw = text or ""
    orig_bytes = len(raw.encode("utf-8", "replace"))
    lines = raw.splitlines()
    truncated = False
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    out = "\n".join(lines)
    if len(out.encode("utf-8", "replace")) > max_bytes:
        out = out.encode("utf-8", "replace")[:max_bytes].decode("utf-8", "replace")
        truncated = True
    if truncated:
        dropped = max(0, orig_bytes - len(out.encode("utf-8", "replace")))
        out += ("\n[OUTPUT TRUNCATED by chloe-agent: %d of %d bytes shown, %d dropped]"
                % (len(out.encode("utf-8")), orig_bytes, dropped))
    return {"text": out, "truncated": truncated, "bytes": orig_bytes,
            "bytes_dropped": max(0, orig_bytes - len(out.encode("utf-8", "replace")))
            if truncated else 0}


def precheck_command(argv, root, allow_absolute=False):
    """Everything that can be judged before approval: returns (ok, code, detail)."""
    if not argv:
        return False, "bad_args", "no argv given"
    if not isinstance(argv, list):
        return False, "bad_args", "argv must be a list of strings, not a shell string"
    for a in argv:
        if not isinstance(a, str):
            return False, "bad_args", "every argv element must be a string"
        if has_shell_meta(a):
            return False, "shell_meta", ("argument contains a shell metacharacter "
                                         "(%r); exec runs without a shell, so pipes, "
                                         "redirection and chaining are not available" % a)
    if root:
        base = Path(root).resolve()
        for a in argv[1:]:
            cand = Path(a)
            if not cand.is_absolute():
                continue
            try:
                cand.resolve().relative_to(base)
            except ValueError:
                return False, "outside_root", ("absolute path outside the declared root: %s" % a)
            except OSError:
                return False, "outside_root", ("path could not be resolved: %s" % a)
    return True, "", ""


# Shell metacharacters. Through a shell, argv is a DESCRIPTION of a command, not the command
# (`git status; rm -rf .` is one element to a shell, two to exec), so a command containing any
# of these is never pre-approvable - and we never execute through a shell to begin with.
_SHELL_META = (";", "&", "|", ">", "<", "$", "`", "\n", "\r", "&&", "||", "%")


def has_shell_meta(value):
    s = str(value or "")
    return any(m in s for m in _SHELL_META)


class ApprovalKey:
    """What an approval actually covers: the command PLUS the state that changes its meaning.

    Chloe's ruling: `(argv[], cwd_abs, env_subset_hash, script_hash)`. argv alone is not the
    command - `git status` in the repo root and in `C:\\Windows` are different acts - and for a
    known interpreter the SCRIPT is part of what is being approved, which is how
    "execute-what-you-review" is made true rather than aspirational.
    """

    # argv[0] basenames we treat as interpreters, so the script they run joins the key.
    INTERPRETERS = ("python", "python3", "py", "node", "powershell", "pwsh", "bash",
                    "sh", "ruby", "perl")

    def __init__(self, argv, cwd, env_subset=None, script=None):
        self.argv = [str(a) for a in (argv or [])]
        self.cwd = str(cwd or "")
        self.env_subset = dict(env_subset or {})
        self.script = str(script or "")

    def script_path(self):
        """The script an interpreter is being asked to run, if this is an interpreter call."""
        if not self.argv:
            return ""
        base = Path(self.argv[0]).name.lower()
        base = base[:-4] if base.endswith(".exe") else base
        if base not in self.INTERPRETERS:
            return ""
        # first non-flag argument is the script for all of these
        for arg in self.argv[1:]:
            if not arg.startswith("-"):
                return arg
        return ""

    def script_hash(self):
        """Content hash of what the interpreter will execute, re-computed at execution time.

        For `python -c "<code>"` there is no file: the code STRING is the script, and hashing
        nothing would let two different payloads share a key (the exact window Chloe named
        when I proposed blocking interpreters). Inline code is therefore hashed as content.
        """
        rel = self.script_path() or self.script
        if not rel:
            return None
        # inline code: the interpreter got the program as an argument, not a file
        if self.inline_flag() and self.argv:
            try:
                idx = self.argv.index(self.inline_flag())
            except ValueError:
                idx = -1
            if 0 <= idx < len(self.argv) - 1:
                return hashlib.sha256(self.argv[idx + 1].encode("utf-8")).hexdigest()[:16]
        p = Path(rel)
        if not p.is_absolute():
            p = Path(self.cwd) / rel
        try:
            if not p.is_file():
                return None
            return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except OSError:
            return None

    def inline_flag(self):
        """'-c' for the interpreters that take code as an argument, else ''."""
        base = Path(self.argv[0]).name.lower() if self.argv else ""
        base = base[:-4] if base.endswith(".exe") else base
        return "-c" if base in ("python", "python3", "py", "node", "ruby", "perl",
                                "bash", "sh", "powershell", "pwsh") else ""

    def digest(self):
        values = {"argv": self.argv, "cwd": self.cwd,
                  "env": sorted(self.env_subset.items()),
                  "script": self.script_hash()}
        canon = json.dumps(values, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("ascii")).hexdigest()[:16]

    def components(self):
        """The parts of the key a stale check compares, WITHOUT the script hash."""
        return {"argv": list(self.argv), "cwd": self.cwd,
                "env": sorted(self.env_subset.items())}

    def describe(self):
        return {"argv": self.argv, "cwd": self.cwd, "script": self.script_path() or None,
                "script_hash": self.script_hash(), "key": self.digest()}


class ApprovalRegistry:
    """Which keys are approved, and at what scope. Two stores, as Hermes keeps them.

    `session` is keyed to the RUN (Chloe's ruling 3): it dies with the run and appears in the
    audit trail. `always` is the durable store, listed and revocable in the Admin panel. The
    gap between them is deliberate - a conversation-scoped grant would be a store nobody
    revokes.
    """

    def __init__(self, always_path=None):
        self.always_path = Path(always_path) if always_path else None
        self._always = {}           # key -> components (argv/cwd/env) for stale detection
        self._session = {}          # run_id -> {key: components}
        self._lock = threading.Lock()
        # Never pre-approvable, whatever the stores say (Chloe + Hermes' incomplete-scan rule).
        self.never_preapprovable = set()
        if self.always_path and self.always_path.is_file():
            try:
                data = json.loads(self.always_path.read_text(encoding="utf-8"))
                keys = data.get("keys") or []
                self._always = ({k: {"argv": [], "cwd": "", "env": []} for k in keys}
                                if keys and isinstance(keys[0], str) else dict(keys))
            except (OSError, ValueError):
                self._always = {}

    def _save_always(self):
        if not self.always_path:
            return
        self.always_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.always_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._always, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.always_path)

    def grant(self, key, scope, run_id, components=None):
        """Grant an approval. `components` is REQUIRED for a key that carries a script hash:
        without it, a later rewrite cannot be distinguished from a first-time request, and
        the approve-then-rewrite defence silently disappears. Fail loudly instead.
        """
        with self._lock:
            parts = dict(components or {})
            if not parts and key not in self._always and key not in self._session.get(run_id, {}):
                raise ValueError("grant() needs components (argv/cwd/env) for key %s, "
                                 "otherwise a stale key cannot be detected" % key)
            if scope == "always":
                self._always[key] = parts
                self._save_always()
            elif scope == "session":
                self._session.setdefault(run_id, {})[key] = parts

    def scope_of(self, key, run_id):
        """'always' | 'session' | None, read once so decision and label cannot disagree."""
        with self._lock:
            if key in self._always:
                return "always"
            if key in self._session.get(run_id, {}):
                return "session"
        return None

    def always_keys(self):
        with self._lock:
            return sorted(self._always)

    def revoke_always(self, key):
        with self._lock:
            self._always.pop(key, None)
            self._save_always()

    def end_run(self, run_id):
        with self._lock:
            self._session.pop(run_id, None)

    def any_prior_key(self, argv, cwd, env_subset, run_id):
        """Was a command with the SAME argv+cwd+env approved at some other script content?

        Used to tell "you approved this and it changed" from "nobody approved this". The
        script component is excluded on purpose: that is the part we expect to have moved.
        """
        probe = {"argv": [str(a) for a in (argv or [])], "cwd": str(cwd or ""),
                 "env": sorted((env_subset or {}).items())}
        if not probe["argv"]:
            return None
        with self._lock:
            candidates = dict(self._always)
            candidates.update(self._session.get(run_id, {}))
        for k, parts in candidates.items():
            if {kk: parts.get(kk) for kk in ("argv", "cwd", "env")} == probe:
                return k
        return None



# Chloe's ruling, step 1: "a prompt that lives only in the agent's transcript is unanswerable
# by construction". The queue is therefore a FILE, watched by the agent and written by an
# out-of-band surface (Admin panel, CLI, or a human editing the file). Nothing here keeps
# state in memory that a restart would lose.
APPROVAL_DECISIONS = ("once", "session", "always", "deny")


class ApprovalQueue:
    """Durable pending-approval queue: one JSON file per request, answerable from outside.
    Layout (all under `dir`, which the agent CANNOT write because it lives outside the root):
        pending/<id>.json   {id, argv, cwd, key, script_hash, why, created, expires_at}
        answers/<id>.json   {id, decision, scope, answered_at, answered_by}
    A decision is consumed once. A request past `expires_at` resolves to `approval_timeout`
    at the next poll - it is never silently allowed.
    """

    def __init__(self, dir_path, ttl_s=300.0):
        self.dir = Path(dir_path)
        self.pending_dir = self.dir / "pending"
        self.answers_dir = self.dir / "answers"
        self.pending_dir.mkdir(parents=True, exist_ok=True)
        self.answers_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_s = float(ttl_s)

    def request(self, request_id, payload):
        rec = dict(payload)
        rec.update({"id": request_id, "created": time.time(),
                    "expires_at": time.time() + self.ttl_s})
        tmp = self.pending_dir / (request_id + ".tmp")
        final = self.pending_dir / (request_id + ".json")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, final)
        return rec

    def list_pending(self):
        out = []
        for p in sorted(self.pending_dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
        return out

    def answer(self, request_id, decision, answered_by="owner", scope=None):
        """Record a decision from OUTSIDE the agent. Validates the vocabulary."""
        if decision not in APPROVAL_DECISIONS:
            raise ValueError("unknown decision %r (allowed: %s)"
                             % (decision, ", ".join(APPROVAL_DECISIONS)))
        rec = {"id": request_id, "decision": decision, "scope": scope or decision,
               "answered_at": time.time(), "answered_by": str(answered_by)}
        tmp = self.answers_dir / (request_id + ".tmp")
        final = self.answers_dir / (request_id + ".json")
        tmp.write_text(json.dumps(rec, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, final)
        p = self.pending_dir / (request_id + ".json")
        try:
            p.unlink()
        except OSError:
            pass
        return rec

    def poll(self, request_id, timeout_s=None, should_stop=None, poll_s=0.25):
        """Block until answered or expired. Returns (decision, detail).

        decision is one of APPROVAL_DECISIONS or "approval_timeout". A timeout is a typed
        outcome, never a default-allow: that is the difference between a parked run and a
        silent privilege grant.
        """
        deadline = time.time() + (self.ttl_s if timeout_s is None else float(timeout_s))
        answer_path = self.answers_dir / (request_id + ".json")
        pending_path = self.pending_dir / (request_id + ".json")
        while True:
            if answer_path.is_file():
                try:
                    rec = json.loads(answer_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    time.sleep(poll_s)
                    continue
                try:
                    answer_path.unlink()
                except OSError:
                    pass
                return rec.get("decision"), rec
            if should_stop is not None and should_stop():
                return "cancelled", {"id": request_id, "decision": "cancelled"}
            if time.time() > deadline:
                try:
                    pending_path.unlink()
                except OSError:
                    pass
                return "approval_timeout", {"id": request_id, "expired_at": time.time()}
            time.sleep(poll_s)


CHECKPOINT_KEEP_RUNS = 20
CHECKPOINT_MAX_BYTES = 256 * 1024 * 1024     # total (manifest + plain-copy blobs), oldest first


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_state(target):
    """(exists, sha256, bytes, err) for a checkpoint target, never raising (c-289 dedupe).

    err is None, or the OSError from reading an existing file. Two consumers, two policies:
    checkpoint_detail ignores it; restore_checkpoint records `unreadable` and skips the file.
    """
    exists = target.is_file()
    if not exists:
        return False, None, 0, None
    try:
        return True, _sha256_file(target), target.stat().st_size, None
    except OSError as e:
        return True, None, 0, e


class WriteSnapshot:
    """Pre-write copies of every file an agent touches, so a run can be reverted. (c-228)

    c-228 rulings: WIRED into ctx["snapshot"] (it had 0 call sites while the record claimed
    write_isolation="direct+snapshot"); per-RUN plain copies (no content addressing: tool names
    are not recorded in the usage log, so no dedupe ratio >= 1.3x can be claimed); every write is
    a touch {turn, sha256, existed}.

    Restore scope is the ORIGINAL pre-first-write state (revert-to-original / run start only).
    The touch log is a per-turn AUDIT view (which turn wrote what hash) — intermediate bytes are
    not stored, so per-turn restore is a named deferral, not a hidden capability (c-229 item 1).
    """

    def __init__(self, root, store_dir=None):
        self.root = Path(root)
        self.dir = Path(store_dir) if store_dir else (self.root / ".chloe-agent-snapshots")
        self.files = {}          # rel path -> {existed, sha256, bytes, backup, touches}

    def capture(self, rel, target, turn=None):
        """Record one pre-write state. Every call is a touch; the first one stores the backup."""
        key = str(rel).replace("\\", "/")
        target = Path(target)
        existed = target.is_file()
        try:
            sha = _sha256_file(target) if existed else None
            size = target.stat().st_size if existed else 0
        except OSError:
            return
        info = self.files.get(key)
        if info is None:
            backup_rel = None
            if existed:
                try:
                    self.dir.mkdir(parents=True, exist_ok=True)
                    safe = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
                    backup = self.dir / "backups" / (safe + ".orig")
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    backup.write_bytes(target.read_bytes())
                    backup_rel = "backups/" + backup.name
                except OSError:
                    return
            info = {"existed": existed, "sha256": sha, "bytes": size,
                    "backup": backup_rel, "touches": []}
            self.files[key] = info
        info["touches"].append({"turn": turn, "sha256": sha, "existed": existed})

    def manifest(self):
        total = sum(int(i.get("bytes") or 0) for i in self.files.values() if i.get("backup"))
        return {"version": 1, "root": str(self.root), "files": dict(self.files),
                "count": len(self.files), "total_bytes": total,
                "restore_scope": "original", "per_turn_restore": False,
                "touches_note": ("audit view only: {turn, sha256, existed} per write; "
                                 "intermediate bytes are not stored")}

    def revert(self):
        """Undo every captured write (force). Drift-aware restore-by-manifest lives in
        restore_checkpoint(); this is the direct in-process form."""
        done, failed = [], []
        for rel, info in self.files.items():
            target = self.root / rel
            try:
                if info["existed"]:
                    target.write_bytes((self.dir / info["backup"]).read_bytes())
                    done.append(rel)
                else:
                    if target.is_file():
                        target.unlink()
                    done.append(rel)
            except OSError as e:
                failed.append({"path": rel, "error": str(e)})
        return {"restored": done, "failed": failed, "ok": not failed}


def checkpoints_dir(agent_state_dir) -> Path:
    """Checkpoint store: <agent_state_dir>/checkpoints (outside every declarable root)."""
    return Path(agent_state_dir) / "checkpoints"


def any_run_active(runs) -> bool:
    """True when any agent run is still running — restore refuses with code `busy`."""
    return any((v or {}).get("state") == "running" for v in (runs or {}).values())


_ckpt_root = checkpoints_dir


def _safe_ckpt_id(ckpt_id) -> str:
    s = str(ckpt_id or "").strip()
    if not s or s in (".", "..") or any(ch in s for ch in "/\\:") or ".." in s:
        raise ValueError("bad checkpoint id")
    return s


def save_checkpoint(agent_state_dir, run_id, snapshot, meta=None):
    """Write <state>/checkpoints/<run_id>/manifest.json (atomic). Returns (dir, manifest)."""
    rid = _safe_ckpt_id(run_id)
    d = _ckpt_root(agent_state_dir) / rid
    d.mkdir(parents=True, exist_ok=True)
    man = snapshot.manifest()
    man["run_id"] = rid
    man["created_at"] = time.time()
    if meta:
        for k, v in meta.items():
            if k not in man:
                man[k] = v
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, d / "manifest.json")
    return d, man


def load_checkpoint(agent_state_dir, ckpt_id):
    try:
        rid = _safe_ckpt_id(ckpt_id)
    except ValueError:
        return None
    p = _ckpt_root(agent_state_dir) / rid / "manifest.json"
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def list_checkpoints(agent_state_dir):
    root = _ckpt_root(agent_state_dir)
    out = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        man_p = d / "manifest.json"
        if not d.is_dir() or not man_p.is_file():
            continue
        try:
            man = json.loads(man_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        blob_bytes = 0
        bdir = d / "backups"
        if bdir.is_dir():
            blob_bytes = sum(f.stat().st_size for f in bdir.iterdir() if f.is_file())
        out.append({"id": man.get("run_id") or d.name,
                    "created_at": man.get("created_at"),
                    "root": man.get("root"),
                    "files": man.get("count", len(man.get("files") or {})),
                    "touches": sum(len(i.get("touches") or [])
                                   for i in (man.get("files") or {}).values()),
                    "blob_bytes": blob_bytes,
                    "manifest_bytes": man_p.stat().st_size,
                    "total_bytes": blob_bytes + man_p.stat().st_size})
    out.sort(key=lambda c: (c.get("created_at") or 0), reverse=True)
    return out


def checkpoint_detail(agent_state_dir, ckpt_id):
    try:
        rid = _safe_ckpt_id(ckpt_id)
    except ValueError:
        return None
    d = _ckpt_root(agent_state_dir) / rid
    man = load_checkpoint(agent_state_dir, rid)
    if man is None:
        return None
    root = str(man.get("root") or "")
    rows = []
    for rel, info in sorted((man.get("files") or {}).items()):
        try:
            target = resolve_hard(root, rel)
        except Exception as e:  # ScopeEscape / ContainmentViolation / OSError
            rows.append({"path": rel, "status": "unsafe", "error": str(e)[:120],
                         "manifest": {"existed": info.get("existed"),
                                      "sha256": info.get("sha256"), "bytes": info.get("bytes")},
                         "touches": info.get("touches") or []})
            continue
        if target.is_dir():
            rows.append({"path": rel, "status": "type_conflict", "diff": None,
                         "manifest": {"existed": bool(info.get("existed")),
                                      "sha256": info.get("sha256"), "bytes": info.get("bytes")},
                         "current": {"existed": False, "is_dir": True, "sha256": None,
                                     "bytes": 0},
                         "touches": info.get("touches") or []})
            continue
        cur_exists, cur_sha, cur_bytes, _err = _file_state(target)
        if info.get("existed"):
            status = "unchanged" if cur_exists and cur_sha == info.get("sha256") else "drift"
        else:
            status = "unchanged" if not cur_exists else "drift"
        diff = None
        if status == "drift" and info.get("existed") and cur_exists and info.get("backup"):
            try:
                old = (d / info["backup"]).read_text(encoding="utf-8", errors="replace")
                new = target.read_text(encoding="utf-8", errors="replace")
                if len(old) <= 200000 and len(new) <= 200000:
                    diff = _make_diff(old, new, rel)
            except OSError:
                diff = None
        rows.append({"path": rel, "status": status, "diff": diff,
                     "manifest": {"existed": bool(info.get("existed")),
                                  "sha256": info.get("sha256"), "bytes": info.get("bytes")},
                     "current": {"existed": cur_exists, "sha256": cur_sha, "bytes": cur_bytes},
                     "touches": info.get("touches") or []})
    return {"id": rid, "created_at": man.get("created_at"), "root": man.get("root"),
            "files": rows, "count": len(rows)}


def restore_checkpoint(agent_state_dir, ckpt_id, files=None, force=False):
    """Restore a checkpoint's files into its recorded root. Typed outcomes, never silent.

    Per file: clean -> `unchanged` and NOT rewritten; changed -> typed `drift` {current_sha,
    manifest_sha, byte_delta} and skipped unless force=True (force applies PER FILE).
    `existed: false` follows the same drift rule (deleting a changed new file is destructive
    without force). A directory where a file belongs -> `type_conflict`; missing blob -> failed.
    """
    try:
        rid = _safe_ckpt_id(ckpt_id)
    except ValueError:
        return {"ok": False, "code": "bad_id"}
    d = _ckpt_root(agent_state_dir) / rid
    man = load_checkpoint(agent_state_dir, rid)
    if man is None:
        return {"ok": False, "code": "no_checkpoint", "id": rid}
    root = man.get("root")
    if not root or not Path(root).is_dir():
        return {"ok": False, "code": "root_missing", "id": rid, "root": root}
    wanted = None
    if files is not None:
        wanted = {str(f).replace("\\", "/") for f in files}
    res = {"ok": True, "id": rid, "root": root, "force": bool(force),
           "restored": [], "deleted": [], "unchanged": [], "drifted": [],
           "type_conflicts": [], "failed": []}
    for rel, info in sorted((man.get("files") or {}).items()):
        if wanted is not None and rel not in wanted:
            continue
        try:
            target = resolve_hard(root, rel)
        except Exception as e:
            res["failed"].append({"path": rel, "code": type(e).__name__, "error": str(e)[:160]})
            continue
        if target.is_dir():
            res["type_conflicts"].append({"path": rel, "reason": "path is a directory"})
            continue
        cur_exists, cur_sha, cur_bytes, _err = _file_state(target)
        if _err is not None:
            res["failed"].append({"path": rel, "code": "unreadable", "error": str(_err)[:160]})
            continue
        if info.get("existed"):
            if cur_exists and cur_sha == info.get("sha256"):
                res["unchanged"].append(rel)
                continue
            if not force:
                res["drifted"].append({
                    "path": rel, "current_sha": cur_sha, "manifest_sha": info.get("sha256"),
                    "byte_delta": cur_bytes - int(info.get("bytes") or 0)})
                continue
            backup = d / str(info.get("backup") or "")
            if not info.get("backup") or not backup.is_file():
                res["failed"].append({"path": rel, "code": "missing_blob"})
                continue
            try:
                tmp = target.with_name(target.name + ".restoretmp")
                tmp.write_bytes(backup.read_bytes())
                os.replace(tmp, target)
                res["restored"].append(rel)
            except OSError as e:
                res["failed"].append({"path": rel, "code": "write_failed", "error": str(e)[:160]})
        else:
            if not cur_exists:
                res["unchanged"].append(rel)
                continue
            if not force:
                res["drifted"].append({
                    "path": rel, "current_sha": cur_sha, "manifest_sha": None,
                    "byte_delta": cur_bytes})
                continue
            try:
                target.unlink()
                res["deleted"].append(rel)
            except OSError as e:
                res["failed"].append({"path": rel, "code": "delete_failed", "error": str(e)[:160]})
    res["ok"] = not (res["failed"] or res["type_conflicts"] or res["drifted"])
    if res["type_conflicts"]:
        res["code"] = "type_conflict"
    elif res["failed"]:
        res["code"] = "failed"
    elif res["drifted"]:
        res["code"] = "drift"
    return res


def _dir_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def prune_checkpoints(agent_state_dir, keep_runs=CHECKPOINT_KEEP_RUNS,
                      max_bytes=CHECKPOINT_MAX_BYTES, dry_run=False, protect_ids=()):
    """Two-phase prune: select survivor manifests newest-first within keep_runs and max_bytes,
    then remove the rest (manifest + plain-copy blobs together). Manifest and blob bytes are
    reported SEPARATELY. dry_run deletes nothing. protect_ids (running/parked) are never pruned.
    Orphan dirs (no manifest.json, e.g. a crashed run) are reclaimed too and reported separately."""
    items = list_checkpoints(agent_state_dir)     # newest first
    protect = {str(x) for x in (protect_ids or ())}
    kept, pruned = [], []
    m_bytes = b_bytes = 0
    root = _ckpt_root(agent_state_dir)
    have_manifest = {it["id"] for it in items}
    orphans = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and d.name not in have_manifest:
                orphans.append({"id": d.name, "bytes": _dir_bytes(d)})
    orphan_bytes = sum(int(o["bytes"]) for o in orphans)
    if orphans and not dry_run:
        for o in orphans:
            shutil.rmtree(root / o["id"], ignore_errors=True)
    for it in items:
        size = int(it.get("total_bytes") or 0)
        keep = (it["id"] in protect
                or (len(kept) < int(keep_runs)
                    and (m_bytes + b_bytes + size) <= int(max_bytes)))
        if keep:
            kept.append(it["id"])
            m_bytes += int(it.get("manifest_bytes") or 0)
            b_bytes += int(it.get("blob_bytes") or 0)
        else:
            pruned.append(it)
    freed_m = sum(int(x.get("manifest_bytes") or 0) for x in pruned)
    freed_b = sum(int(x.get("blob_bytes") or 0) for x in pruned)
    if not dry_run:
        root = _ckpt_root(agent_state_dir)
        for x in pruned:
            try:
                shutil.rmtree(root / x["id"], ignore_errors=True)
            except OSError:
                pass
    return {"ok": True, "dry_run": bool(dry_run), "keep_runs": int(keep_runs),
            "max_bytes": int(max_bytes), "kept": kept, "pruned": [x["id"] for x in pruned],
            "manifest_bytes": m_bytes, "blob_bytes": b_bytes,
            "manifest_bytes_freed": freed_m, "blob_bytes_freed": freed_b,
            "orphans": [o["id"] for o in orphans], "orphan_bytes_freed": orphan_bytes}


def policy_record(root, grant_tier, registry, depth=0, rules=None,
                  snapshot=None, egress=False):
    """The RESOLVED capability set for a run, values first plus one hash (Chloe's ruling 4).

    Two needs get conflated by a fingerprint: equality ("same bounds?") wants a hash, reading
    ("what were the bounds?") wants the values. Both are recorded, and the hash never stands
    for the values - the same rule as never letting one cache stand for another.

    Canonicalisation is pinned (sorted keys, explicit encoding) so the hash is stable across
    processes; an unpinned serialisation drifts and silently stops grouping runs.

    c-228: write_isolation is DERIVED from the snapshot actually attached (not a literal).
    """
    write_isolation = "direct+snapshot" if snapshot is not None else "direct"
    values = {
        "root": str(root),
        "grant": grant_tier,
        "tools": sorted(t["name"] for t in registry.describe(grant_tier)),
        "depth": int(depth),
        "rules_fingerprint": rules.fingerprint() if rules is not None else None,
        "rules": rules.public() if rules is not None else [],
        "protected_table": protected_table_hash(),
        "write_isolation": write_isolation,
        "provider_egress": bool(egress),
    }
    canon = json.dumps(values, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return {"values": values,
            "fingerprint": hashlib.sha256(canon.encode("ascii")).hexdigest()[:12]}


# House rules: what an owner can say about an agent. Two kinds, and the distinction is the
# whole point:
#   ADVISORY rules ("prefer small files") go in the prompt and are followed by the model.
#   ENFORCED rules are checked in CODE - on the args, before any tool runs - so a model that
#   ignores the prompt still cannot violate them. A rule that only exists in a prompt is a
#   wish; a rule with a checker is a boundary.
RULE_KINDS = ("advisory", "deny_path", "max_file_bytes", "no_write_ext", "deny_text")

RULE_TEMPLATES = {
    "deny_path": "Refuse any path matching {pattern}",
    "max_file_bytes": "Refuse writes larger than {bytes} bytes",
    "no_write_ext": "Never write files with these extensions: {exts}",
    "deny_text": "Refuse content containing {text}",
    "advisory": "Advisory only (prompt): {text}",
}


class RuleViolation(Exception):
    """An owner rule was broken. Terminal, like containment: the run stops."""

    def __init__(self, rule, detail):
        super().__init__("rule_violation: %s: %s" % (rule.get("id", "?"), detail))
        self.rule = rule
        self.detail = detail


class RuleSet:
    """Owner rules for one run, validated once and compiled once.

    Rules are data (a list of dicts) so they can live in settings, travel in an API body and
    be shown verbatim in the record. A malformed rule is refused at construction: a rule that
    silently fails to load is worse than no rule, because the owner believes it is active.
    """

    def __init__(self, rules=None):
        self.rules = []
        self.advisory = []
        problems = []
        for i, r in enumerate(rules or []):
            if not isinstance(r, dict):
                problems.append("rule %d is not an object" % i)
                continue
            kind = str(r.get("kind") or "").strip()
            if kind not in RULE_KINDS:
                problems.append("rule %d has unknown kind %r (known: %s)"
                                % (i, kind, ", ".join(RULE_KINDS)))
                continue
            rid = str(r.get("id") or ("rule-%d" % i))
            rule = dict(r, id=rid, kind=kind)
            if kind == "advisory":
                if not str(r.get("text") or "").strip():
                    problems.append("rule %s (advisory) needs text" % rid)
                    continue
                self.advisory.append(str(r["text"]).strip())
            elif kind == "deny_path":
                pat = str(r.get("pattern") or "").strip()
                if not pat:
                    problems.append("rule %s (deny_path) needs a pattern" % rid)
                    continue
                try:
                    rule["_re"] = re.compile(pat, re.IGNORECASE)
                except re.error as e:
                    problems.append("rule %s has an invalid pattern: %s" % (rid, e))
                    continue
            elif kind == "max_file_bytes":
                try:
                    rule["_limit"] = int(r.get("bytes"))
                except (TypeError, ValueError):
                    problems.append("rule %s (max_file_bytes) needs an integer bytes" % rid)
                    continue
            elif kind == "no_write_ext":
                exts = r.get("exts") or []
                if isinstance(exts, str):
                    exts = [exts]
                exts = [str(e).lower().lstrip(".") for e in exts if str(e).strip()]
                if not exts:
                    problems.append("rule %s (no_write_ext) needs exts" % rid)
                    continue
                rule["_exts"] = exts
            elif kind == "deny_text":
                txt = str(r.get("text") or "")
                if not txt:
                    problems.append("rule %s (deny_text) needs text" % rid)
                    continue
                rule["_text"] = txt.lower()
            self.rules.append(rule)
        self.problems = problems

    @property
    def ok(self):
        return not self.problems

    def fingerprint(self):
        """A stable id for the rule set, recorded so a run names the rules it ran under."""
        canon = json.dumps([{k: v for k, v in r.items() if not k.startswith("_")}
                            for r in self.rules], sort_keys=True)
        return hashlib.sha256(canon.encode()).hexdigest()[:12]

    def public(self):
        return [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.rules]

    def check(self, tool, args):
        """Raise RuleViolation if this call breaks an ENFORCED rule. Advisory rules do not
        appear here at all - they are prompt text, and pretending otherwise would be a lie."""
        path = str((args or {}).get("path") or "")
        flat = path.replace("\\", "/").lower()
        for r in self.rules:
            kind = r["kind"]
            if kind == "deny_path":
                if flat and r["_re"].search(flat):
                    raise RuleViolation(r, "path matches a denied pattern")
            elif kind == "max_file_bytes" and tool == "write_file":
                text = (args or {}).get("text")
                if isinstance(text, str) and len(text.encode("utf-8")) > r["_limit"]:
                    raise RuleViolation(r, "write is %d bytes, limit is %d"
                                        % (len(text.encode("utf-8")), r["_limit"]))
            elif kind == "no_write_ext" and tool == "write_file":
                ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
                if ext and ext in r["_exts"]:
                    raise RuleViolation(r, "writes to .%s are not allowed" % ext)
            elif kind == "deny_text":
                blob = json.dumps(args or {}, ensure_ascii=False).lower()
                if r["_text"] in blob:
                    raise RuleViolation(r, "call contains refused text")
        return True


# Protected patterns. These are refused EVEN INSIDE the declared root, so naming the repo as
# root is not a way to reach Chloe's own code or credential material. Matched against the
# path RELATIVE to the root, case-insensitively, after resolution.
# ONE table. Every protected target is an entry with a SCOPE and a REASON (Chloe's ruling 1):
# the scope because a flat name list cannot say that ".git" matches at any depth while
# "chloe.py" is only meaningful at the root; the reason because it is the part a reader in a
# year still needs. The regexes are GENERATED from this table - there is no second mechanism
# to keep in agreement, because two mechanisms agreeing is weaker than one mechanism.
PROTECTED = (
    # (name, scope, reason)
    (".git", "any_depth", "version-control metadata: rewriting it can alter history"),
    (".env", "any_depth", "environment file: usually holds credentials"),
    (".env.local", "any_depth", "environment file: usually holds credentials"),
    ("chloe.py", "root_only", "Chloe's own server source"),
    ("providers.py", "root_only", "provider/credential adapter source"),
    ("localmodels.py", "root_only", "model launcher source"),
    ("agents.py", "root_only", "the agent runtime's own rules and gates"),
    ("sandbox.py", "root_only", "the process sandbox"),
    ("chloe_api_key.txt", "root_only", "the server API key"),
    ("chloe_owner_token.txt", "root_only", "the owner authority token"),
    ("chloe_settings.json", "root_only", "server settings: policy an agent must not edit"),
    ("usage_log.jsonl", "root_only", "the usage ledger"),
    ("admin_audit.jsonl", "root_only", "the audit trail: an agent must not edit its own record"),
    ("chloe_transcript.jsonl", "root_only", "the conversation transcript"),
)

# Extension-based entries: any file with these extensions is protected at any depth.
PROTECTED_EXTS = (
    (".dpapi", "DPAPI-encrypted credential blob"),
    (".key", "key material"),
    (".pem", "key material"),
    (".pfx", "key material"),
    (".p12", "key material"),
)


def _compile_protected():
    """Generate the matcher from the table. Anchors, case, and scope all come from one place."""
    any_depth = []
    root_only = []
    for name, scope, _reason in PROTECTED:
        pat = re.escape(name)
        if scope == "any_depth":
            any_depth.append(pat)
        else:
            root_only.append(pat)
    parts = []
    if any_depth:
        parts.append(r"(^|[/\\])(%s)([/\\]|$)" % "|".join(any_depth))
    if root_only:
        parts.append(r"^(%s)([/\\]|$)" % "|".join(root_only))
    return re.compile("|".join(parts), re.IGNORECASE)


_PROTECTED_RE = _compile_protected()
_PROTECTED_EXT_RE = re.compile(r"(%s)$" % "|".join(re.escape(e) for e, _ in PROTECTED_EXTS),
                               re.IGNORECASE)


def protected_table_hash():
    """Which protection set was in force for a run (Chloe's ruling 4)."""
    canon = json.dumps({"names": [[n, s, why] for n, s, why in PROTECTED],
                        "exts": [[e, why] for e, why in PROTECTED_EXTS]}, sort_keys=True)
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


def _protected_reason(rel_low):
    """The reason for a match, so a refusal can say WHY rather than just 'no'."""
    for name, scope, reason in PROTECTED:
        n = name.lower()
        if scope == "any_depth":
            if f"/{n}" in "/" + rel_low or rel_low.startswith(n + "/") or rel_low == n:
                return reason
        else:
            if rel_low == n or rel_low.startswith(n + "/"):
                return reason
    for ext, reason in PROTECTED_EXTS:
        if rel_low.endswith(ext):
            return reason
    return ""


# Windows reserves these names for devices, with or without an extension, in any directory.
_WIN_DEVICE = r"(^|[\\/])(con|prn|aux|nul|com[0-9]|lpt[0-9])(\.|$|[\\/])"


class ContainmentViolation(Exception):
    """A boundary was crossed. TERMINAL: the run stops, it is not a retryable denial."""

    def __init__(self, code, detail, path=None):
        super().__init__("%s: %s" % (code, detail))
        self.code = code
        self.detail = detail
        self.path = path

    def as_dict(self):
        return {"code": self.code, "detail": self.detail, "path": self.path}


def _strip_windows_quirks(rel):
    """Refuse the names Windows would silently rewrite to a different file.

    A trailing dot or space is DROPPED by the filesystem, and '..' segments are collapsed:
    'notes.txt.' opens 'notes.txt', and 'a/.. /b' becomes 'a/b'. A prefix check sees none of
    that, so each form is refused rather than normalised - normalising would hide which name
    the caller meant, and 'refusing the odd form' is the safer rule.
    """
    s = str(rel)
    if s != s.strip():
        raise ContainmentViolation("path_quirks", "leading or trailing whitespace in path", s)
    # Percent-encoding is never legitimate: the filesystem does not decode it, so '%2e%2e'
    # is a literal filename here but a traversal for whatever decodes it next. Refusing any
    # %HH sequence closes that gap without guessing which filesystem acts on it.
    if re.search(r"%[0-9a-fA-F]{2}", s):
        raise ContainmentViolation("path_quirks",
                                   "percent-encoded path sequence refused (%s)" % s, s)
    parts = s.replace("\\", "/").split("/")
    for part in parts:
        if part in ("", "."):
            continue
        if part.rstrip(" .") != part:
            raise ContainmentViolation("path_quirks",
                                       "a path segment ends in a dot or space, which Windows "
                                       "silently strips (%r)" % part, s)
        if part.strip() == "..":
            raise ContainmentViolation("path_quirks",
                                       "a '..' segment with padding is not a real traversal", s)
    return s


def check_protected(rel):
    """Refuse protected targets even when they resolve inside the root.

    ONE mechanism (Chloe's ruling 1): the match and the reason both come from the table.
    The resolution-based checks in resolve_hard() are NOT duplicates of this - they catch
    symlinks and short names, which a name match cannot express - and Chloe asked that the
    two be named differently so nobody later "deduplicates" them into a hole.
    """
    rel = _strip_windows_quirks(str(rel))
    low = rel.replace("\\", "/").lower()
    if re.search(_WIN_DEVICE, low):
        raise ContainmentViolation("reserved_device", "Windows device name", rel)
    if _PROTECTED_RE.search(low) or _PROTECTED_EXT_RE.search(low):
        raise ContainmentViolation("protected_target", _protected_reason(low) or
                                   "protected target", rel)
    return rel


def resolve_hard(root, rel):
    """The ONLY path resolver tools may use: gate, denylist, then post-resolution re-check.

    Layered on purpose. A path can pass the containment check and still be a protected
    target, and a junction can pass pre-resolution and fail after. Both are refused here, so
    a tool cannot be written that forgets one of the layers.
    """
    base = Path(root).resolve()
    # Layer 0: refuse Windows-rewritten names BEFORE any resolution, because resolution is
    # exactly what erases the evidence ('notes.txt.' resolves cleanly to 'notes.txt').
    check_protected(str(rel))
    target = resolve_in_root(root, rel)          # layer 1: containment (raises ScopeEscape)
    try:
        r = target.relative_to(base)
    except ValueError:
        raise ContainmentViolation("scope_escape", "resolved outside the root", str(rel)) from None
    check_protected(str(r))                      # layer 2: denylist
    # layer 3: post-resolution re-check. Resolve ONE more time and re-verify, so a junction
    # created between the two calls cannot slip through.
    again = Path(target).resolve()
    try:
        again.relative_to(base)
    except ValueError:
        raise ContainmentViolation("scope_escape", "re-resolution left the root",
                                   str(rel)) from None
    return again


class SlotArbiter:
    """Decode-slot arbitration with CHAT PRIORITY (Chloe's integration ruling 3).

    The 3090 has one decode slot, so agents must queue among themselves while a chat turn
    can take the slot whenever it wants. Two rules, both testable:
      * chat never waits for an agent (it preempts by holding a chat lease);
      * an agent waits, and the time it waits is COUNTED as slot_wait_s, because otherwise
        its decode_tok_s reads as model slowness when it is really contention.
    The arbiter is intentionally tiny and self-contained: it knows nothing about models.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._chat_holders = 0
        self.active_agent = None
        self.agent_wait_total = 0.0
        self.chat_waited_for_agent = 0.0

    # -- chat side --
    @contextlib.contextmanager
    def chat(self):
        """A chat turn takes the slot. It never blocks on an agent (preemption by policy:
        an agent turn is short and bounded, so chat may interleave between agent turns)."""
        with self._lock:
            self._chat_holders += 1
        try:
            yield
        finally:
            with self._lock:
                self._chat_holders = max(0, self._chat_holders - 1)

    # -- agent side --
    @contextlib.contextmanager
    def agent_turn(self, poll_s=0.1, give_up_after=None, should_stop=None):
        """One agent TURN takes the slot. Waits while chat holds it, and records the wait."""
        t0 = time.time()
        waited = 0.0
        while True:
            with self._lock:
                if self._chat_holders == 0:
                    self.active_agent = "turn"
                    break
            if should_stop is not None and should_stop():
                raise AgentCancelled("agent cancelled while waiting for the decode slot")
            if give_up_after is not None and (time.time() - t0) > give_up_after:
                raise SlotTimeout("no decode slot within %.1fs" % give_up_after)
            time.sleep(poll_s)
            waited = time.time() - t0
        try:
            yield waited
        finally:
            with self._lock:
                self.active_agent = None
                self.agent_wait_total += (time.time() - t0) - waited
                self.agent_wait_total += waited


class AgentCancelled(Exception):
    pass


class SlotTimeout(Exception):
    pass


def slot_wait_report(arbiter):
    """Server-computed fields for the pane and the ledger (no UI-side arithmetic)."""
    with arbiter._lock:
        return {"chat_holders": arbiter._chat_holders,
                "agent_active": bool(arbiter.active_agent),
                "agent_wait_s": round(arbiter.agent_wait_total, 3),
                "state": ("waiting for decode slot" if arbiter._chat_holders
                          else ("agent decoding" if arbiter.active_agent else "idle"))}


def sandbox_statement(root, grant_tier, egress_enabled):
    """The contract shown to the user, generated from LIVE config (Chloe's ruling).

    Never a template default: a statement claiming read+write when the grant is read-only,
    or network: allowed when egress is off, would make the contract lie.
    """
    can_write = SCOPE_ORDER.get(grant_tier, 0) >= SCOPE_ORDER.get(TIER_WRITE, 9)
    return {
        "root": str(root),
        "filesystem": ("read+write under %s" % root) if can_write
                      else ("read-only under %s" % root),
        "network": ("provider egress is ON for this machine (the agent itself has no "
                    "network tool)") if egress_enabled
                   else "none (inherited from provider flag: off, and no network tool exists)",
        "processes": "one process, cannot fork (Job Object ActiveProcessLimit=1)",
        "not_enforced": ["filesystem_jail", "network_isolation"],
    }


def check_declared_root(configured_root, typed_root):
    """The typed path is the declaration; the configured root only prefills the field.

    Returns (canonical_root, problem). One concept, so there is no precedence to test.
    """
    raw = (typed_root or configured_root or "").strip()
    if not raw:
        return None, "no root declared"
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not p.is_absolute():
        return None, "the root must be an absolute path"
    try:
        canon = p.resolve()
    except OSError as e:
        return None, "cannot resolve root: %s" % e
    if not canon.is_dir():
        return None, "root is not a directory: %s" % canon
    return canon, ""


def _run_usage_row(run, statement, slot_wait_s, verified, build_id, usage_log):
    """One ledger row per RUN (Chloe's ruling). Children are keyed by run_id, not rows.

    last_prompt_reused is null on the run row on purpose - it is a per-turn field, and
    carrying it here would be one cache standing for another. slot_wait_s exists because the
    decode slot is shared: without it decode_tok_s reads as model speed when it is really
    contention. Every field is passed in: this module keeps no globals it does not own.
    """
    import time as _t
    prompt_total = 0
    decode_total = 0
    for r in getattr(run, "results", []):
        res = getattr(r, "result", None) or {}
        prompt_total += int(res.get("prompt_tokens") or 0)
        decode_total += int(res.get("output_tokens") or 0)
    row = {
        "t": round(_t.time(), 2),
        "kind": "agent_run",
        "run_id": run.agent_id,
        "stop_reason": run.stop_reason,
        "turns": run.turns,
        "shape_anomalies": getattr(run, "shape_anomalies", 0),
        "tool_calls": len(getattr(run, "calls", [])),
        "prompt_tokens": prompt_total or None,
        "output_tokens": decode_total or None,
        "reused": None,                 # per-turn field: null on the run row, by rule
        "last_prompt_reused": None,
        "cache_fields": "per-turn only; see child rows",
        "ttft_s": None,
        "decode_tok_s": None,
        "slot_wait_s": round(float(slot_wait_s or 0), 3),
        "total_s": round(run.elapsed_s, 3),
        "prompt_reused_per_turn": list(getattr(run, "prompt_reused", [])),
        "model_requested": run.model_requested,
        "model_used": run.model_used,
        "verified": bool(verified),
        "caller": "agent",
        "build_id": build_id,
        "sandbox": statement,
    }
    try:
        with open(usage_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass
    return row


def make_generate_fn(app, model_id, sampling=None, max_new=512, effort="off"):
    """Bind the running server's own model to the agent loop's `generate(prompt)` contract.

    The agent engine never talks to a model directly (Chloe's design: in-process
    orchestration, one decode slot). This adapter is the only seam: one prompt in, text +
    the record's own meta out. It refuses rather than inventing numbers - if the engine
    reports no `reused`, meta carries None and the agent record shows None.
    """

    def generate(prompt):
        state = {"text": ""}

        def on_token(ids):
            # on_token receives the list of generated token IDs, not text (the chat path
            # decodes the same way), so the agent sees exactly what the model produced.
            state["text"] = app.langs[model_id].decode(ids)

        def on_status(_s):
            pass

        out = app.generate(model_id, [{"role": "user", "content": prompt}],
                           sampling or {}, int(max_new), effort, on_token, on_status,
                           skip_transcript=True, caller="agent")
        text = state["text"] or ""
        stats = out.get("stats") or {}
        meta = {"reused": stats.get("reused"), "model_used": model_id,
                "finish": out.get("finish"), "prompt_tokens": stats.get("prompt_tokens"),
                "decode_tok_s": stats.get("decode_tok_s")}
        return text, meta

    return generate


# Where to send the user to fix routing, per provider. Verified live 2026-12-16:
#   /settings/preferences - account-level provider sort (OpenRouter's "default routing")
#   /settings/presets     - a named preset that pins model + provider include/exclude
#   the docs page         - the request-body `provider` object we would send
# Only links that answered 200 are listed; a provider with no known page gets none rather
# than a guessed URL.
PIN_LINKS = {
    "openrouter": {
        "preferences": "https://openrouter.ai/settings/preferences",
        "presets": "https://openrouter.ai/settings/presets",
        "docs": "https://openrouter.ai/docs/guides/routing/provider-selection",
    },
}


def pin_link(provider_id, model=None):
    """The specific page where a user pins model/provider routing. None if unknown."""
    pages = PIN_LINKS.get(str(provider_id or "").lower())
    if not pages:
        return None
    return {"href": pages["preferences"], "label": "Pin this model on OpenRouter",
            "alternatives": [{"href": pages["presets"], "label": "Create a preset that pins it"},
                             {"href": pages["docs"], "label": "Provider routing docs"}],
            "model": model}


# What a provider can tell us about who actually answered. Captured live from OpenRouter on
# 2026-12-16: the same model came back served by "StreamLake" on one call and "DeepInfra" on
# the next - silent routing changes are real, not hypothetical.
ROUTING_MATCH = "match"
ROUTING_SUBSTITUTED = "substituted"     # provider answered with a different model id
ROUTING_FALLBACK = "fallback"           # same model, different upstream provider
ROUTING_UNVERIFIED = "unverified"       # provider reported nothing we can compare


def check_routing(requested_model, reported_model, reported_provider,
                  expected_provider=None):
    """Did we get the model we asked for? Returns a typed routing verdict, never a hunch.

    The gap is named rather than hidden: if a provider returns our requested model id and a
    provider we did not pin, we can only say which upstream served it. A substitution that
    leaves both fields unchanged is UNDETECTABLE from the wire - no client can see it, and
    claiming otherwise would be the kind of unverified assertion this project avoids.
    """
    req = (requested_model or "").strip()
    got = (reported_model or "").strip()
    prov = (reported_provider or "").strip() or None
    if not req:
        return {"verdict": ROUTING_UNVERIFIED, "requested": None,
                "reported": got or None, "provider": prov,
                "reason": "no model was requested"}
    if not got:
        return {"verdict": ROUTING_UNVERIFIED, "requested": req, "reported": None,
                "provider": prov,
                "reason": "the provider did not report which model answered; "
                          "substitution cannot be ruled out"}
    if _model_key(got) != _model_key(req):
        return {"verdict": ROUTING_SUBSTITUTED, "requested": req, "reported": got,
                "provider": prov,
                "reason": "the provider answered with a different model than requested"}
    if expected_provider and prov and _model_key(prov) != _model_key(expected_provider):
        return {"verdict": ROUTING_FALLBACK, "requested": req, "reported": got,
                "provider": prov, "expected_provider": expected_provider,
                "reason": "same model, but served by %s instead of the pinned %s"
                          % (prov, expected_provider)}
    return {"verdict": ROUTING_MATCH, "requested": req, "reported": got, "provider": prov,
            "reason": "the provider answered with the requested model"}


def _model_key(name):
    """Normalise a model id for comparison: case, spaces, and a trailing :suffix routing
    tag (OpenRouter's ':fastest', ':provider' variants) are not model identity."""
    s = str(name or "").strip().lower()
    if ":" in s:
        head, _, tail = s.rpartition(":")
        if tail.isalnum() and " " not in tail:
            s = head
    return s.replace(" ", "")


def routing_alert(verdict, model_label=None, provider_id=None):
    """The user-facing alert, with ONE recommended solution. Returns None when clean.

    Chloe's rule applied to UI: say what happened, say what it means, offer one action
    that is the recommended fix, and never imply more certainty than the wire supports.
    `provider_id` adds the specific page where the fix is made (verified URL, not guessed).
    """
    v = (verdict or {}).get("verdict")
    if v in (ROUTING_MATCH,):
        return None
    label = model_label or (verdict or {}).get("requested") or "the selected model"
    link = pin_link(provider_id, (verdict or {}).get("requested"))
    if v == ROUTING_SUBSTITUTED:
        al = {
            "kind": "model_substituted", "severity": "warning",
            "title": "A different model answered",
            "detail": "You selected %s, but the provider answered with %s."
                      % (label, verdict.get("reported")),
            "recommendation": "Pin the provider for this model so routing cannot change "
                              "under you, then re-send the message.",
            "action": {"label": "Switch to a pinned provider", "kind": "pin_provider"},
            "undetectable": False,
        }
    elif v == ROUTING_FALLBACK:
        al = {
            "kind": "provider_fallback", "severity": "info",
            "title": "Same model, different provider",
            "detail": "%s was served by %s rather than the provider you pinned."
                      % (label, verdict.get("provider")),
            "recommendation": "Keep the pin if you need consistent behaviour: unpinned "
                              "models can move between providers between messages.",
            "action": {"label": "Keep pinned provider", "kind": "pin_provider"},
            "undetectable": False,
        }
    else:
        al = {
            "kind": "routing_unverified", "severity": "info",
            "title": "Cannot confirm which model answered",
            "detail": verdict.get("reason") or "the provider did not report routing.",
            "recommendation": "Use a provider that reports the served model, so a silent "
                              "switch is at least detectable.",
            "action": {"label": "Show provider report", "kind": "show_provider_fields"},
            "undetectable": True,
        }
    if link:
        al["link"] = link
    return al


def decode_native_tool_calls(message):
    """OpenAI/OpenRouter `tool_calls` -> the SAME ToolCall records the fence parser makes.

    Decoder, not a second execution path (Chloe's ruling). Shape captured live from
    OpenRouter on 2026-12-16 (verify/or_wire_shapes.json), not assumed:

        non-streamed  message.tool_calls = [{"index":0,"id":"call_...","type":"function",
                                             "function":{"name":"read_file",
                                                         "arguments":"{\\"path\\": ...}"}}]
        streamed      delta.tool_calls fragments that must be assembled BY INDEX; the name
                      arrives in the first fragment and the arguments in later ones.

    Anything that cannot be decoded into a complete {name, args-object} is a typed
    MalformedCall carrying the raw text - never a guess.
    """
    out = []
    for i, tc in enumerate(message or []):
        raw = json.dumps(tc, ensure_ascii=False)
        fn = (tc or {}).get("function") or {}
        name = fn.get("name")
        args_raw = fn.get("arguments")
        if not isinstance(name, str) or not name.strip():
            out.append(ToolCall(i, raw=raw, reason="missing_tool"))
            continue
        if args_raw is None or (isinstance(args_raw, str) and not args_raw.strip()):
            # a no-argument call: OpenRouter sends "" or omits it. An empty object is the
            # honest reading; a missing key with required params is caught at dispatch.
            args = {}
        elif isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except ValueError:
                out.append(ToolCall(i, raw=raw, reason="bad_json"))
                continue
        elif isinstance(args_raw, dict):
            args = args_raw          # some providers pre-parse it
        else:
            out.append(ToolCall(i, raw=raw, reason="missing_args"))
            continue
        if not isinstance(args, dict):
            out.append(ToolCall(i, raw=raw, reason="not_an_object"))
            continue
        call = ToolCall(i, tool=name.strip(), args=args, raw=raw)
        call.native_id = (tc or {}).get("id")      # kept for the follow-up tool message
        out.append(call)
    return out


class StreamToolAssembler:
    """Assemble streamed `delta.tool_calls` fragments into complete calls, BY INDEX.

    Measured shape (captured): fragment 1 carries index+id+type+function.name with
    arguments "", fragment 2 carries index+function.arguments, and finish_reason comes on a
    later chunk. A parser that reads only the last fragment sees empty arguments, so the
    accumulator is the contract, not an optimisation.
    """

    def __init__(self):
        self._parts = {}      # index -> {"id","name","args_text"}
        self.finish_reason = None

    def feed(self, delta):
        for tc in (delta or {}).get("tool_calls") or []:
            idx = tc.get("index")
            if idx is None:
                idx = 0
            slot = self._parts.setdefault(idx, {"id": None, "name": "", "args_text": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] = fn["name"]
            frag = fn.get("arguments")
            if isinstance(frag, str):
                slot["args_text"] += frag
            elif isinstance(frag, dict):
                slot["args_text"] = json.dumps(frag)

    def note_finish(self, reason):
        if reason:
            self.finish_reason = reason

    def calls(self):
        """Complete calls in index order. A call with no name yet is typed, not dropped."""
        out = []
        for i in sorted(self._parts):
            slot = self._parts[i]
            raw = json.dumps({"index": i, "id": slot["id"], "name": slot["name"],
                              "arguments": slot["args_text"]}, ensure_ascii=False)
            if not slot["name"]:
                out.append(ToolCall(i, raw=raw, reason="missing_tool"))
                continue
            text = (slot["args_text"] or "").strip()
            if not text:
                args = {}
            else:
                try:
                    args = json.loads(text)
                except ValueError:
                    out.append(ToolCall(i, raw=raw, reason="bad_json"))
                    continue
            if not isinstance(args, dict):
                out.append(ToolCall(i, raw=raw, reason="not_an_object"))
                continue
            call = ToolCall(i, tool=slot["name"].strip(), args=args, raw=raw)
            call.native_id = slot["id"]
            out.append(call)
        return out


def run_agents(agents, generate_for, registry, root=None, grant_tier=TIER_READ,
               max_workers=4, wall_budget_s=120.0, max_turns=6, **common):
    """Run several agents concurrently; collect results by SPAWN INDEX (Chloe's rule).

    Parallelism here is real only for the turn work around decode; the model itself may
    serialise, which is fine - the contract is about ORDER and COMPLETENESS, not speed.
    `results[i]` belongs to `agents[i]` no matter what order they finish in, and a child
    that raises or dies yields a typed record AT ITS INDEX, never a gap.
    """
    import threading
    results = [None] * len(agents)
    lock = threading.Lock()

    def one(i, spec):
        try:
            gen = generate_for(spec, i)
            run = run_agent(spec.get("id") or ("agent-%d" % i), gen,
                            spec.get("brief") or "", registry,
                            grant_tier=spec.get("grant", grant_tier), root=root,
                            max_turns=spec.get("max_turns", max_turns),
                            wall_budget_s=spec.get("wall_budget_s", wall_budget_s),
                            model_requested=spec.get("model_requested"),
                            model_used=spec.get("model_used"),
                            spawned_by=spec.get("spawned_by", "parent"),
                            depth=spec.get("depth", 0))
        except BaseException as e:                    # a dead child is a record, not a crash
            run = AgentRun(spec.get("id") or ("agent-%d" % i))
            run.stop_reason = "cancelled"
            run.error = "ChildDead: %s: %s" % (type(e).__name__, e)
        with lock:
            results[i] = run

    threads = []
    for i, spec in enumerate(agents):
        t = threading.Thread(target=one, args=(i, spec), daemon=True)
        threads.append(t)
        t.start()
        # bounded fan-out: never more than max_workers live at once
        while sum(1 for x in threads if x.is_alive()) >= max_workers:
            for x in threads:
                x.join(timeout=0.05)
    for t in threads:
        t.join()
    return results


def verify_claim(run, registry, root, claim, rederivable=True):
    """The PARENT re-derives a child's claim. A child's word is never evidence (Chloe).

    `claim` is the child's own report of what it did, e.g.
        {"tool": "write_file", "args": {"path": "x.py", "text": "..."}}
    Verification strategy per tool tier:
      * write: re-read the file and compare bytes to what the child said it wrote. If the
        parent deletes or alters the file first, this MUST fail - that is her test.
      * read/list/grep: re-run the same tool at the parent's own grant and compare the
        observable result. Re-checking a read with a read catches a fabricated file path
        or invented contents.
    Returns a Verified record. `verified_by` is set HERE, never by the child.
    """
    call = ToolCall(0, tool=claim.get("tool"), args=claim.get("args") or {}, raw="")
    if not call.tool:
        return VerifyResult(ok=False, code="no_claim", detail="child made no verifiable claim")
    spec = registry.get(call.tool)
    if spec is None:
        return VerifyResult(ok=False, code="unknown_tool",
                            detail="cannot verify a tool that does not exist: %s" % call.tool)
    if spec.tier == TIER_WRITE:
        try:
            p = resolve_hard(root, call.args.get("path"))
        except (ScopeEscape, ContainmentViolation) as e:
            return VerifyResult(ok=False, code="scope_escape", detail=str(e))
        want = call.args.get("text")
        if not isinstance(want, str):
            return VerifyResult(ok=False, code="no_claim",
                                detail="a write claim must include the text it claims to have written")
        if not p.is_file():
            return VerifyResult(ok=False, code="claim_false",
                                detail="child claims a write; the file is not there")
        have = p.read_text(encoding="utf-8", errors="replace")
        if have != want:
            return VerifyResult(ok=False, code="claim_false",
                                detail="file contents do not match the claim",
                                detail_extra={"bytes_claimed": len(want.encode("utf-8")),
                                              "bytes_found": len(have.encode("utf-8"))})
        return VerifyResult(ok=True, code="", detail="file contents match the claim exactly",
                            verified_by="parent", evidence={"path": str(p),
                                                            "bytes": len(have.encode("utf-8"))})
    res = registry.dispatch(call, spec.tier, {"root": root})
    if not res.ok:
        return VerifyResult(ok=False, code=res.code or "tool_error",
                            detail=res.error or "re-check failed",
                            verified_by="parent")
    # A tool may return a soft failure INSIDE an ok result (read_file says
    # {"error": "not a file"}). Treating that as agreement would let a fabricated claim
    # verify - so a re-check must also carry no error field. Measured, not assumed: the
    # first version of this function passed a claim about a nonexistent file.
    soft = res.result.get("error") if isinstance(res.result, dict) else None
    if soft:
        return VerifyResult(ok=False, code="claim_false",
                            detail="re-check returned an error in the result: %s" % soft,
                            verified_by="parent")
    return VerifyResult(ok=True, code="", detail="re-read agrees with the child's report",
                        verified_by="parent", evidence=res.result)


class VerifyResult:
    __slots__ = ("ok", "code", "detail", "detail_extra", "verified_by", "evidence")

    def __init__(self, ok, code="", detail="", detail_extra=None, verified_by="parent",
                 evidence=None):
        self.ok = ok
        self.code = code
        self.detail = detail
        self.detail_extra = detail_extra or {}
        self.verified_by = verified_by if ok else ""
        self.evidence = evidence or {}

    def as_dict(self):
        d = {"ok": self.ok, "code": self.code, "detail": self.detail}
        if self.detail_extra:
            d.update(self.detail_extra)
        if self.verified_by:
            d["verified_by"] = self.verified_by
        if self.evidence:
            d["evidence"] = self.evidence
        return d

