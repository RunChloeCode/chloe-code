#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
chloe.py — Chloe: a private chat server for local Strata-engine models.

Original client code. It talks to the Strata engine (strata.exe --serve) through
the engine's own line protocol on stdin/stdout:

    start:   strata.exe --serve <flags>        (stderr -> log file)
    wait:    lines ... until "READY <ctx> [stop] [hold] [holdb]"
    ask:     "GEN <max_new><keys> <id,id,...>"          (text-only request)
    hear:    "PP <done> <total> ..."   prompt-read progress
             "T <id>"                  one generated token
             "DONE ..."                end of the request (finish reason)
             "ERR <msg>"               the engine refused the request
    control: "STOP" (end current generation), "QUIT" (shut down)

Sampling keys actually sent (see sampling_keys()): temperature, top_p, top_k
(<=64), min_p, seed, and - when a caller asks for them - the engine's penalties
(penalty_present / penalty_freq / penalty_repeat / penalty_last_n). The engine's
--help lists only temperature/top-k/top-p/seed, so this server long sent no
penalties and this note said the protocol had none. That was wrong: the key
names sit in the binary's own key table, which the one-shot `strata generate`
help does not describe. Whether the sampler consumes them was then measured
properly - 8 generations per arm, penalty=0 against penalty_present=1.5, same
prompt and cap, repetition normalised by length: mean repeated-6-gram rate 0.144
against 0.483, permutation p = 0.021, clean runs 6/8 against 1/8. So the key is
consumed, and at the card's non-thinking value of 1.5 it makes repetition WORSE,
which is why no penalty is sent by default. They stay opt-in either way, so an
ordinary request builds the identical key string it always did.

Tokenization uses the model's own pack tokenizer directory (vocab.json +
merges.txt + token_type.json + tokenizer.json) via the installed
strata_tokenizer module, falling back to reading the tokenizer straight out
of the source GGUF. Chat markup comes from the pack's chat_template.jinja,
with a built-in im_start/im_end skeleton as fallback. The template takes
reasoning_effort (off | low | high | xhigh) and preserve_thinking, so the
Thinking setting and the reasoning kept in chat history both go through
the model's own template.

One engine at a time (this machine's RAM is shared with anything else
running). Starting a different model stops the current one.

HTTP surface (all on 127.0.0.1 by default):
    GET  /                      the chat web app (web/index.html)
    GET  /api/state             engine + model list
    GET  /api/metrics           monitor data: live state, request history, totals
    GET  /api/hw                this PC: RAM, GPU (nvidia-smi when present)
    GET  /api/about             model/engine/PC facts for the About view
    GET  /api/log?n=60          engine stderr tail
    POST /api/start             load a model engine
    POST /api/stop              unload the engine
    POST /api/stopgen           STOP the current generation
    POST /api/generate          SSE chat: status | token | done | error events
    GET  /api/settings          shared defaults ("use for other apps too")
    POST /api/settings          save them
    GET  /v1/models             OpenAI-compatible model list
    POST /v1/chat/completions   OpenAI-compatible chat (stream and not);
                                other apps (omp, API clients) can point here

Run:  python chloe.py [--port 8377] [--config models.json]
Then open http://127.0.0.1:8377/

Layout (c-214, c-216): this file holds config loading, ModelLanguage, the hardware reader and the
core Chloe class (state, owner lock, settings, engine lifecycle). Four mixins live in their own
modules and are composited into Chloe: onboarding.py (OnboardingMixin), usage.py (UsageMixin:
telemetry, transcript, usage ledger incl. _record_usage), cacheview.py (CacheViewMixin: cache
health, backup/restore family incl. cache_events_tail/archive_data/restore_data), chat.py
(ChatMixin). Ledger paths use one indirection: settings.USAGE_LOG / settings.CACHE_EVENTS /
settings.SETTINGS_PATH (attribute access at call time, c-216).
"""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import hmac
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import urllib.parse
from collections import deque
from pathlib import Path

import agents
import agentruns
import modelcfg
import ratelimit
import settings
from settings import (OWNER_TOKEN_FILE, ADMIN_AUDIT, OWNER_IDLE_S, BUILD_ID,
                      owner_token, _NO_WINDOW,
                      EFFORTS, SETTINGS_DEFAULTS, _atomic_write_json, _coerce_setting, _num)
from engine import Engine, HERE, LOG_PATH
from textbits import read_jsonl
from cli import main
import agentstate
from usage import UsageMixin
from cacheview import CacheViewMixin
from onboarding import OnboardingMixin
from chat import ChatMixin


TOOLS = Path(os.environ.get("CHLOE_TOOLS", str(Path.home() / ".chloe" / "tools")))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

END_TOKEN_KEYS = ("eos_token_id", "im_end_token_id", "eot_token_id", "endoftext_token_id")


# --------------------------------------------------------------------- models
def load_config(path: Path) -> dict:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    # Local models imported from a folder live apart from the (possibly regenerated)
    # main config, so bootstrap.ps1 rewriting models.json never wipes them.
    extra = path.parent / "models.local.json"
    if extra.is_file():
        try:
            cfg["models"] = list(cfg["models"]) + list(json.loads(extra.read_text(encoding="utf-8")) or [])
        except ValueError:
            pass
    prof = cfg.get("expert_profile")
    # CHLOE_ENGINE_PATH: an A/B arm must be able to run a DIFFERENT engine binary without editing the shipped
    # config. Without this, comparing two engine versions requires a models.json edit, which is reserved for the
    # owner -- and that was the reason the 0.1.79 comparison was once "closed by argument" instead of by running.
    # Env-only on purpose: an A/B arm sets it, the shipped configuration never does.
    _engine_override = os.environ.get("CHLOE_ENGINE_PATH", "").strip()
    for m in cfg["models"]:
        if prof and m.get("args") and "--expert-profile" not in m["args"]:
            m["args"] = list(m["args"]) + ["--expert-profile", prof]
        m["engine"] = _engine_override or m.get("engine") or cfg["engine_default"]
        m.setdefault("note", "")
    problems = modelcfg.validate_config(cfg)
    if problems:
        raise ValueError("models.json: " + "; ".join(problems))
    return cfg


# ------------------------------------------------------------------ tokenizer
class ModelLanguage:
    """Tokenizer + chat template for one model. Loaded lazily, cached."""

    def __init__(self, spec: dict):
        self.spec = spec
        self._tok = None
        self._template = None
        self._template_src = None
        self._end_ids: set[int] = set()
        self._lock = threading.Lock()

    def _ensure(self):
        with self._lock:
            if self._tok is not None:
                return
            tok = self._load_tokenizer()
            self._tok = tok
            sp = getattr(tok, "special_ids", None) or {}
            if isinstance(sp, dict):
                ends = set()
                for k, v in sp.items():
                    if any(str(k).endswith(suf) for suf in END_TOKEN_KEYS):
                        try:
                            ends.add(int(v))
                        except (TypeError, ValueError):
                            pass
                self._end_ids = ends
            tpl_dir = Path(self.spec["tokenizer"])
            tj = tpl_dir / "chat_template.jinja"
            if tj.is_file():
                try:
                    import jinja2
                    self._template_src = tj.read_text(encoding="utf-8")
                    # HF packs wrap the assistant turn in {% generation %} /
                    # {% endgeneration %} (transformers uses it for the assistant
                    # token mask). Plain Jinja2 has no such tag and raises
                    # TemplateSyntaxError, which silently dropped the pack template
                    # and every reasoning_effort level with it.
                    src = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", self._template_src)
                    self._template = jinja2.Environment(
                        undefined=jinja2.Undefined, keep_trailing_newline=True
                    ).from_string(src)
                except Exception:
                    self._template = None
                    traceback.print_exc()

    def _load_tokenizer(self):
        import strata_tokenizer as ST
        tdir = Path(self.spec["tokenizer"])
        try:
            vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
            tokens = [None] * len(vocab)
            for t, i in vocab.items():
                tokens[i] = t
            merges = (tdir / "merges.txt").read_text(encoding="utf-8").split("\n")
            types = json.loads((tdir / "token_type.json").read_text(encoding="utf-8"))
            tcfg = {}
            tj = tdir / "tokenizer.json"
            if tj.is_file():
                try:
                    tcfg = json.loads(tj.read_text(encoding="utf-8"))
                except ValueError:
                    tcfg = {}
            return ST.Tokenizer(tokens, merges, types,
                                tcfg.get("pre") or "qwen35",
                                tcfg.get("special_ids") or None,
                                normalizer=tcfg.get("normalizer"))
        except (OSError, ValueError, KeyError):
            gguf = self.spec.get("tokenizer_gguf")
            if gguf and Path(gguf).is_file():
                return ST.Tokenizer.from_gguf(gguf)
            raise

    def render(self, messages: list[dict], effort: str = "high",
               preserve_thinking: bool = True) -> str:
        """Render the chat through the pack's template.

        effort: the template's reasoning_effort — off | low | high | xhigh
        (the Qwen4 template's own four levels; it writes "Reasoning effort
        is set to <level>." into the system turn itself).
        preserve_thinking: keep earlier turns' reasoning_content in the
        history the model sees (template default: true)."""
        self._ensure()
        msgs = []
        for m in messages:
            if not m.get("content"):
                continue
            entry = {"role": m.get("role", "user"), "content": m.get("content", "")}
            rc = m.get("reasoning_content")
            if rc and m.get("role") == "assistant":
                entry["reasoning_content"] = rc
            msgs.append(entry)
        if self._template is not None:
            try:
                return self._template.render(messages=msgs, add_generation_prompt=True,
                                             tools=[], reasoning_effort=effort,
                                             preserve_thinking=preserve_thinking)
            except Exception:
                # c-386: the glimmer template has no 'off' reasoning_effort level (low/medium/high/xhigh);
                # asking for 'off' raised and the old fallback re-rendered at the template DEFAULT (xhigh),
                # so the whole completion was spent reasoning. Try 'low' instead of the default.
                if str(effort).lower() == "off":
                    try:
                        return self._template.render(messages=msgs, add_generation_prompt=True,
                                                     tools=[], reasoning_effort="low",
                                                     preserve_thinking=preserve_thinking)
                    except Exception:
                        pass
                # a template that rejects the kwargs (older pack): render without them
                try:
                    return self._template.render(messages=msgs, add_generation_prompt=True, tools=[])
                except Exception:
                    pass
        out = []
        if effort == "off":
            out.append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")
        for m in msgs:
            out.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        out.append("<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else ""))
        return "".join(out)

    def encode(self, text: str) -> list[int]:
        self._ensure()
        return list(self._tok.encode(text, parse_special=True))

    def decode(self, ids: list[int]) -> str:
        self._ensure()
        try:
            return self._tok.decode(ids)
        except Exception:
            return ""

    @property
    def end_ids(self) -> set[int]:
        self._ensure()
        return self._end_ids


# --------------------------------------------------------------------- engine


# ---------------------------------------------------------------- project reader
# A review panel cannot paste a codebase into a 64K window: the test target is 862 Python
# files in a 3.7 GB tree. So the server reads the project and hands the model STRUCTURE
# (what exists, how big, what imports what) plus exactly the files it asks for. Anything
# the model has not been given, it must say it has not seen - that is the same rule the
# telemetry follows.

LHM_URL = "http://127.0.0.1:8085/data.json"


def _lhm_sensors() -> dict:
    """Read LibreHardwareMonitor's JSON API, if it is running.

    LHM is the ONLY source of CPU temperature and fan/pump RPM on this board. MSI Center
    reads those sensors for its own display and publishes nothing: its API DLL *pushes*
    values to the case LCD (`SendHost*`), its .dat files are fan-curve config, and its
    ports speak a proprietary protocol. So this reader is optional by design - when LHM
    is not running the panel must say "unavailable", never invent a number.

    Returns {"temps": {label: C}, "fans": {label: rpm}} with only the
    leaves that exist. Labels are shortened to the sensor name; the device is kept so two
    "CPU Fan" readings on different chips do not collide.
    """
    try:
        with urllib.request.urlopen(LHM_URL, timeout=3) as r:
            tree = json.loads(r.read().decode("utf-8-sig"))
    except Exception:
        return {}

    out = {"temps": {}, "fans": {}}

    def walk(node, path):
        kids = node.get("Children") or []
        if kids:
            for ch in kids:
                walk(ch, path + [str(node.get("Text") or "").strip()])
            return
        text = str(node.get("Text") or "").strip()
        val = str(node.get("Value") or "").strip()
        if not text or not val:
            return
        # path is [host, device, group] here
        group = path[-1] if path else ""
        dev = path[1] if len(path) > 1 else ""
        try:
            num = float(val.split()[0])
        except (ValueError, IndexError):
            return
        if val.endswith("°C") and group.lower() == "temperatures":
            # LHM's drive/DIMM sections mix LIVE readings with threshold CONSTANTS
            # ("Thermal Sensor High Limit", "Critical Low Limit", "Resolution"). Those are
            # configuration, not measurements - listing them invents readings and shows
            # alarming red numbers that never change.
            low = text.lower()
            if ("limit" in low or "resolution" in low
                    or low.startswith("warning temperature")
                    or low.startswith("critical temperature")):
                return
            out["temps"][f"{dev}/{text}"] = num
        elif val.endswith("RPM") and group.lower() == "fans":
            # board readout name is "Nuvoton NCT6687D-R" - shorten for a compact tile
            short = dev.split(None, 1)[1] if dev.startswith("Nuvoton ") else dev
            out["fans"][f"{short}/{text}"] = num

    walk(tree, [])
    return out


def _hw_log_fail(probe: str, r) -> None:
    """c-276 A4++ / C11: one line on stderr for a failed hw() subprocess (rc + stderr, collapsed,
    400 chars; a truncated tail is marked '[truncated]' so the log never lies about completeness).

    Fixed format so the unit gate can assert it: `[hw] <probe> rc=<n> stderr=<...>`.
    """
    rc = getattr(r, "returncode", None)
    if rc in (0, None):
        return
    full = " ".join(str(getattr(r, "stderr", "") or "").split())
    err = full[:400] + ("\u2026[truncated]" if len(full) > 400 else "")
    try:
        sys.stderr.write("[hw] %s rc=%s stderr=%s\n" % (probe, rc, err))
        sys.stderr.flush()
    except Exception:
        pass


# ------------------------------------------------------------------------ app
# --- borrowed from Hermes' context compressor (agent/context_compressor.py) --------
# A fold that only paraphrases loses the user's actual words. Hermes keeps them: real
# user messages from the compacted region are quoted VERBATIM inside the summary, and a
# footer names how to retrieve everything else. Both are cheap and both are the reason a
# long session stays answerable instead of drifting.

# Mixins (c-214): disjoint method names, no __init__/super(); base order is arbitrary.
class Chloe(OnboardingMixin, UsageMixin, CacheViewMixin, ChatMixin):
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.langs = {m["id"]: ModelLanguage(m) for m in cfg["models"]}
        self.engine: Engine | None = None
        self.last_stats: dict = {}            # feeds the injected telemetry line
        # Per-conversation copies of the same, plus a per-conversation turn counter.
        # The globals above describe "the last turn on this machine", which is wrong the
        # moment two tabs (or the review panel and the chat) are open: the second tab was
        # measured being told turn=6 and last_ctx_used=526 while 526 was the FIRST tab's
        # prompt+output. Keying by the conversation id the client sends makes the numbers
        # describe the conversation the prompt belongs to. Absent an id, fall back to the
        # global - a client that sends nothing must not lose telemetry.
        self.last_stats_by_conv: dict = {}
        self.conv_turns: dict = {}
        # Last usage row per conversation, so an extension turn can name its previous
        # prompt size when it records an eviction or a folded rewrite.
        self.last_usage_by_conv: dict = {}
        self.CONV_STATE_MAX = 64              # bound: a long session must not grow forever
        self._seed_usage_state()
        self._reqctx = threading.local()   # per-request record (Stage 1 isolation contract, c-81)
        self.conv_lock = threading.Lock()  # conv-keyed session state (c-81 A1)
        self.last_telemetry: str = ""         # compatibility: nothing is injected into the prompt (c-329)
        # Chloe's prompt-LCP capture: the token vector last SENT per conversation, so the server can compute
        # its own longest common prefix and compare it with the engine's `reused`. Numbers only.
        self._prev_prompt_ids: dict = {}
        # c-208 next-prompt suggestion: the last finished UI turn's capture (caller ui + conv id) and
        # its back-off record. Both conv-keyed, both under conv_lock, both bounded by ONE MAX_CONV LRU
        # (Chloe c-208 amendment A3).  Single-flight is the engine's OWN `eng.suggesting` flag: one
        # flag only, never a second copy on the App (Chloe c-209 amendment A10).
        self.suggest_capture: dict = {}
        self.suggest_state: dict = {}
        self.suggest_counters: dict = {}
        # c-220: answer-rescue counters by path ("off" = effort-off rescue prompt used,
        # "off_failed" = template rejected effort="off", fell back to the old continuation).
        self.rescue_counters: dict = {}
        self.last_prompt_lcp: dict = {}
        self.last_telemetry_text: str = ""    # the line itself, always (sidecar)
        self.lock = threading.Lock()
        self.onboarding_lock = threading.RLock()   # c-210 wizard state read-modify-write
        self.autostart_lock = threading.Lock()    # c-212 F1/A2: serializes autostart_set + state write
        self.requests = deque(maxlen=100)     # Monitor's recent-requests table
        # Transcript lives next to the app, gitignored with the settings file. It is the
        # only place a turn is recorded regardless of which client produced it.
        # CHLOE_TRANSCRIPT lets a probe write real records into a throwaway file
        # instead of the owner's conversation log.
        self.transcript_path = Path(os.environ.get("CHLOE_TRANSCRIPT")
                                    or (HERE / "chloe_transcript.jsonl"))
        self.totals = {"prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0, "decode_ms": 0, "since": None}
        self.req_id = 0
        self.total_requests = 0            # lifetime count; self.requests is a 100-row window
        self.started_wall = time.time()    # Metrics: uptime of this process
        self.rate_limiter = ratelimit.RateLimiter(0)   # limit from settings.rate_limit_per_min at each call
        self.waiters = 0                   # requests queued behind the live generation
        self.arbiter = agents.SlotArbiter()  # agent turns queue here; chat always preempts
        self.agent_runs = {}               # run_id -> record for the pane (last 20 shown)
        self.settings = self._load_settings()
        # Server-owned agent state (Chloe's ruling): the approval queue and the always-grant
        # registry live OUTSIDE the agent root, and the audit chain is its own store.
        try:
            self.agent_state_dir, self.agent_state_info = agentstate.resolve_state_dir(
                (self.settings or {}).get("agent_state_dir"),
                on_warn=lambda m: print("[agent-state] " + m))
        except Exception as e:
            self.agent_state_dir = agentstate.default_state_dir()
            self.agent_state_info = {"ok": False, "detail": str(e), "relocated": True}
        self.approval_queue = agents.ApprovalQueue(
            self.agent_state_dir / "approvals",
            ttl_s=float((self.settings or {}).get("approval_ttl_s") or 900.0))
        self.approval_registry = agents.ApprovalRegistry(
            self.agent_state_dir / "always_grants.json")
        self.audit_chain = agentstate.AuditChain(self.agent_state_dir / "audit.jsonl")
        self.run_store = agentruns.RunStore(self.agent_state_dir / "runs")
        # c-242: persisted panel run records (the visible plan survives restart, by design).
        # Loaded here, after agent_state_dir is resolved and BEFORE any request can observe
        # agent_runs (checkpoint restore consults agents.any_run_active): a record still marked
        # running is relabelled stopped/interrupted/recovered by load() before it is visible.
        self.agent_panel_store = agentruns.PanelRunStore(self.agent_state_dir)
        try:
            self.agent_runs = self.agent_panel_store.load()
        except Exception as e:
            print("[agent-runs] panel run load failed: %s: %s" % (type(e).__name__, e))
            self.agent_runs = {}
        self.agent_pending = {}            # request_id -> payload, for the pane
        self._hw_cache = {"t": 0.0, "data": None}
        self.owner_sessions: dict[str, float] = {}
        # Runtime kill switch: when paused, new generations are refused and the
        # engine has been unloaded. Memory-only, like the owner lock: a restart
        # clears it, and the owner must deliberately resume.
        self.paused = False
        self.paused_at = 0.0

    # -- per-request record (Stage 1 isolation contract, c-81) --------------
    # Six fields used to be bare attributes on this shared object.  They are per-request
    # scratch, never session state.  They live in a threading.local record now, so a
    # concurrent request cannot overwrite them between capture (generate() entry) and
    # read (usage row / done payload).  The getter RAISES on unset: no lazy default.
    # (threading.local is the stopgap; the record is per-request by contract.)
    def _mkreq(name):
        def fget(self):
            v = getattr(self._reqctx, name, None)
            if v is None:
                raise AttributeError("per-request field %r read outside its request" % name)
            return v
        def fset(self, v):
            setattr(self._reqctx, name, v)
        return property(fget, fset)

    _caller = _mkreq("_caller")
    last_telemetry = _mkreq("last_telemetry")
    last_telemetry_text = _mkreq("last_telemetry_text")
    telemetry_due = _mkreq("telemetry_due")
    notes_words = _mkreq("notes_words")
    notes_block_words = _mkreq("notes_block_words")

    # -- owner lock ----------------------------------------------------------
    def owner_unlock(self, token: str) -> str:
        """Return a new session id for a valid owner token, or ''."""
        want = owner_token(create=True)
        if not token or not want or not hmac.compare_digest(str(token).strip(), want):
            return ""
        session = secrets.token_urlsafe(24)
        self.owner_sessions[session] = time.time() + OWNER_IDLE_S
        return session

    def owner_session_seconds_left(self, session: str) -> float:
        """Seconds until this session's idle TTL expires (0 if unknown/expired)."""
        exp = self.owner_sessions.get(session or "")
        if exp is None:
            return 0.0
        return max(0.0, exp - time.time())

    def owner_check(self, session: str) -> bool:
        """True while this session is unlocked; touches the sliding expiry."""
        exp = self.owner_sessions.get(session or "")
        if not exp:
            return False
        if time.time() >= exp:
            self.owner_sessions.pop(session, None)
            return False
        self.owner_sessions[session] = time.time() + OWNER_IDLE_S
        return True

    def owner_lock(self, session: str | None = None) -> None:
        if session:
            self.owner_sessions.pop(session, None)
        else:
            self.owner_sessions.clear()

    @staticmethod
    def _count_lines(path: Path) -> int:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return sum(1 for _ in fh)
        except OSError:
            return 0

    def owner_state(self) -> dict:
        now = time.time()
        for s, exp in list(self.owner_sessions.items()):
            if now >= exp:
                self.owner_sessions.pop(s, None)
        return {
            "locked": not bool(self.owner_sessions),
            "idle_s": OWNER_IDLE_S,
            "paused": bool(self.paused),
            "paused_s": round(time.time() - self.paused_at, 1) if self.paused_at else 0,
            "token_file": OWNER_TOKEN_FILE.name,
            "build": BUILD_ID,
            "counts": {
                "transcript": self._count_lines(self.transcript_path),
                "usage": self._count_lines(settings.USAGE_LOG),
                "cache_events": self._count_lines(settings.CACHE_EVENTS),
                "audit": self._count_lines(ADMIN_AUDIT),
            },
        }

    def set_paused(self, paused: bool) -> None:
        self.paused = bool(paused)
        self.paused_at = time.time() if self.paused else 0.0

    def stop_engine(self) -> dict:
        """Stop the live turn and unload the engine, without touching the pause flag."""
        before = self.state().get("engine")
        if self.engine:
            self.engine.request_stop()
            self.engine.stop()
        return {"before": before, "after": self.state().get("engine")}

    # ---------------------------------------------------------------- idle release
    # THE DEFECT THIS FIXES: the server started an engine on the first request and held it until the process
    # died. 138 engine sessions in chloe_engine.log, ZERO stopped by the server itself. A resident engine holds
    # ~35 GiB of RAM and ~20.5 GiB of VRAM, so a second engine starting anywhere found the 31.88 GiB expert
    # arena short and fell back to mmap -- measured at 74 % of sessions.
    #
    # The job object (see _bind_child_to_parent) covers only ABNORMAL parent death. These are the 138 normal
    # cases: the server simply finishes its work and holds on. That needs a timer.
    #
    # OWNER'S RULE, honoured: release is REFUSED while a generation is in flight, and the clock restarts on
    # every request. A TTL that fires mid-answer would be worse than the leak.
    def touch_engine(self):
        """Record that the engine was used just now, so the idle timer restarts."""
        self._engine_last_used = time.monotonic()

    def _idle_seconds(self) -> float:
        # CHLOE_IDLE_TTL_S lets a test exercise the release without editing the shipped setting. Env-only, so
        # the shipped configuration never sets it -- same pattern as CHLOE_ENGINE_PATH.
        _env = os.environ.get("CHLOE_IDLE_TTL_S", "").strip()
        if _env:
            try:
                return float(_env)
            except ValueError:
                pass
        try:
            return float((self.settings or {}).get("engine_idle_ttl_s") or 600.0)
        except (TypeError, ValueError):
            return 600.0

    def _idle_watch(self):
        """Release the engine after engine_idle_ttl_s of no completed requests.

        The check is deliberately shallow: is a generation in flight? If so, wait, and do not release. The
        timer is a monotonic clock, so a system time change cannot make it fire early or never.
        """
        while True:
            time.sleep(5.0)
            try:
                eng = self.engine
                if eng is None or not eng.alive():
                    continue
                ttl = self._idle_seconds()
                if ttl <= 0:                     # 0 disables idle release entirely
                    continue
                if getattr(eng, "busy", False):
                    self.touch_engine()          # in flight: never release, and restart the clock
                    continue
                # A COLD START IS NOT IDLE TIME.
                #
                # DEFECT FOUND by the 600 s run (2026-12-18): ensure_engine sets self.engine = eng BEFORE eng.start()
                # returns, so during a ~12 s cold start the watcher sees a non-ready engine with busy=False and an
                # _engine_last_used that is still old, because the request that triggered the start is blocked inside
                # ensure_engine and has not reached touch_engine() yet. Result: a cold start triggered after an idle
                # release was released by its own watcher ~12 s in. The engine log shows it plainly:
                #     === GEN-ENTERED-LOG === / === CAPTURE === / then === idle release: engine unloaded ===
                # The generation had begun and was torn down underneath itself. The user-visible symptom is an empty
                # reply after a 13 s wait.
                if getattr(eng, "status", "ready") != "ready":
                    self.touch_engine()
                    continue
                last = float(getattr(self, "_engine_last_used", 0) or 0)
                if last <= 0:
                    # The watcher can tick before any request has set the clock. time.monotonic() on Windows
                    # counts from BOOT, so `monotonic() - 0` was 81,572 s and the very first idle check
                    # released an engine that had just started. Treat "never used" as "used now".
                    self.touch_engine()
                    continue
                idle = time.monotonic() - last
                if idle >= ttl:
                    self.stop_engine()
                    # App has no self.log() -- an earlier capture tried the same call and wrote nothing.
                    # Write directly to the engine log so an idle release is visible in the record.
                    try:
                        with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                            _lf.write("=== idle release: engine unloaded after %.0f s idle "
                                      "(ttl %.0f s) ===\n" % (idle, ttl))
                    except Exception:
                        pass
            except Exception:
                continue

    def start_idle_watch(self):
        t = threading.Thread(target=self._idle_watch, name="engine-idle-watch", daemon=True)
        t.start()
        return t

    def runtime_kill(self) -> dict:
        """Pause new work, stop the live turn, and unload the engine."""
        self.set_paused(True)
        result = self.stop_engine()
        return {"paused": True, **result}

    def audit_tail(self, n: int = 50) -> list:
        rows = read_jsonl(ADMIN_AUDIT)
        return rows[-max(1, min(int(n or 50), 500)):]

    # -- settings ("use for other apps too") --------------------------------
    def _load_settings(self) -> dict:
        """Read the file through the same validator the POST path uses.

        Validation used to run only on write, so a hand-edited file served
        thinking="banana", temperature=99 and top_k=9999 back to clients and
        pushed them to the engine. A bad value is now dropped and the default
        kept; unknown keys are ignored exactly as on the write path.
        """
        s = dict(SETTINGS_DEFAULTS)
        try:
            raw = json.loads(settings.SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return s
        if not isinstance(raw, dict):
            return s
        for k, v in raw.items():
            if k not in s:
                continue
            try:
                s[k] = _coerce_setting(k, v)
            except (ValueError, TypeError):
                continue
        if s.get("thinking") not in EFFORTS:
            s["thinking"] = "high"
        return s

    def save_settings(self, patch: dict) -> dict:
        """Validate and persist. Bad values raise ValueError (-> 400), never land on disk."""
        if patch is not None and not isinstance(patch, dict):
            raise ValueError("settings body must be a JSON object")
        clean = {}
        for k, v in (patch or {}).items():
            if k not in SETTINGS_DEFAULTS:
                continue                    # unknown keys are ignored, not stored
            clean[k] = _coerce_setting(k, v)
        self.settings.update(clean)
        if self.settings.get("thinking") not in EFFORTS:
            self.settings["thinking"] = "high"
        try:
            _atomic_write_json(settings.SETTINGS_PATH, self.settings)
        except OSError as e:
            raise RuntimeError(f"could not save settings: {e}")
        return self.settings

    # -- models / engine ------------------------------------------------------
    def model(self, mid: str) -> dict:
        for m in self.cfg["models"]:
            if m["id"] == mid:
                return m
        raise KeyError(mid)

    def state(self) -> dict:
        eng = self.engine
        if eng is not None:
            eng._reap()
        return {
            "paused": bool(self.paused),
            "engine": {
                "model": eng.model_id if eng else None,
                "status": eng.status if eng else "stopped",
                "max_context": eng.max_context if eng else 0,
                "error": eng.error if eng else "",
                "busy": bool(eng and eng.busy),
                # c-209 A9: the single suggestion flag, observable so pre-emption is a test not a guess
                "suggesting": bool(eng and getattr(eng, "suggesting", False)),
                "alive": bool(eng and eng.alive()),
                # The job handle and the engine pid are exposed so the binding can be verified from the
                # KERNEL's side (IsProcessInJob / QueryInformationJobObject) rather than inferred from a
                # successful kill. Chloe: "Verify by enumerating strata.exe's handle table and confirming no
                # job handle present -- not by observing a successful kill." A kill can look clean while the
                # guarantee is absent; job membership cannot.
                "job_handle": int(eng._job) if (eng and getattr(eng, "_job", None)) else None,
                "pid": int(eng.proc.pid) if (eng and eng.proc is not None and eng.alive()) else None,
                "build": getattr(eng, "build", None) if eng else None,   # c-399/A2: llama.cpp build_info
            },
            "models": [{"id": m["id"], "name": m["name"], "note": m.get("note", ""),
                        "backend": m.get("backend", "strata")}   # c-398: charter item 3
                       for m in self.cfg["models"]],
        }

    def metrics(self, full: bool = False) -> dict:
        eng = self.engine
        live = dict(eng.live) if eng else {"state": "stopped", "prompt_done": 0,
                                           "prompt_total": 0, "generated": 0,
                                           "tok_s": None, "phase": None}
        reqs = list(self.requests)
        reqs.reverse()                          # newest first, as the table shows
        return {"live": live,
                # Her #7: the sparkline survives a reload because the samples live
                # on the server, one per committed request (no poll-invented points).
                "history": list(getattr(eng, "samples", None) or []) if eng else [],
                "engine": {"model": eng.model_id if eng else None,
                           "status": eng.status if eng else "stopped",
                           "max_context": eng.max_context if eng else 0,
                           "busy": bool(eng and eng.busy),
                           "suggesting": bool(eng and getattr(eng, "suggesting", False))},
                "last": reqs[0] if reqs else None,
                "requests": reqs if full else reqs[:50],
                "uptime_s": round(time.time() - getattr(self, "started_wall", time.time()), 1),
                "total_requests": self.total_requests,
                "totals": dict(self.totals),
                # c-208: next-prompt suggestion counters by reason (ok / timeout / stale / ...)
                "suggest": dict(getattr(self, "suggest_counters", {})),
                # c-220: answer-rescue counters (off = effort-off rescue prompt used,
                # off_failed = template rejected effort="off" and the old continuation ran)
                "rescue": dict(getattr(self, "rescue_counters", {}))}

    def hw(self) -> dict:
        """This PC for the Monitor: RAM, GPU (nvidia-smi when present), CPU name.
        Cached 2 s — nvidia-smi costs a few hundred ms."""
        now = time.time()
        if self._hw_cache["data"] is not None and now - self._hw_cache["t"] < 2.0:
            return self._hw_cache["data"]
        data = {}
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                            ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                            ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                            ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                            ("ullAvailExtendedVirtual", ctypes.c_uint64)]
            m = MEMORYSTATUSEX()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            data["ram"] = {"total": m.ullTotalPhys, "avail": m.ullAvailPhys,
                           "used": m.ullTotalPhys - m.ullAvailPhys,
                           "load_pct": m.dwMemoryLoad}
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=6, creationflags=_NO_WINDOW)
            _hw_log_fail("nvidia-smi", out)
            gpus = []
            for line in out.stdout.strip().splitlines():
                f = [x.strip() for x in line.split(",")]
                if len(f) >= 7:
                    # fan.speed is [] on cards with no controllable fan; keep it None then.
                    fan = _num(f[7]) if len(f) >= 8 and f[7] not in ("", "[N/A]", "N/A") else None
                    gpus.append({"index": int(f[0]), "name": f[1],
                                 "util": _num(f[2]), "mem_used_mib": _num(f[3]),
                                 "mem_total_mib": _num(f[4]), "temp_c": _num(f[5]),
                                 "power_w": _num(f[6]), "fan_pct": fan})
            if gpus:
                data["gpus"] = gpus
        except Exception:
            pass
        cpu = ""
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                cpu = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            cpu = platform.processor() or ""
        data["cpu"] = cpu
        # --- CPU load, per core, and clock. Measured, never inferred. ---
        # No CPU temperature: this board exposes no WMI thermal zone, MSI Center publishes
        # nothing callable (its System Diagnosis DLL is SSD-only and its ports are a
        # proprietary non-HTTP protocol), and no sensor daemon is installed. The viewer
        # shows that as UNAVAILABLE rather than inventing a number.
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "$c = Get-CimInstance Win32_PerfFormattedData_Counters_ProcessorInformation "
                 "-ErrorAction SilentlyContinue; "
                 "($c | Where-Object { $_.Name -eq '_Total' } | Select-Object -First 1).PercentProcessorTime; "
                 "(($c | Where-Object { $_.Name -match '^0,[0-9]+$' } | "
                 "ForEach-Object { $_.PercentProcessorTime }) -join ',')"],
                capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW)
            _hw_log_fail("cpu load", out)
            lines = [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
            if lines:
                data.setdefault("cpu_stats", {})["load_pct_total"] = _num(lines[0])
            if len(lines) > 1 and lines[1]:
                data.setdefault("cpu_stats", {})["load_pct_cores"] = [
                    _num(x) for x in lines[1].split(",") if x.strip()]
        except Exception:
            pass
        try:
            import winreg as _wr
            with _wr.OpenKey(_wr.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                mhz = _wr.QueryValueEx(k, "~MHz")[0]
            data.setdefault("cpu_stats", {})["mhz"] = int(mhz)
        except Exception:
            pass
        # Topology, so the UI can explain why some bars are busy and some are idle
        # instead of leaving the owner to guess. SMT pairs logical CPU n with n + cores.
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).NumberOfCores; "
                 "(Get-CimInstance Win32_Processor | Select-Object -First 1).NumberOfLogicalProcessors"],
                capture_output=True, text=True, timeout=8, creationflags=_NO_WINDOW)
            _hw_log_fail("topology", out)
            ln = [x.strip() for x in out.stdout.strip().splitlines() if x.strip()]
            if len(ln) >= 2:
                data["cpu_stats"]["physical_cores"] = int(ln[0])
                data["cpu_stats"]["logical_cpus"] = int(ln[1])
                if int(ln[1]) == 2 * int(ln[0]):
                    data["cpu_stats"]["smt"] = True
        except Exception:
            pass
        # LibreHardwareMonitor is the only program-readable source of CPU temperature and
        # fan/pump RPM here. Absent -> None + a reason, so the tile says "unavailable"
        # rather than showing a number nothing measured.
        lhm = _lhm_sensors()
        temps, fans = lhm.get("temps", {}), lhm.get("fans", {})
        # Prefer the CPU package sensor; fall back to the board's CPU Core probe.
        cpu_temp = None
        for k, v in temps.items():
            if "Tctl/Tdie" in k:
                cpu_temp = v
                break
        if cpu_temp is None:
            for k, v in temps.items():
                if k.endswith("/CPU Core"):
                    cpu_temp = v
                    break
        data["cpu_stats"]["temp_c"] = cpu_temp
        if cpu_temp is not None:
            data["cpu_stats"]["temp_source"] = "LibreHardwareMonitor (AMD Tctl/Tdie)"
        else:
            data["cpu_stats"]["temp_source"] = ("LibreHardwareMonitor not running - enable hardware "
                                                "sensors (one-time setup) to read CPU temp and fans")
        data["sensors"] = {"temps": temps, "fans": fans,
                           "source": "LibreHardwareMonitor" if lhm else None}
        self._hw_cache = {"t": now, "data": data}
        return data

    def about(self) -> dict:
        eng = self.engine
        mid = eng.model_id if eng else None
        spec = None
        try:
            spec = self.model(mid) if mid else None
        except KeyError:
            spec = None
        exe = (spec or {}).get("engine") or self.cfg.get("engine_default", "")
        ver = None
        m = re.search(r"(\d+\.\d+\.\d+)", str(Path(exe).parent))
        if m:
            ver = m.group(1)
        models = []
        for mm in self.cfg["models"]:
            ctx = 0
            args = mm.get("args") or []
            for i, a in enumerate(args):
                if a == "--max-context" and i + 1 < len(args):
                    try:
                        ctx = int(args[i + 1])
                    except ValueError:
                        pass
            models.append({"id": mm["id"], "name": mm["name"], "note": mm.get("note", ""),
                           "context": ctx, "loaded": bool(mid == mm["id"] and eng and eng.status == "ready")})
        hw = self.hw()
        pc = {"os": f"{platform.system()} {platform.release()}", "cpu": hw.get("cpu", ""),
              "ram": hw.get("ram"), "gpus": hw.get("gpus")}
        try:
            du = shutil.disk_usage(str(HERE.drive) + "\\")
            pc["disk"] = {"total": du.total, "free": du.free}
        except Exception:
            pass
        return {"engine": {"exe": exe, "version": ver,
                           "model": mid, "status": eng.status if eng else "stopped",
                           "max_context": eng.max_context if eng else 0},
                "models": models, "pc": pc,
                "api": {"base": "/v1", "chat": "/v1/chat/completions", "models": "/v1/models"}}

    def ensure_engine(self, mid: str, on_progress=None) -> Engine:
        """The engine for `mid`, started if needed. Blocks until READY or error."""
        with self.lock:
            eng = self.engine
            if eng is not None:
                eng._reap()
            if eng and eng.model_id == mid and eng.status == "ready":
                return eng
            if eng and (eng.model_id != mid or eng.status != "ready"):
                eng.stop()
            _spec = self.model(mid)
            if str(_spec.get("backend") or "").lower() == "llamacpp":
                # c-397: llama-server HTTP backend (charter c392 v2, R1 routing: capability fallback)
                from llamacpp_backend import LlamaCppAdapter
                eng = LlamaCppAdapter(_spec)
            else:
                eng = Engine(_spec)
            eng.on_load_progress = on_progress
            # end ids for early-stop come from the model's tokenizer
            eng._end_ids = self.langs[mid].end_ids
            self.engine = eng
            eng.start()
            if eng.status != "ready":
                raise RuntimeError(eng.error or "engine failed to start")
            return eng


if __name__ == "__main__":
    main()