"""handler.py — the HTTP Handler class, Stage 8 cut 5b-ii (verbatim from chloe.py)."""
from __future__ import annotations
import hmac
import json
import os
import re
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING
from http.server import BaseHTTPRequestHandler

if TYPE_CHECKING:
    from chloe import Chloe

import agentruns
import agents
import localmodels
import onboarding
import providers
import settings
import verifyrun
from project import (_project_deps, _project_file, _project_index_cached, _project_outline,
                    _project_root, _project_scan)
from sampling import _x_chloe
from settings import (API_KEY_FILE, BUILD_ID, EFFORTS, HERE, NOOP_ONTOKEN, OWNER_IDLE_S,
                      PUT_BLOCK, QUEUE_MAX_S, _atomic_write_json,
                      _restart_process, _safe_int, api_key, audit_event, caller_of,
                      owner_token, rotate_api_key)
from watchers import stop_reason


class Handler(BaseHTTPRequestHandler):
    app: Chloe = None            # set in main
    web: Path = HERE / "web"
    # c-303: HTTP/1.1 keep-alive so the page's 24 resources reuse the browser's <=6 sockets
    # instead of paying a fresh TCP connect per resource (HTTP/1.0 default closed every one).
    # Every non-SSE reply sets Content-Length (_send_headers_and_body / 405); SSE replies send
    # Connection: close, which stdlib send_header turns into close_connection=True.
    protocol_version = "HTTP/1.1"
    # Bound an idle kept-alive thread (stdlib closes the connection on read timeout).
    timeout = 60
    # c-62 item 5: socket writes are per-token SSE events; with Nagle on, sub-MSS writes can
    # wait for a delayed ACK (up to ~40 ms) and clump the observed token stream.
    disable_nagle_algorithm = os.environ.get("CHLOE_NAGLE_OFF", "") != "1"

    def log_message(self, fmt, *args):     # quieter default logging
        pass

    # A client that navigates away or closes the pane mid-request is not a server fault.
    # Without this, every dropped poll printed a full ConnectionResetError traceback to the
    # console, which made real errors hard to spot and looked like the server was failing.
    _CLIENT_GONE = (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        try:
            self._send_headers_and_body(code, body, ctype)
        except self._CLIENT_GONE:
            self.close_connection = True

    def _send_headers_and_body(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data:; "
                             "style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; "
                             "frame-src 'self' blob: data:; connect-src 'self'; "
                             "object-src 'none'; base-uri 'none'")
        self.end_headers()
        if not getattr(self, "_head_only", False):
            self.wfile.write(body)

    def handle_one_request(self):
        """readline() on a socket the client already reset raises out of the base class."""
        try:
            super().handle_one_request()
        except self._CLIENT_GONE:
            self.close_connection = True

    def _json(self, code: int, obj):
        # E5 sweep hook (env-gated, off by default): every non-2xx reply lands in a JSONL file so
        # the suite's non-200 surface can be diffed against verify/ERROR-CATALOGUE.md.
        _np = os.environ.get("CHLOE_NON200_LOG")
        if _np and int(code) >= 400:
            try:
                with open(_np, "a", encoding="utf-8") as _fh:
                    _fh.write(json.dumps({"path": self.path.split("?")[0], "status": int(code), "body": obj},
                                         default=str)[:4000] + "\n")
            except Exception:
                pass
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _read_json(self, max_bytes: int = 4 * 1024 * 1024) -> dict:
        """Parse the body, or raise ValueError (-> 400). An empty body is {}."""
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length")
        if n <= 0:
            return {}
        if n > max_bytes:
            raise ValueError("body too large (%d MB max)" % (max_bytes // (1024 * 1024)))
        try:
            obj = json.loads(self.rfile.read(n).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            raise ValueError("body is not valid JSON")
        if not isinstance(obj, dict):
            raise ValueError("body must be a JSON object")
        return obj

    # -- routes -------------------------------------------------------------
    STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                    ".css": "text/css; charset=utf-8", ".json": "application/json",
                    ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2",
                    ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8"}

    def _rate_ok(self):
        """Per-client rate cap from settings.rate_limit_per_min (0 = off). 429 with retry_after_s."""
        lim = int((self.app.settings or {}).get("rate_limit_per_min") or 0)
        rl = self.app.rate_limiter
        rl.limit = lim
        if rl.allow(self.client_address[0]):
            return True
        self._json(429, {"error": "rate limit exceeded", "code": "rate_limited",
                         "retry_after_s": rl.retry_after(self.client_address[0])})
        return False

    def _v1_ok(self) -> bool:
        """Bearer token or X-API-Key must match the generated key. Constant-time compare."""
        h = (self.headers.get("Authorization") or "").strip()
        tok = h[7:].strip() if h.lower().startswith("bearer ") else ""
        tok = tok or (self.headers.get("X-API-Key") or "").strip()
        want = api_key(create=True)
        return bool(tok) and hmac.compare_digest(tok, want)

    def _v1_401(self):
        self._json(401, {"error": {"message": "invalid api key: send Authorization: Bearer <key> "
                                              "or X-API-Key: <key>. The key is in chloe_api_key.txt "
                                              "beside chloe.py, and at GET /api/key.",
                                   "type": "invalid_request_error", "code": "invalid_api_key"}})

    def _owner_ok(self) -> bool:
        return self.app.owner_check((self.headers.get("X-Owner-Session") or "").strip())

    def _owner_401(self):
        self._json(401, {"error": "owner lock: unlock in the Admin tab",
                         "type": "owner_locked", "code": "owner_locked"})

    def _agents_run(self, body: dict):
        """One agent run, to Chloe's integration rulings.

        Owner-gated at the route. Root is DECLARED here (absolute, canonicalised); grant is
        read-only unless the caller explicitly elevates for THIS run (not sticky); the sandbox
        statement is generated from live config and returned with the summary; the ledger gets
        exactly one row per run with slot_wait_s.
        """
        try:
            mid = str(body.get("model") or "").strip()
            if mid not in self.app.langs:
                self._json(400, {"error": "unknown model: %s" % (mid or "(none)"),
                                 "code": "bad_model"})
                return
            brief = str(body.get("brief") or "").strip()
            if not brief:
                self._json(400, {"error": "a brief is required", "code": "no_brief"})
                return
            if len(brief) > 8000:
                self._json(400, {"error": "brief is too long (8000 chars max)",
                                 "code": "brief_too_long"})
                return
            cfg_root = (self.app.settings or {}).get("agent_root") or ""
            root, problem = agents.check_declared_root(cfg_root, body.get("root"))
            if root is None:
                self._json(400, {"error": problem, "code": "bad_root"})
                return
            want_write = bool(body.get("allow_write"))
            want_shell = bool(body.get("allow_shell"))
            # The grant is the tier ceiling the prompt advertises. `allow_shell` without the
            # shell tier would register a tool the model is never told about - which is
            # exactly the confusion the first E2E run exposed.
            if want_shell and agents.SHELL_ENABLED_AT_BUILD:
                grant = agents.TIER_SHELL
            elif want_write:
                grant = agents.TIER_WRITE
            else:
                grant = agents.TIER_READ
            # Owner rules: the settings' house rules, plus any this request adds. A malformed
            # rule refuses the RUN rather than silently running without it - an owner who
            # believes a rule is active when it is not is the worst outcome.
            rule_list = list((self.app.settings or {}).get("agent_rules") or [])
            rule_list += list(body.get("rules") or [])
            ruleset = agents.RuleSet(rule_list)
            if not ruleset.ok:
                self._json(400, {"error": "; ".join(ruleset.problems),
                                 "code": "bad_rules", "problems": ruleset.problems})
                return
            egress = bool((self.app.settings or {}).get("provider_enabled"))
            statement = agents.sandbox_statement(root, grant, egress)
            run_id = "run-%d" % int(time.time() * 1000)
            self._json(202, {"run_id": run_id, "state": "starting", "sandbox": statement,
                             "grant": grant, "rules": ruleset.public(),
                             "rules_fingerprint": ruleset.fingerprint()})
            # streaming-free run: the pane polls /api/agents/state for the record
            threading.Thread(target=self._agents_worker, daemon=True, args=(
                run_id, mid, brief, root, grant, statement, body, ruleset),
                name=run_id).start()
        except Exception as e:
            self._json(500, {"error": "%s: %s" % (type(e).__name__, e), "code": "agent_error"})

    def _persist_agent_run(self, run_id):
        """c-242: save the panel run record (todos/todo_state) to the state store; never breaks
        the run. persist_panel_record sets persisted true/false + persist_error on the record."""
        runs = getattr(self.app, "agent_runs", None) or {}
        rec = runs.get(run_id)
        store = getattr(self.app, "agent_panel_store", None)
        if rec is not None and store is not None:
            agentruns.persist_panel_record(store, rec)

    def _agents_worker(self, run_id, mid, brief, root, grant, statement, body, ruleset):
        """Run the agent off the request thread; publish the record for the pane."""
        runs = getattr(self.app, "agent_runs", None)
        if runs is None:
            runs = self.app.agent_runs = {}
        runs[run_id] = {"run_id": run_id, "state": "running", "summary": "",
                        "stop_reason": "", "sandbox": statement, "grant": grant,
                        "phase": "starting", "started": time.time(),
                        "updated": time.time(), "todos": [], "todo_state": "empty",
                        "persisted": False}
        self._persist_agent_run(run_id)

        def agent_todo(items, out):
            # c-233: live plan updates while the agent run is still going; c-242 persists the
            # record on every plan revision so the visible plan survives a restart.
            try:
                runs[run_id].update({
                    "todos": [dict(t) for t in (items or [])],
                    "todo_state": ("empty" if not items else
                                   ("all_done" if (out or {}).get("all_done") else "open")),
                    "updated": time.time()})
            except Exception:
                pass
            self._persist_agent_run(run_id)
        try:
            slot_wait_total = [0.0]
            gen = agents.make_generate_fn(self.app, mid,
                                          sampling=self.app.settings.get("sampling") or {},
                                          max_new=int(body.get("max_new") or 400),
                                          effort=str(body.get("effort") or "off"))
            wrapped = self._agents_gated_generate(gen, slot_wait_total)
            registry = agents.default_registry()
            # The door is only a door if it is attached to a run. Registering here means an
            # agent run can actually reach sandbox_exec - through the approval gate, and only
            # when the build has shell enabled.
            if agents.SHELL_ENABLED_AT_BUILD:
                # The approval wait must not outlive the run. Cap it by whatever is left of
                # the wall budget, so the owner's build cannot sit in "running" for the 900 s
                # default on a run that was only given a minute.
                _budget = float(body.get("wall_budget_s") or 120.0)
                agents.register_shell_tool(
                    registry, self.app.approval_registry, self.app.approval_queue,
                    run_id, str(root), on_request=self._agents_approval_requested,
                    approval_timeout_s=max(20.0, min(900.0, _budget)))
            runs[run_id].update({"phase": "decoding", "updated": time.time()})
            self._persist_agent_run(run_id)
            # c-228: one pre-write snapshot per run, stored in the agent state store (outside
            # every declarable root). write_isolation below is DERIVED from this object.
            snap = agents.WriteSnapshot(root, agents.checkpoints_dir(self.app.agent_state_dir) / run_id)
            try:
                run = agents.run_agent(run_id, wrapped, brief, registry,
                                       grant_tier=grant, root=str(root),
                                       shell_enabled=(grant == agents.TIER_SHELL),
                                       max_turns=int(body.get("max_turns") or 4),
                                       wall_budget_s=float(body.get("wall_budget_s") or 120.0),
                                       model_requested=mid, rules=ruleset, snapshot=snap,
                                       on_todo=agent_todo)
            finally:
                # c-229 item 6: save the manifest on EVERY exit (exception included) so captured
                # backups are never orphaned by a crashed run; prune also reclaims orphans.
                try:
                    _cdir, _cman = agents.save_checkpoint(
                        self.app.agent_state_dir, run_id, snap,
                        meta={"model_requested": mid, "grant": grant, "brief": brief[:200]})
                    runs[run_id]["checkpoint"] = {
                        "id": run_id, "files": _cman.get("count"),
                        "blob_bytes": _cman.get("total_bytes"),
                        "manifest_bytes": (_cdir / "manifest.json").stat().st_size}
                except Exception as _ce:
                    runs[run_id]["checkpoint_error"] = "%s: %s" % (type(_ce).__name__, _ce)
            row = agents._run_usage_row(run, statement, slot_wait_total[0],
                                        False, BUILD_ID, settings.USAGE_LOG)
            policy_values = {"grant": grant, "root": str(root),
                             "rules_fingerprint": ruleset.fingerprint(),
                             "protected_table": agents.protected_table_hash(),
                             "write_isolation": "direct+snapshot" if snap is not None else "direct",
                             "provider_egress": bool((self.app.settings or {}).get(
                                 "provider_enabled"))}
            # A run that stopped for an approval is PARKED, not lost (Chloe's step 1). The
            # record keeps the transcript and a prefix hash so it can be resumed from the
            # pending call without replaying side effects.
            if run.stop_reason in ("approval_timeout", "approval_required") or (
                    run.error or "").startswith("approval"):
                try:
                    pending = None
                    for r in reversed(run.results):
                        if (r.result or {}).get("request_id"):
                            pending = r.result["request_id"]
                            break
                    agentruns.park(self.app.run_store, run_id,
                                   run.transcript_messages(),
                                   pending, sandbox=statement, policy=policy_values,
                                   meta={"stop_reason": run.stop_reason,
                                         "model_requested": mid, "brief": brief})
                except Exception as _pe:
                    runs[run_id]["park_error"] = "%s: %s" % (type(_pe).__name__, _pe)
            _rd = run.as_dict()
            runs[run_id].update({"state": "done" if run.stop_reason == "done" else "stopped",
                                 "reason": run.stop_reason,
                                 "summary": run.summary, "stop_reason": run.stop_reason,
                                 "elapsed_s": round(run.elapsed_s, 2),
                                 "turns": run.turns, "calls": [c.as_dict() for c in run.calls],
                                 "results": [r.as_dict() for r in run.results],
                                 "todos": _rd.get("todos") or [],
                                 "todo_state": _rd.get("todo_state") or "empty",
                                 "usage": row})
            self._persist_agent_run(run_id)
        except BaseException as e:
            # Print as well as record. A silent daemon thread turns a crash into an apparent
            # hang: the pane shows 'queued' forever and the log is empty.
            import traceback as _tb
            _tb.print_exc()
            runs[run_id].update({"state": "error", "stop_reason": "agent_error",
                                 "summary": "the agent run failed: %s: %s"
                                            % (type(e).__name__, e),
                                 "traceback": _tb.format_exc()[-2000:]})
            self._persist_agent_run(run_id)

    def _agents_approval_requested(self, request_id, payload):
        """Called the moment a command parks. Publish it so the owner can SEE it waiting:
        a pending request that nobody is told about is the unanswerable prompt Chloe warned
        against, even though it is on disk."""
        try:
            rec = dict(payload)
            rec.setdefault("run_id", None)
            pending = self.app.agent_pending = getattr(self.app, "agent_pending", {})
            pending[request_id] = rec
            self.app.audit_chain.append({"action": "approval_requested", "id": request_id,
                                         "command": rec.get("command"),
                                         "run_id": rec.get("run_id"),
                                         "why": rec.get("why")})
        except Exception:
            pass

    def _agents_gated_generate(self, gen, slot_wait_total):
        """Wrap generate() so every agent turn takes the decode slot first (chat priority).

        The wait each turn spends queued is accumulated into slot_wait_total, so the run's
        ledger row carries the real contention figure instead of a zero.
        """
        arb = self.app.arbiter

        def gated(prompt):
            with arb.agent_turn(poll_s=0.15, give_up_after=900.0) as waited:
                slot_wait_total[0] += float(waited or 0.0)
                return gen(prompt)
        return gated

    def _agent_grants_report(self):
        """`always` grants with first-seen, proposing run and COMPUTED unused marking.

        The registry stores key -> {argv, cwd, env}; the audit chain knows when each was
        granted and by which run. "Unused" is derived from the audit trail at render time,
        because a stored flag goes stale the moment the grant is first used.
        """
        reg = self.app.approval_registry
        granted, used = {}, set()
        try:
            if self.app.audit_chain.path.is_file():
                with open(self.app.audit_chain.path, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        act = rec.get("action")
                        if act == "approval_answer" and rec.get("decision") == "always":
                            key = ((rec.get("command") or {}).get("key")
                                   or rec.get("key") or "")
                            if key:
                                granted.setdefault(key, {"first_seen": rec.get("t"),
                                                         "run_id": rec.get("run_id")})
                        elif act == "command_ran":
                            if rec.get("key"):
                                used.add(rec["key"])
        except OSError:
            pass
        out = []
        for key in reg.always_keys():
            parts = (reg._always.get(key) or {})
            meta = granted.get(key) or {}
            out.append({"key": key, "argv": parts.get("argv"), "cwd": parts.get("cwd"),
                        "first_seen": meta.get("first_seen"),
                        "proposing_run": meta.get("run_id"), "unused": key not in used})
        return {"grants": out, "count": len(out),
                "unused_count": sum(1 for g in out if g["unused"]),
                "shell": agents.shell_mode()}

    def _require_owner(self) -> bool:
        if self._owner_ok():
            return True
        self._owner_401()
        return False

    def _client_label(self) -> str:
        return (self.headers.get("X-Chloe-Client") or
                self.headers.get("User-Agent") or "")[:100]

    def _srv_port(self) -> int:
        try:
            return int(self.server.server_address[1])
        except Exception:
            return 8377

    def do_GET(self):
        if not self._origin_ok():
            self._json(403, {"error": "Host not allowed"})
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/api/agents/state":
            if not self._require_owner():
                return
            self._json(200, {"slot": agents.slot_wait_report(self.app.arbiter),
                             "runs": list(getattr(self.app, "agent_runs", {}).values())[-20:]})
            return
        if path == "/api/agents/approvals":
            if not self._require_owner():
                return
            pend = self.app.approval_queue.list_pending()
            self._json(200, {"pending": pend, "count": len(pend),
                             "ttl_s": self.app.approval_queue.ttl_s,
                             "state_dir": str(self.app.agent_state_dir),
                             "state_info": self.app.agent_state_info})
            return
        if path == "/api/agents/grants":
            if not self._require_owner():
                return
            self._json(200, self._agent_grants_report())
            return
        if path == "/api/agents/runs":
            if not self._require_owner():
                return
            parked = self.app.run_store.list_runs(state=agentruns.PARKED)
            stale = self.app.run_store.list_runs(state="stale_resume")
            self._json(200, {"parked": parked, "stale": stale,
                             "parked_count": len(parked), "stale_count": len(stale),
                             "store": str(self.app.run_store.dir)})
            return
        if path == "/api/agent/checkpoints":
            if not self._require_owner():
                return
            self._json(200, {"checkpoints": agents.list_checkpoints(self.app.agent_state_dir),
                             "state_dir": str(self.app.agent_state_dir),
                             "keep_runs": agents.CHECKPOINT_KEEP_RUNS,
                             "max_bytes": agents.CHECKPOINT_MAX_BYTES})
            return
        if path == "/api/agent/checkpoint":
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            cid = (q.get("id") or [""])[0].strip()
            if not cid:
                self._json(400, {"error": "id is required", "code": "no_id"})
                return
            d = agents.checkpoint_detail(self.app.agent_state_dir, cid)
            if d is None:
                self._json(404, {"error": "no such checkpoint", "code": "no_checkpoint"})
                return
            self._json(200, d)
            return
        if path == "/api/agent/verify/run":
            # c-231 V: read the persisted verify records (owner-only in v1; the agent reads
            # the run files directly and has no tool that invokes a run).
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            vid = (q.get("id") or [""])[0].strip()
            if vid:
                rec = verifyrun.get_verify_run(self.app.agent_state_dir, vid)
                if rec is None:
                    self._json(404, {"error": "no such verify run", "code": "no_verify_run"})
                    return
                self._json(200, rec)
                return
            self._json(200, verifyrun.list_verify_runs(self.app.agent_state_dir))
            return
        path = self.path.split("?")[0]
        if path == "/" or path == "/index.html":
            page = self.web / "index.html"
            if page.is_file():
                self._send(200, page.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"web/index.html missing", "text/plain")
        elif path == "/api/state":
            self._json(200, self.app.state())
        elif path == "/api/owner/state":
            st = self.app.owner_state()
            st["session_valid"] = self._owner_ok()
            st["seconds_left"] = self.app.owner_session_seconds_left(
                (self.headers.get("X-Owner-Session") or "").strip())
            self._json(200, st)
        elif path == "/api/owner/audit":
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                n = int((q.get("n") or ["50"])[0])
            except ValueError:
                n = 50
            self._json(200, {"events": self.app.audit_tail(n)})
        elif path == "/api/owner/usage":
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                n = int((q.get("n") or ["200"])[0])
            except ValueError:
                n = 200
            rows, total = self.app.usage_rows(n)
            self._json(200, {"rows": rows, "total": total})
        elif path == "/api/owner/usage/trend":
            if not self._require_owner():
                return
            qt = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                days = int((qt.get("days") or ["14"])[0])
            except ValueError:
                days = 14
            self._json(200, self.app.usage_trend(days))
        elif path == "/api/owner/backup":
            if not self._require_owner():
                return
            bundle = self.app.data_backup()
            audit_event("data_backup", target="settings+transcript+usage",
                        result="ok", client=self._client_label())
            self._json(200, bundle)
        elif path == "/api/owner/cache":
            if not self._require_owner():
                return
            self._json(200, self.app.cache_health())
        elif path == "/api/metrics":
            full = "full=1" in self.path
            self._json(200, self.app.metrics(full=full))
        elif path == "/api/hw":
            self._json(200, self.app.hw())
        elif path == "/api/transcript":
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                n = int((q.get("n") or ["200"])[0])
            except ValueError:
                n = 200
            self._json(200, {"turns": self.app.transcript(limit=n)})
        elif path == "/api/project":
            if not self._require_owner():
                return
            # Review panel: what is in the project. Read-only, never writes.
            try:
                q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
                root = _project_root((q.get("root") or [""])[0])
                scan = _project_scan(root)
                f = (q.get("file") or [""])[0]
                if f:
                    scan["outline"] = _project_outline(root, f)
                dq = (q.get("deps") or [""])[0]
                if dq:
                    # Comma-separated supplied files -> cross-file dependency findings.
                    rels = [x for x in dq.split("|") if x.strip()]
                    idx = _project_index_cached(root, scan["files"])
                    scan["deps"] = _project_deps(root, rels, idx)
                fl = (q.get("open") or [""])[0]
                if fl:
                    scan["opened"] = _project_file(
                        root, fl,
                        int((q.get("start") or ["1"])[0] or 1),
                        int((q.get("limit") or ["400"])[0] or 400))
                self._json(200, scan)
            except (ValueError, OSError) as e:
                self._json(400, {"error": str(e)})
        elif path == "/api/about":
            self._json(200, self.app.about())
        elif path == "/api/onboarding":
            self._json(200, self.app.onboarding_payload(port=self._srv_port()))
        elif path == "/api/doctor":
            if not self._require_owner():
                return
            self._json(200, onboarding.doctor(self.app, port=self._srv_port()))
        elif path == "/api/settings":
            self._json(200, self.app.settings)
        elif path == "/api/key":
            if not self._require_owner():
                return
            k = api_key(create=True)
            audit_event("key_view", target=API_KEY_FILE.name, result="ok",
                        client=self._client_label())
            self._json(200, {"key": k, "header": "Authorization: Bearer " + k,
                             "source": ("env:CHLOE_API_KEY" if (os.environ.get("CHLOE_API_KEY") or "").strip()
                                        else API_KEY_FILE.name),
                             "base": "http://%s/v1" % (self.headers.get("Host") or "127.0.0.1:8377"),
                             "model": (self.app.state().get("models") or [{}])[0].get("id", "")})
        elif path == "/api/provider/key/status":
            if not self._require_owner():
                return
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if q.get("provider"):
                self._json(200, providers.key_status(str(q["provider"][0]).lower()))
                return
            pids = sorted({(m.get("provider") or {}).get("id") or "hf"
                           for m in self.app.cfg["models"] if m.get("provider")})
            self._json(200, {"providers": {p: providers.key_status(p) for p in pids}})
        elif path == "/v1/models":
            if not self._v1_ok():
                return self._v1_401()
            st = self.app.state()
            self._json(200, {"object": "list", "data": [
                {"id": m["id"], "object": "model", "owned_by": "chloe",
                 "loaded": bool(st["engine"]["alive"] and st["engine"]["model"] == m["id"])}
                for m in st["models"]]})
        elif path == "/api/log":
            if not self._require_owner():
                return
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            n = 60
            for part in qs.split("&"):
                if part.startswith("n="):
                    try:
                        n = max(1, min(500, int(part[2:])))
                    except ValueError:
                        pass
            tail = self.app.engine.tail_log(n) if self.app.engine else []
            self._json(200, {"lines": tail})
        else:
            self._static(path)

    def _static(self, path: str):
        """Serve files under web/ (fonts, css, js, vendor). No path escapes."""
        rel = path.lstrip("/")
        target = (self.web / rel).resolve()
        try:
            target.relative_to(self.web.resolve())
        except ValueError:
            self._send(404, b"not found", "text/plain")
            return
        if target.is_file():
            ctype = self.STATIC_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self._send(200, target.read_bytes(), ctype)
        else:
            self._send(404, b"not found", "text/plain")

    def _origin_ok(self) -> bool:
        """Only answer requests addressed to the loopback names we serve.

        Stops DNS-rebinding (an attacker hostname resolving to 127.0.0.1) and
        gives the Content-Type check below something to stand on.
        """
        host = (self.headers.get("Host") or "").strip().lower()
        if not host:
            return True
        host = host.rsplit(":", 1)[0].strip("[]")
        return host in ("127.0.0.1", "localhost", "::1")

    def do_HEAD(self):
        """Same headers as GET, no body (BaseHTTPRequestHandler has no default)."""
        self._head_only = True
        try:
            self.do_GET()
        finally:
            self._head_only = False

    def _not_allowed(self):
        # one shape for every unsupported verb: 405 + Allow, never the stdlib's
        # bare 501 "Unsupported method", which tells a client nothing
        self.send_response(405)
        self.send_header("Allow", "GET, HEAD, POST")
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_PUT = do_DELETE = do_PATCH = do_TRACE = do_OPTIONS = _not_allowed

    def do_POST(self):
        path = self.path.split("?")[0]
        if not self._origin_ok():
            self._json(403, {"error": "Host not allowed"})
            return
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            # A cross-site page can only send "simple" requests; requiring JSON
            # forces a CORS preflight, which this server never answers.
            self._json(415, {"error": "Content-Type must be application/json"})
            return
        try:
            body = self._read_json(64 * 1024 * 1024 if path == "/api/owner/restore" else 4 * 1024 * 1024)
            if path == "/api/owner/unlock":
                token = str(body.get("token") or "")
                session = self.app.owner_unlock(token)
                if session:
                    audit_event("owner_unlock", target="owner lock", result="ok",
                                client=self._client_label())
                    self._json(200, {"session": session, "idle_s": OWNER_IDLE_S,
                                     "locked": False})
                else:
                    audit_event("owner_unlock", target="owner lock", result="denied",
                                client=self._client_label())
                    self._json(401, {"error": "invalid owner token",
                                     "type": "owner_locked", "code": "owner_locked"})
            elif path == "/api/owner/lock":
                if not self._require_owner():
                    return
                sess = (self.headers.get("X-Owner-Session") or "").strip()
                self.app.owner_lock(sess)
                audit_event("owner_lock", target="owner lock", result="ok",
                            client=self._client_label())
                self._json(200, self.app.owner_state())
            elif path == "/api/owner/archive":
                if not self._require_owner():
                    return
                target = str(body.get("target") or "").strip().lower()
                before = self.app.owner_state().get("counts")
                archived = self.app.archive_data(target)
                after = self.app.owner_state().get("counts")
                audit_event("data_archive", target=target, before=before, after=after,
                            result="ok", client=self._client_label())
                self._json(200, {"archived": archived, "counts": after})
            elif path == "/api/owner/reset_conv":
                # Chloe's Q2 ruling: the harness must be able to say "this conversation is fresh"
                # through the PRODUCT, not by poking conv_turns. Owner-gated because it mutates
                # per-conversation state that telemetry cadence depends on.
                if not self._require_owner():
                    return
                conv = str(body.get("conversation_id") or "").strip()
                if not conv:
                    self._json(400, {"error": "conversation_id required"})
                    return
                before = self.app.reset_conv(conv)
                after = int(self.app.conv_turns.get(conv, 0))
                audit_event("conv_reset", target=conv, before=before, after=after,
                            result="ok", client=self._client_label())
                self._json(200, {"conversation_id": conv, "before": before, "after": after})
            elif path == "/api/owner/restore":
                if not self._require_owner():
                    return
                bundle = body.get("bundle")
                if not isinstance(bundle, dict):
                    bundle = body
                before = self.app.owner_state().get("counts")
                restored = self.app.restore_data(bundle)
                after = self.app.owner_state().get("counts")
                audit_event("data_restore", target="settings+transcript+usage",
                            before=before, after=after, result="ok",
                            client=self._client_label())
                self._json(200, {"restored": restored, "counts": after})
            elif path == "/api/owner/kill":
                if not self._require_owner():
                    return
                before = self.app.owner_state()
                result = self.app.runtime_kill()
                after = self.app.owner_state()
                audit_event("runtime_kill", target="engine+generation",
                            before={"paused": before.get("paused"),
                                    "engine": result.get("before")},
                            after={"paused": after.get("paused"),
                                   "engine": result.get("after")},
                            result="ok", client=self._client_label())
                self._json(200, {"ok": True, **result, "owner": after})
            elif path == "/api/owner/resume":
                if not self._require_owner():
                    return
                self.app.set_paused(False)
                audit_event("runtime_resume", target="generation pause",
                            result="ok", client=self._client_label())
                self._json(200, {"ok": True, "paused": False,
                                 "owner": self.app.owner_state()})
            elif path == "/api/owner/restart":
                if not self._require_owner():
                    return
                before = self.app.owner_state()
                result = self.app.stop_engine()
                audit_event("server_restart", target=Path(sys.argv[0]).name,
                            before={"paused": before.get("paused"),
                                    "engine": result.get("before")},
                            after={"paused": "cleared on restart",
                                   "engine": result.get("after")},
                            result="scheduled", client=self._client_label())
                self._json(200, {"ok": True, "restarting": True,
                                 "paused_after_restart": False,
                                 "engine": result.get("after")})
                threading.Timer(0.8, _restart_process).start()
            elif path == "/api/start":
                if not self._require_owner():
                    return
                mid = body.get("model", "")
                before = self.app.state().get("engine")
                self.app.ensure_engine(mid)
                audit_event("engine_start", target=str(mid), before=before,
                            after=self.app.state().get("engine"), client=self._client_label())
                self._json(200, self.app.state())
            elif path == "/api/compress":
                # Fold the middle of a long chat into a summary and hand back the new
                # message list. Non-destructive: the caller decides whether to keep it.
                if self.app.paused:
                    self._json(503, {"error": "generation is paused by the owner kill switch",
                                     "type": "paused", "code": "paused"})
                    return
                mid = body.get("model") or getattr(self.app.engine, "model", "") or ""
                msgs = body.get("messages")
                if not isinstance(msgs, list) or not msgs:
                    raise ValueError("messages must be a non-empty list")
                self._json(200, self.app.compress(
                    mid, msgs,
                    keep_last=body.get("keep_last", 4),
                    effort=body.get("effort") or "off"))
            elif path == "/api/stop":
                if not self._require_owner():
                    return
                before = self.app.state().get("engine")
                if self.app.engine:
                    self.app.engine.stop()
                audit_event("engine_stop", target="engine", before=before,
                            after=self.app.state().get("engine"), client=self._client_label())
                self._json(200, self.app.state())
            elif path == "/api/stopgen":
                # Emergency stop stays available while locked: stopping work is safer
                # than making the owner unlock before they can stop a bad generation.
                if self.app.engine:
                    self.app.engine.request_stop()
                self._json(200, {"ok": True})
            elif path == "/api/settings":
                if not self._require_owner():
                    return
                before = dict(self.app.settings)
                saved = self.app.save_settings(body)
                audit_event("settings_save", target=settings.SETTINGS_PATH.name,
                            before=before, after=saved, client=self._client_label())
                self._json(200, saved)
            elif path == "/api/owner/setup_unlock":
                # First-run convenience (Chloe's request, 2026-12-16): the setup card on the
                # local page unlocks with the token that lives on this same PC, so the user
                # never has to find or paste it. Loopback-only: the owner lock is a local
                # authority gate, not an OS boundary, and this endpoint cannot be reached
                # from another host (Host header is already pinned to loopback above).
                host = (self.headers.get("Host") or "")
                if not (host.startswith("127.0.0.1") or host.startswith("localhost")):
                    self._json(403, {"error": "setup_unlock is loopback-only",
                                     "code": "loopback_only"})
                    return
                sess = self.app.owner_unlock(owner_token(create=True))
                if not sess:
                    self._json(500, {"error": "could not open a local owner session"})
                    return
                audit_event("owner_setup_unlock", target="setup-card", result="ok",
                            client=self._client_label())
                self._json(200, {"session": sess})
            elif path == "/api/provider/key":
                if not self._require_owner():
                    return
                action = str(body.get("action") or "set").lower()
                pid = str(body.get("provider") or "hf").strip().lower()
                try:
                    if action == "clear":
                        existed = providers.clear_key(pid)
                        audit_event("provider_key_clear", target=providers._blob_path(pid).name,
                                    result="ok", client=self._client_label())
                        self._json(200, {"cleared": existed, "provider": pid})
                    else:
                        info = providers.set_key(str(body.get("token") or ""), pid)
                        audit_event("provider_key_set", target=providers._blob_path(pid).name,
                                    result="ok", after={"fp": info["fp"], "len": info["len"]},
                                    client=self._client_label())
                        self._json(200, {"set": True, "provider": pid, "fp": info["fp"],
                                         "len": info["len"]})
                except providers.ProviderError as e:
                    self._json(400, e.as_dict())
            elif path == "/api/agents/run":
                if not self._require_owner():
                    return
                self._agents_run(body)
            elif path == "/api/agents/approvals/answer":
                if not self._require_owner():
                    return
                rid = str(body.get("id") or "").strip()
                decision = str(body.get("decision") or "").strip()
                if not rid:
                    self._json(400, {"error": "id is required", "code": "no_id"})
                    return
                if decision not in agents.APPROVAL_DECISIONS:
                    self._json(400, {"error": "decision must be one of %s"
                                              % ", ".join(agents.APPROVAL_DECISIONS),
                                     "code": "bad_decision"})
                    return
                try:
                    rec = self.app.approval_queue.answer(rid, decision, answered_by="owner")
                except ValueError as e:
                    self._json(400, {"error": str(e), "code": "bad_decision"})
                    return
                try:
                    self.app.audit_chain.append({"action": "approval_answer", "id": rid,
                                                 "decision": decision})
                except Exception:
                    pass
                self._json(200, rec)
            elif path == "/api/agents/grants/revoke":
                if not self._require_owner():
                    return
                key = str(body.get("key") or "").strip()
                if not key:
                    self._json(400, {"error": "key is required", "code": "no_key"})
                    return
                self.app.approval_registry.revoke_always(key)
                try:
                    self.app.audit_chain.append({"action": "grant_revoked", "key": key})
                except Exception:
                    pass
                self._json(200, {"revoked": key,
                                 "remaining": len(self.app.approval_registry.always_keys())})
            elif path == "/api/agents/runs/resume":
                if not self._require_owner():
                    return
                rid = str(body.get("run_id") or "").strip()
                # The stale check must actually RUN. Passing no current transcript meant a
                # diverged run resumed with 200 - caught by test_resume_http, not by reading.
                rec0 = self.app.run_store.load(rid)
                current = (rec0 or {}).get("messages") if rec0 else None
                ok, code, rec = agentruns.resume_ready(self.app.run_store, rid,
                                                       current_messages=current)
                if not ok:
                    self._json(404 if code == "no_such_run" else 409,
                               {"error": "cannot resume: %s" % code, "code": code,
                                "run": rec})
                    return
                # The decision is recorded, the run is marked resumed, and the resumed prompt
                # appends the tool result BYTE-IDENTICALLY so the prefix cache still hits.
                decision = str(body.get("decision") or "once")
                text = body.get("tool_result")
                msgs = agentruns.resume_prompt(rec, text if isinstance(text, str) else "")
                rec.update({"state": "resumed", "resumed_at": time.time(),
                            "resume_decision": decision,
                            "messages": msgs,
                            "prefix_hash": agentruns.prefix_hash(msgs)})
                self.app.run_store.save(rec)
                try:
                    self.app.audit_chain.append({"action": "run_resumed", "run_id": rid,
                                                 "decision": decision})
                except Exception:
                    pass
                self._json(200, {"run_id": rid, "state": "resumed", "messages": len(msgs),
                                 "prefix_hash": rec["prefix_hash"]})
            elif path == "/api/agent/checkpoint/restore":
                if not self._require_owner():
                    return
                cid = str(body.get("id") or "").strip()
                if not cid:
                    self._json(400, {"error": "id is required", "code": "no_id"})
                    return
                runs = getattr(self.app, "agent_runs", {}) or {}
                if agents.any_run_active(runs):
                    self._json(409, {"error": "an agent run is active; restore refused",
                                     "code": "busy"})
                    return
                files = body.get("files")
                if files is not None and not isinstance(files, list):
                    self._json(400, {"error": "files must be a list", "code": "bad_files"})
                    return
                res = agents.restore_checkpoint(self.app.agent_state_dir, cid,
                                                files=files, force=bool(body.get("force")))
                if res.get("code") == "no_checkpoint":
                    self._json(404, res)
                    return
                try:
                    self.app.audit_chain.append({
                        "action": "checkpoint_restore", "id": cid,
                        "force": bool(body.get("force")), "ok": bool(res.get("ok")),
                        "restored": len(res.get("restored") or []),
                        "deleted": len(res.get("deleted") or []),
                        "drifted": len(res.get("drifted") or []),
                        "unchanged": len(res.get("unchanged") or [])})
                except Exception:
                    pass
                self._json(200 if res.get("ok") or res.get("code") == "drift" else 409, res)
            elif path == "/api/agent/checkpoint/prune":
                if not self._require_owner():
                    return
                dry = bool(body.get("dry_run"))
                runs = getattr(self.app, "agent_runs", {}) or {}
                protect = [rid for rid, v in runs.items() if (v or {}).get("state") == "running"]
                try:
                    parked = [r.get("run_id") for r in self.app.run_store.list_runs()
                              if r.get("run_id")]
                    protect.extend(parked)
                except Exception:
                    pass
                try:
                    keep = int(body.get("keep_runs") or agents.CHECKPOINT_KEEP_RUNS)
                    maxb = int(body.get("max_bytes") or agents.CHECKPOINT_MAX_BYTES)
                except (TypeError, ValueError):
                    self._json(400, {"error": "keep_runs/max_bytes must be integers",
                                     "code": "bad_prune_args"})
                    return
                res = agents.prune_checkpoints(self.app.agent_state_dir, keep_runs=keep,
                                               max_bytes=maxb, dry_run=dry, protect_ids=protect)
                if not dry:
                    try:
                        self.app.audit_chain.append({
                            "action": "checkpoint_prune", "pruned": len(res.get("pruned") or []),
                            "manifest_bytes_freed": res.get("manifest_bytes_freed"),
                            "blob_bytes_freed": res.get("blob_bytes_freed")})
                    except Exception:
                        pass
                self._json(200, res)
            elif path == "/api/agent/verify/run":
                # c-231 V: owner-only; the agent may read the persisted record but not invoke.
                if not self._require_owner():
                    return
                root = str(body.get("root") or "").strip()
                if not root:
                    self._json(400, {"error": "root is required", "code": "bad_root"})
                    return
                rid = body.get("recipe_id")
                try:
                    rec = verifyrun.run_verify(root, recipe_id=rid,
                                               state_dir=self.app.agent_state_dir)
                except verifyrun.VerifyError as e:
                    self._json(400, {"error": e.message, "code": e.code})
                    return
                try:
                    self.app.audit_chain.append({
                        "action": "verify_run", "id": rec.get("id"),
                        "root": rec.get("root"), "status": rec.get("status"),
                        "code": rec.get("code"),
                        "recipe_kind": (rec.get("recipe") or {}).get("kind")})
                except Exception:
                    pass
                self._json(200, rec)
            elif path == "/api/models/import":
                if not self._require_owner():
                    return
                folder = str(body.get("folder") or "").strip()
                try:
                    found = localmodels.find_ggufs(folder)
                except localmodels.LocalError as e:
                    self._json(400, {"error": str(e), "code": "local_model_error"})
                    return
                if not found:
                    self._json(400, {"error": "no .gguf under that folder",
                                     "code": "local_model_error"})
                    return
                exe = HERE / "runtime" / "llamacpp" / "llama-server.exe"
                if not exe.is_file():
                    exe = HERE.parent / "runtime" / "llamacpp" / "llama-server.exe"
                entries = []
                for f in found:
                    slug = re.sub(r"[^a-z0-9]+", "-", f["name"].lower()).strip("-")[:40]
                    entries.append({
                        "id": "local-" + slug, "name": "Local: " + f["name"],
                        "note": "Imported from %s" % folder,
                        "engine": None, "args": None,
                        "launcher": {"exe": str(exe), "gguf": f["path"],
                                     "ctx": int(body.get("ctx") or 8192)},
                        "provider": {"type": "openai", "id": "local",
                                     "base_url": "http://127.0.0.1:8401/v1", "model": "local",
                                     "label": "local"},
                        "tokenizer": None, "tokenizer_gguf": None})
                local_path = HERE / "models.local.json"
                merged = []
                if local_path.is_file():
                    try:
                        merged = json.loads(local_path.read_text(encoding="utf-8")) or []
                    except ValueError:
                        merged = []
                # The id is the identity: a re-import of the same slug replaces the old entry.
                # (It used to key on the gguf path, which let two paths for one file leave two
                # entries with the same id; modelcfg.validate_config rejects duplicate ids.)
                idx = {m.get("id"): k for k, m in enumerate(merged)}
                for e in entries:
                    k = idx.get(e["id"])
                    if k is not None:
                        merged[k] = e
                    else:
                        idx[e["id"]] = len(merged)
                        merged.append(e)
                _atomic_write_json(local_path, merged)
                self.app.cfg["models"] = [
                    m for m in self.app.cfg["models"]
                    if not str(m.get("id", "")).startswith("local-")] + merged
                audit_event("model_import", target=folder, result="ok",
                            after={"models": [e["id"] for e in entries]},
                            client=self._client_label())
                self._json(200, {"imported": entries, "llama_server": str(exe)})
            elif path == "/api/onboarding":
                if not self._require_owner():
                    return
                self._json(200, self.app.onboarding_action(body, port=self._srv_port()))
            elif path == "/api/suggest":
                # c-208 next-prompt suggestion: one bounded prediction for the conversation's last
                # finished UI turn, only while the engine is idle on it.  A pull from the web UI
                # right after `done`; every ineligible case is 200 with suggestion null + a reason.
                conv = str(body.get("conversation_id") or "").strip()[:64]
                if not conv:
                    raise ValueError("conversation_id is required")
                self._json(200, self.app.suggest(conv, body.get("turn_id")))
            elif path == "/api/generate":
                if not self._rate_ok():
                    return
                if self.app.paused:
                    self._json(503, {"error": "generation is paused by the owner kill switch",
                                     "type": "paused", "code": "paused"})
                    return
                self._stream_generate(body)
            elif path == "/api/key/rotate":
                if not self._require_owner():
                    return
                if (os.environ.get("CHLOE_API_KEY") or "").strip():
                    audit_event("key_rotate", target=API_KEY_FILE.name,
                                result="refused_env", client=self._client_label())
                    self._json(409, {"error": "CHLOE_API_KEY is set in the environment; "
                                              "file rotation cannot revoke it. Unset it and restart."})
                else:
                    rotate_api_key()
                    audit_event("key_rotate", target=API_KEY_FILE.name,
                                before={"key": "***"}, after={"key": "***"},
                                client=self._client_label())
                    self._json(200, {"key": api_key(create=True)})
            elif path == "/v1/chat/completions":
                if not self._v1_ok():
                    return self._v1_401()
                if not self._rate_ok():
                    return
                if self.app.paused:
                    self._json(503, {"error": {"message": "generation is paused by the owner kill switch",
                                               "type": "server_error", "code": "paused"}})
                    return
                self._v1_chat(body)
            else:
                self._send(404, b"not found", "text/plain")
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except KeyError:
            self._json(404, {"error": "unknown model"})
        except RuntimeError as e:
            self._json(500, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def _stream_generate(self, body: dict):
        # A verifier driving the server sends X-Chloe-Test: 1 so its probes do not become
        # transcript entries. Without this, "Say OK" and "Write 300 words about the sea"
        # end up looking like a conversation the owner had.
        # PER-REQUEST, not a machine-wide flag. Setting it on the app meant a probe that
        # overlapped a real turn silenced that turn, because the flag was read when the turn
        # FINISHED - and the reverse could record a probe. Proven by verify/transcript_race.py.
        skip_transcript = (self.headers.get("X-Chloe-Test") == "1")
        # Ruling 3: the transport names itself. Anything unrecognised records as
        # unknown rather than being attributed to the owner.
        caller = caller_of(self, body)
        # Which conversation this turn belongs to, so telemetry and the turn counter
        # describe THIS chat rather than whichever turn finished last on the machine.
        # Optional: an older client that sends nothing keeps the previous global behaviour.
        conv = (str(body.get("conversation_id") or "").strip()[:64]) or None
        eng = self.app.engine
        need_queue = False
        # c-208: a next-prompt prediction on the engine is never allowed to hold a real send. STOP it
        # and wait (bounded) for the slot, rather than queueing the user's message behind a guess.
        if eng and eng.busy and eng.alive() and getattr(eng, "suggesting", False):
            eng.request_stop()
            _tp = time.time()
            while eng.busy and eng.alive() and time.time() - _tp < 2.0:
                time.sleep(0.05)
        if eng and eng.busy and eng.alive():
            if body.get("interrupt"):
                eng.request_stop()
            else:
                # A second send used to come back 409 the instant the engine was
                # busy: a hard stop for the user. Queue it instead - the reply is
                # worth waiting for, and the pane can show the position.
                need_queue = True
        mid = body.get("model") or (eng.model_id if eng and eng.model_id else "") \
            or self.app.cfg["models"][0]["id"]
        try:
            self.app.model(mid)
        except KeyError:
            self._json(404, {"error": f"unknown model: {mid}"})
            return
        if (self.app.model(mid) or {}).get("provider"):
            return self._provider_generate(body, mid, self.app.model(mid))
        if (eng and eng.status == "starting" and eng.model_id != mid
                and not body.get("interrupt")):
            # don't let an idle request for another model abort someone's load
            self._json(409, {"error": f"engine is loading {eng.model_id}", "busy": True})
            return
        messages = body.get("messages") or []
        sampling = body.get("sampling") or {}
        max_new = int(body.get("max_new") or body.get("max_tokens") or 0)   # 0 = until done
        # `thinking` is accepted as an alias because the setting is named "thinking" in
        # the UI while the wire field is "effort". An unknown value used to be silently
        # replaced by the global default, so a client that sent "thinking":"off" got
        # effort=high and burned its whole budget on reasoning - three truncated replies
        # in one session, with no error anywhere. Refuse loudly instead.
        _raw_eff = body.get("effort", body.get("thinking"))
        if _raw_eff is None:
            effort = self.app.settings.get("thinking", "high")
        else:
            _e = str(_raw_eff).strip().lower()
            if _e not in EFFORTS:
                self._json(400, {"error": "effort must be one of " + ", ".join(EFFORTS)
                                          + " (got %r)" % (_raw_eff,)})
                return
            effort = _e
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def sse(event: str, data):
                chunk = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                self.wfile.write(chunk.encode("utf-8"))
                self.wfile.flush()

            if need_queue and eng is not None:
                # Wait our turn. Bounded: a stuck generation must not turn every
                # later request into a silent hang.
                self.app.waiters = int(getattr(self.app, "waiters", 0)) + 1
                waited = 0.0
                # Effective bound: the floor (measured longest generation + headroom) or the
                # validated queue_max_s setting, whichever is larger. The setting cannot be
                # written below the floor (_coerce_setting rejects it), and this max() is the
                # defence for a hand-edited settings file.
                qmax = max(QUEUE_MAX_S,
                           _safe_int((getattr(self.app, "settings", {}) or {}).get("queue_max_s"), 0))
                try:
                    while eng.busy and eng.alive() and waited < qmax:
                        sse("queued", {"position": int(getattr(self.app, "waiters", 1)),
                                       "waited_s": round(waited, 1),
                                       "model": eng.model_id})
                        time.sleep(1.0)
                        waited += 1.0
                finally:
                    self.app.waiters = max(0, int(getattr(self.app, "waiters", 1)) - 1)
                if eng.busy and eng.alive():
                    sse("error", {"message": "Chloe is still busy after %d s; try again."
                                  % int(waited)})
                    return

            # per-turn latency instrumentation (item 1+4 of the design review):
            # TTFT and the worst inter-token gap, measured where the tokens are sent
            t_start = time.time()
            timing = {"first": None, "prev": None, "gap": 0.0}
            # A request that starts with no engine pays the whole load before its first
            # token; that is honest end-to-end latency but it must be labelled, or a
            # 57 s TTFT looks like a decode problem.
            cold = not (eng and eng.alive() and eng.status == "ready")

            if not (eng and eng.alive() and eng.status == "ready"):
                sse("status", {"stage": "preparing", "model": mid})
            last_text = [""]
            # The rendered prompt ends *inside* an open think block
            # (<|im_start|>assistant\n thinking) for every level except "off", so
            # the first tokens are reasoning until the model emits </think>.
            # Starting in answer mode made that reasoning stream out as answer
            # text and then stripped the closing tag as "orphan residue".
            # A resumed turn carries answer text: the prompt already closed the think
            # block, so the router must start in answer mode or the continuation is
            # filed as reasoning and the user sees an empty reply.
            _resume = bool(str(body.get("prefix") or "").strip())
            think = {"in": ((effort if effort in EFFORTS else "high") != "off") and not _resume,
                     "chars": 0, "text": [], "answer": 0}
            buf = [""]

            TAGS = ("<think>", "</think>")
            SPECIAL_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>")

            def sse_token(text, thinking):
                if text:
                    if thinking:
                        think["text"].append(text)
                    else:
                        think["answer"] += len(text)
                    sse("token", {"text": text, "thinking": bool(thinking)})
                    now = time.time()
                    if timing["first"] is None:
                        timing["first"] = now - t_start
                    if timing["prev"] is not None:
                        timing["gap"] = max(timing["gap"], now - timing["prev"])
                    timing["prev"] = now

            def route(text):
                """Send text, split around <think>/</think> so the UI can style reasoning apart."""
                if not text:
                    return
                text = SPECIAL_RE.sub("", text)   # chat-markup tokens are never answer text
                if not text:
                    return
                if not think["in"]:
                    if TAGS[1] in text:
                        # An orphan </think> with no open tag in the stream is control
                        # residue (the template prefills the think skeleton) — never answer.
                        text = text.replace(TAGS[1], "")
                        if not text:
                            return
                    ix = text.find(TAGS[0])
                    if ix >= 0:
                        sse_token(text[:ix], False)
                        think["in"] = True
                        route(text[ix + len(TAGS[0]):])
                    else:
                        sse_token(text, False)
                else:
                    ix = text.find(TAGS[1])
                    if ix >= 0:
                        sse_token(text[:ix], True)
                        think["in"] = False
                        route(text[ix + len(TAGS[1]):])
                    else:
                        sse_token(text, True)
                        think["chars"] += len(text)
                        # NO mid-flight cut: flipping to answer mode here published
                        # the tail of a long reasoning run as the answer (seen in an
                        # export: "...Reply: RECOVERED." + "RECOVERED"). A pack that
                        # never closes is rescued at end of stream instead.

            def hold_split(s):
                """(emittable, held): held is the trailing part of s that could still grow into a tag."""
                for n in range(min(len(TAGS[0]), len(s)) - 1, 0, -1):
                    if any(t.startswith(s[-n:]) for t in TAGS):
                        return s[:-n], s[-n:]
                return s, ""

            _inc = {"n": 0}
            def on_token(ids):
                if NOOP_ONTOKEN:
                    return
                n = len(ids)
                if n <= _inc["n"]:
                    return
                # c-62 item 1: incremental decode — decode only the new tokens with a 2-token
                # overlap instead of the whole growing id list (was O(n^2)). The overlap text
                # is stripped by prefix; on any boundary shift (partial UTF-8 / BPE merge)
                # fall back to a full decode + diff.
                pn = _inc["n"]
                start = max(0, pn - 2)
                try:
                    seg = self.app.langs[mid].decode(ids[start:])
                    ov = self.app.langs[mid].decode(ids[start:pn]) if pn > start else ""
                except Exception:
                    seg, ov = "", ""
                if seg.startswith(ov):
                    delta = seg[len(ov):]
                    last_text[0] += delta
                else:
                    PUT_BLOCK["fallback"] = PUT_BLOCK.get("fallback", 0) + 1
                    text = self.app.langs[mid].decode(ids)
                    delta = text[len(last_text[0]):] if text.startswith(last_text[0]) else text
                    last_text[0] = text
                _inc["n"] = n
                if not delta:
                    return
                buf[0] += delta
                emit, buf[0] = hold_split(buf[0])
                route(emit)

            def on_status(s):
                m = re.match(r"PP (\d+) (\d+)", s)
                if m:
                    sse("status", {"stage": "prefill",
                                   "done": int(m.group(1)), "total": int(m.group(2))})
                elif s.startswith("load "):
                    sse("status", {"stage": "loading", "elapsed": int(s[5:] or 0)})
                elif s.startswith("fold "):
                    sse("status", {"stage": "folded", "folded": int(s[5:] or 0)})
                elif s.startswith("trim "):
                    sse("status", {"stage": "trimmed", "dropped": int(s[5:] or 0)})
                else:
                    sse("status", {"stage": "prefill", "detail": s})

            def _force_answer():
                # c-221: the answer rescue is a SECOND generate() call with its own generated-id
                # list starting at 0 (off re-render: a fresh prompt; C4 fallback: prompt + gen +
                # close). `_inc`, last_text and buf belong to the MAIN generation, so without
                # this reset on_token's `n <= _inc["n"]` guard swallows the rescue's first
                # _inc["n"] tokens: pre-c-220 lost the first 64 (stream started mid-answer),
                # c-220's shorter off prompt (85 ids vs _inc 96) lost ALL of it (answer_chars 0).
                # Flush the held tag fragment while still in think mode, then restart at 0.
                if buf[0]:
                    route(buf[0])
                    buf[0] = ""
                think["in"] = False
                _inc["n"] = 0
                last_text[0] = ""

            # `telemetry` and `notes` were accepted by this handler and then DROPPED:
            # every probe that asked for telemetry=False still got the block injected,
            # so "telemetry off" tests were silently testing telemetry on. Pass them.
            result = self.app.generate(mid, messages, sampling, max_new, effort,
                                       on_token, on_status,
                                       prefix=str(body.get("prefix") or ""),
                                       telemetry=body.get("telemetry"),
                                       notes=body.get("notes"),
                                       conv=conv,
                                       skip_transcript=skip_transcript,
                                       caller=caller,
                                       answer_rescue=bool(body.get("answer_rescue", True)),
                                       on_force_answer=_force_answer)
            try:
                with open(str(HERE / "verify" / "put_block.json"), "w", encoding="utf-8") as _pf:
                    json.dump(PUT_BLOCK, _pf)
            except Exception:
                pass
            if result.get("answer_rescued"):
                # Tell the client the reply was rescued, so "empty reply" never appears
                # again without an explanation beside it.
                # c-224 A1: the field is `continued_tokens` (tokens the continuation PRODUCED),
                # not a reserved budget, and it is passed through as recorded - absent stays
                # null rather than being coerced to 0.
                sse("answer_rescued", {"continued_tokens": result.get("continued_tokens"),
                                       "finish": result.get("finish")})
            if buf[0]:                      # flush a tag-fragment held at the end
                route(buf[0])
                buf[0] = ""
            truncated_thinking = False
            if not think["in"] and not think["answer"] and think["text"]:
                # It CLOSED its think block and then wrote nothing. Neither the budget
                # guard nor the rescue path covered this: the user got an empty bubble
                # after 5,088 tokens of reasoning and no explanation at all.
                truncated_thinking = True
                sse("truncated_in_thinking",
                    {"chars": len("".join(think["text"])), "reason": "no_answer_after_thinking",
                     "tokens": result.get("tokens"), "max_new": max_new})
            elif think["in"] and not think["answer"] and think["text"]:
                if result.get("finish") == "length":
                    # The budget ran out mid-thought. Passing that reasoning off as
                    # the answer was actively misleading: at effort=xhigh the model
                    # spent 2000 tokens deliberating, produced no answer, and the
                    # text arrived as if it were the reply.
                    truncated_thinking = True
                    sse("truncated_in_thinking",
                        {"chars": len("".join(think["text"])), "reason": "budget",
                         "tokens": result.get("tokens"), "max_new": max_new})
                else:
                    # Closed by the engine, not by the model: the whole reply really
                    # is reasoning. Hand it over so nothing is hidden.
                    sse("rescue", {"text": "".join(think["text"]),
                                   "chars": len("".join(think["text"]))})
            done_payload = dict(result)
            _st = dict(done_payload.get("stats") or {})
            _live = self.app.engine             # the engine captured above is None on a cold start
            _w = int(getattr(_live, "max_context", 0) or 0)
            _p = int(_st.get("prompt_tokens") or 0)
            _o = int(done_payload.get("tokens") or 0)
            done_payload["ttft_s"] = round(timing["first"] or 0.0, 3)
            done_payload["max_gap_ms"] = round(timing["gap"] * 1000.0, 1)
            done_payload["ctx"] = {"window": _w, "prompt": _p, "output": _o,
                                   "free": max(0, _w - _p - _o) if _w else 0}
            done_payload["cold"] = cold
            done_payload["gen_index"] = int(getattr(_live, "gens", 0))
            # "length" alone is ambiguous; say which limit actually ran out.
            # A breaker cut already knows why it stopped; do not let the generic reasoner
            # overwrite it with None (finish="loop_cut" is not "length").
            done_payload["stopped_by"] = (done_payload.get("stopped_by")
                                          or stop_reason(done_payload.get("finish"),
                                                         _o, _p, max_new, _w))
            # c-329: telemetry is SIDECAR-ONLY — never written into the prompt. `telemetry`
            # and `telemetry_text` both carry the line (built when telemetry is on and the
            # last message is a user turn); `telemetry_injected` is kept for compatibility
            # and is always False.
            done_payload["telemetry"] = getattr(self.app, "last_telemetry_text", "")
            done_payload["telemetry_injected"] = False
            done_payload["caller"] = str(result.get("caller") or getattr(self.app, "_caller", "") or "unknown")
            done_payload["request_id"] = result.get("request_id")
            done_payload["telemetry_text"] = getattr(self.app, "last_telemetry_text", "")
            done_payload["notes_words"] = int(getattr(self.app, "notes_words", 0))
            # the whole injected block, header included: what the prompt actually grew by
            done_payload["notes_block_words"] = int(getattr(self.app, "notes_block_words", 0))
            done_payload["truncated_in_thinking"] = truncated_thinking
            self.app.last_stats = {
                "finish": done_payload.get("finish"),
                "ttft_s": done_payload.get("ttft_s"),
                "tok_s": _st.get("decode_tok_s"),
                "ctx_used": _p + _o,
                "cache": round(float(_st.get("cache_hit_pct") or 0), 0),
                # the prompt cache is `reused`, and it needs its denominator or the
                # telemetry line cannot state a ratio honestly
                "reused": _st.get("reused"),
                "prompt_tokens": _st.get("prompt_tokens") or _p,
            }
            if conv:
                # Same figures, filed under the conversation that produced them. The global
                # copy above stays for clients that send no id.
                with self.app.conv_lock:
                    self.app.last_stats_by_conv[conv] = dict(self.app.last_stats)
                    while len(self.app.last_stats_by_conv) > self.app.CONV_STATE_MAX:
                        oldest = next(iter(self.app.last_stats_by_conv))
                        if oldest == conv:
                            break
                        self.app.last_stats_by_conv.pop(oldest, None)
            sse("done", done_payload)
        except (BrokenPipeError, ConnectionResetError):
            if self.app.engine:
                self.app.engine.request_stop()
        except RuntimeError as e:
            try:
                sse("error", {"message": str(e)})
            except Exception:
                pass
        except Exception as e:
            traceback.print_exc()
            try:
                sse("error", {"message": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
        finally:
            try:
                self.close()
            except Exception:
                pass


    # -- OpenAI-compatible API (for other local apps; loopback, no auth) -----
    def _v1_provider(self, body, mid, spec):
        """OpenAI-shaped non-streaming response for provider models. MVP cut: provider
        streaming on /v1 is refused explicitly, not silently downgraded."""
        app = self.app
        if not spec.get("launcher") and not app.settings.get("provider_enabled"):
            return self._json(403, {"error": {"message": "provider models are disabled",
                                              "type": "provider_disabled",
                                              "code": "provider_disabled"}})
        if body.get("stream"):
            return self._json(400, {"error": {"message": "provider streaming is not in the "
                                              "MVP; send stream=false or use /api/generate",
                                              "type": "invalid_request_error",
                                              "code": "provider_streaming_not_in_mvp"}})
        pid = (spec.get("provider") or {}).get("id") or "hf"
        key = ""
        if spec.get("launcher"):
            try:
                _port = localmodels.ensure(spec)
            except localmodels.LocalError as e:
                return self._json(503, {"error": {"message": str(e), "type": "local_model_error",
                                                  "code": "local_model_error"}})
            (spec.get("provider") or {})["base_url"] = "http://127.0.0.1:%d/v1" % _port
        try:
            if not key and pid != "local":
                key = providers.read_key(pid)
            client = providers.ProviderClient(spec.get("provider") or {})
            res = providers.chat_once(client, body.get("messages") or [], key,
                                      max_tokens=int(body.get("max_tokens") or 0))
        except providers.ProviderError as e:
            code = {"invalid_provider_key": 401, "provider_key_unreadable": 401,
                    "provider_rate_limited": 503, "provider_timeout": 504}.get(e.code, 502)
            return self._json(code, {"error": {"message": e.message, "type": e.code,
                                               "code": e.code}})
        obj = res.get("json") or {}
        obj["x_chloe"] = {"provider": "openai", "provider_model": client.model,
                          "measured_by": (spec.get("provider") or {}).get("label") or providers.STUB_LABEL,
                          "cache_fields": "not reported by provider"}
        self._json(200, obj)

    def _provider_generate(self, body, mid, spec):
        """One provider-model turn, streamed in the same SSE shape the UI parses.
        Engine-only fields are null and labelled - never fabricated (Chloe's rule)."""
        app = self.app
        pid = (spec.get("provider") or {}).get("id") or "hf"
        key = ""
        if spec.get("launcher"):
            # Local GGUF via llama-server: start/ensure the loopback server, then point the
            # adapter at the port it actually holds (it may not be the preferred one).
            try:
                _port = localmodels.ensure(spec)
            except localmodels.LocalError as e:
                return self._json(503, {"error": str(e), "type": "local_model_error",
                                        "code": "local_model_error"})
            (spec.get("provider") or {})["base_url"] = "http://127.0.0.1:%d/v1" % _port
        else:
            if not app.settings.get("provider_enabled"):
                return self._json(403, {"error": "provider models are disabled; enable "
                                        "provider_enabled in the Admin panel",
                                        "type": "provider_disabled",
                                        "code": "provider_disabled"})
            try:
                key = providers.read_key(pid)
            except providers.ProviderError as e:
                return self._json(400, e.as_dict())
        try:
            client = providers.ProviderClient(spec.get("provider") or {})
        except providers.ProviderError as e:
            return self._json(500, e.as_dict())
        messages = body.get("messages") or []
        sampling = body.get("sampling") or {}
        max_new = int(body.get("max_new") or body.get("max_tokens") or 0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def sse(event, data):
            line = "event: " + event + chr(10) + "data: " + json.dumps(data, ensure_ascii=False) + chr(10) + chr(10)
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        def on_delta(text):
            sse("token", {"text": text, "thinking": False})

        def on_thinking(text):
            sse("token", {"text": text, "thinking": True})

        try:
            sse("status", {"stage": "preparing", "model": mid, "provider": "openai"})
            t0 = time.time()
            res = providers.stream_chat(client, messages, key, sampling=sampling,
                                        max_tokens=max_new, on_delta=on_delta,
                                        on_thinking=on_thinking)
        except (BrokenPipeError, ConnectionAbortedError):
            return
        except providers.ProviderError as e:
            try:
                sse("error", e.as_dict())
            except Exception:
                pass
            return
        wall_s = time.time() - t0
        try:
            app._record_provider_usage(mid, spec, res, wall_s,
                                       body.get("conversation_id") or None)
        except Exception:
            pass
        usage = res.get("usage") or {}
        # Did the provider serve the model that was selected? Captured routing fields are
        # compared here; the verdict and a one-action alert ride on the done event.
        try:
            import agents as _agents
            _want = (spec.get("provider") or {}).get("model") or mid
            _verdict = _agents.check_routing(_want, res.get("reported_model"),
                                             res.get("reported_provider"),
                                             (spec.get("provider") or {}).get("expected_provider"))
            _alert = _agents.routing_alert(_verdict, mid, (spec.get("provider") or {}).get("id"))
        except Exception as _e:
            _verdict, _alert = {"verdict": "unverified", "reason": str(_e)[:120]}, None
        sse("done", {"finish": res.get("finish"), "tokens": res.get("chars"),
                     "ttft_s": res.get("ttft_s"), "max_gap_ms": res.get("max_gap_ms"),
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "output_tokens": usage.get("completion_tokens"),
                     "provider": "openai", "provider_id": pid, "provider_model": client.model,
                     "measured_by": (spec.get("provider") or {}).get("label") or providers.STUB_LABEL,
                     "reused": None, "read": None, "cache_hit_pct": None,
                     "cache_fields": "not reported by provider", "telemetry": "",
                     "routing": _verdict, "alert": _alert})

    def _v1_chat(self, body: dict):
        app = self.app
        eng0 = app.engine
        if eng0 and eng0.busy and eng0.alive():
            if body.get("interrupt"):
                eng0.request_stop()
            else:
                # Same queue as /api/generate, but silent: an OpenAI client cannot
                # parse our `queued` events, so we simply wait our turn. Still bounded
                # - past QUEUE_MAX_S this returns a proper OpenAI-shaped 503.
                waited = 0.0
                qmax = max(QUEUE_MAX_S,
                           _safe_int((getattr(app, "settings", {}) or {}).get("queue_max_s"), 0))
                while eng0.busy and eng0.alive() and waited < qmax:
                    time.sleep(0.25)
                    waited += 0.25
                if eng0.busy and eng0.alive():
                    self._json(503, {"error": {"message": "Chloe is still busy after %d s."
                                               % int(waited), "type": "engine_busy", "code": "busy"}})
                    return
        st = app.state()
        mid = body.get("model") or (st["engine"]["model"] if st["engine"]["alive"] else "") \
            or app.cfg["models"][0]["id"]
        try:
            app.model(mid)
        except KeyError:
            self._json(404, {"error": {"message": f"The model '{mid}' does not exist.",
                                       "type": "invalid_request_error", "code": "model_not_found"}})
            return
        if (app.model(mid) or {}).get("provider"):
            return self._v1_provider(body, mid, app.model(mid))
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list):
            self._json(400, {"error": {"message": "'messages' must be an array.",
                                       "type": "invalid_request_error"}})
            return
        msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if isinstance(c, list):          # OpenAI multimodal parts: keep the text
                c = "".join(p.get("text", "") for p in c
                            if isinstance(p, dict) and p.get("type") == "text")
            msg = {"role": m.get("role", "user"), "content": c or ""}
            if m.get("reasoning_content"):
                msg["reasoning_content"] = str(m["reasoning_content"])
            msgs.append(msg)
        if not msgs:
            self._json(400, {"error": {"message": "'messages' is required.",
                                       "type": "invalid_request_error"}})
            return
        s = app.settings
        shared = bool(s.get("shared"))
        sampling = {}
        for k in ("temperature", "top_p", "top_k", "min_p"):
            if body.get(k) is not None:
                sampling[k] = body[k]
        if body.get("seed") is not None:
            sampling["seed"] = int(body["seed"])
        if shared:
            for k, sk in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k")):
                sampling.setdefault(sk, s.get(sk))
        max_new = body.get("max_tokens")
        if max_new is None:
            max_new = s.get("max_tokens") if shared else None
        max_new = int(max_new) if max_new else 0        # 0 = until done
        # Refuse, do not replace. This endpoint silently mapped anything unrecognised to
        # "high" while /api/generate had already been taught to 400 - so A2's claim that the
        # wire is honest was true on one endpoint and false on the other. Chloe found it.
        _raw_eff = body.get("reasoning_effort", body.get("effort"))
        if _raw_eff is None:
            effort = (s.get("thinking") or "high") if shared else "high"
        else:
            _e = str(_raw_eff).strip().lower()
            if _e not in EFFORTS:
                self._json(400, {"error": {"message": "reasoning_effort must be one of "
                                                      + ", ".join(EFFORTS) + " (got %r)" % (_raw_eff,),
                                           "type": "invalid_request_error",
                                           "param": "reasoning_effort"}})
                return
            effort = _e
        stream = bool(body.get("stream"))
        cid = f"chatcmpl-chloe-{app.req_id + 1}"
        created = int(time.time())
        SPECIAL_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>")
        TAGS = ("<think>", "</think>")

        try:
            if not stream:
                last_ids = {"ids": None}
                def grab(ids):
                    last_ids["ids"] = list(ids)
                # The /v1 path records too, so a probe driving it must say so itself: the
                # machine-wide flag that used to cover this is gone on purpose.
                result = app.generate(mid, msgs, sampling, max_new, effort, grab, None,
                                      skip_transcript=(self.headers.get("X-Chloe-Test") == "1"),
                                      caller=caller_of(self, body))
                text = SPECIAL_RE.sub("", app.langs[mid].decode(last_ids["ids"] or []))
                reasoning, answer = [], []
                in_think, i = False, 0
                while i < len(text):
                    if not in_think:
                        j = text.find(TAGS[1], i)          # orphan close = control residue
                        k = text.find(TAGS[0], i)
                        if k >= 0 and (j < 0 or k < j):
                            answer.append(text[i:k])
                            in_think = True
                            i = k + len(TAGS[0])
                        elif j >= 0:
                            i = j + len(TAGS[1])
                        else:
                            answer.append(text[i:])
                            break
                    else:
                        j = text.find(TAGS[1], i)
                        if j >= 0:
                            reasoning.append(text[i:j])
                            in_think = False
                            i = j + len(TAGS[1])
                        else:
                            reasoning.append(text[i:])
                            break
                st = result.get("stats") or {}
                msg = {"role": "assistant", "content": "".join(answer)}
                if reasoning:
                    msg["reasoning_content"] = "".join(reasoning)
                self._json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": mid,
                    "choices": [{"index": 0, "message": msg,
                                 "finish_reason": result.get("finish") or "stop"}],
                    "usage": {"prompt_tokens": result.get("prompt_tokens", 0),
                              "completion_tokens": result.get("tokens", 0),
                              "total_tokens": (result.get("prompt_tokens", 0)
                                               + result.get("tokens", 0)),
                              "prompt_tokens_details": {"cached_tokens": st.get("reused", 0)}},
                    "x_chloe": _x_chloe(result, app.engine)})
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def sse_data(obj):
                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def chunk(delta, finish_reason=None):
                sse_data({"id": cid, "object": "chat.completion.chunk", "created": created,
                          "model": mid,
                          "choices": [{"index": 0, "delta": delta,
                                       "finish_reason": finish_reason}]})

            try:
                chunk({"role": "assistant"})
                last_text = [""]
                # same rule as /api/generate: the prompt ends inside an open
                # think block unless effort is off, so start in thinking mode
                think = {"in": effort != "off", "chars": 0}
                buf = [""]

                def sse_token(text, thinking):
                    if text:
                        chunk({"reasoning_content" if thinking else "content": text})

                def route(text):
                    if not text:
                        return
                    text = SPECIAL_RE.sub("", text)
                    if not text:
                        return
                    if not think["in"]:
                        if TAGS[1] in text:
                            # orphan </think> = control residue (template-prefilled skeleton)
                            text = text.replace(TAGS[1], "")
                            if not text:
                                return
                        ix = text.find(TAGS[0])
                        if ix >= 0:
                            sse_token(text[:ix], False)
                            think["in"] = True
                            route(text[ix + len(TAGS[0]):])
                        else:
                            sse_token(text, False)
                    else:
                        ix = text.find(TAGS[1])
                        if ix >= 0:
                            sse_token(text[:ix], True)
                            think["in"] = False
                            route(text[ix + len(TAGS[1]):])
                        else:
                            sse_token(text, True)
                            think["chars"] += len(text)
                            if think["chars"] > 4000:
                                think["in"] = False

                def hold_split(x):
                    for n in range(min(len(TAGS[0]), len(x)) - 1, 0, -1):
                        if any(t.startswith(x[-n:]) for t in TAGS):
                            return x[:-n], x[-n:]
                    return x, ""

                def on_token(ids):
                    text = app.langs[mid].decode(ids)
                    if text == last_text[0]:
                        return
                    delta = text[len(last_text[0]):] if text.startswith(last_text[0]) else text
                    last_text[0] = text
                    buf[0] += delta
                    emit, buf[0] = hold_split(buf[0])
                    route(emit)

                result = app.generate(mid, msgs, sampling, max_new, effort, on_token, None,
                                      skip_transcript=(self.headers.get("X-Chloe-Test") == "1"),
                                      caller=caller_of(self, body))
                if buf[0]:
                    route(buf[0])
                    buf[0] = ""
                st = result.get("stats") or {}
                chunk({}, result.get("finish") or "stop")
                sse_data({"id": cid, "object": "chat.completion.chunk", "created": created,
                          "model": mid, "choices": [],
                          "usage": {"prompt_tokens": result.get("prompt_tokens", 0),
                                    "completion_tokens": result.get("tokens", 0),
                                    "total_tokens": (result.get("prompt_tokens", 0)
                                                     + result.get("tokens", 0)),
                                    "prompt_tokens_details": {"cached_tokens": st.get("reused", 0)},
                          "x_chloe": _x_chloe(result, app.engine)}})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                if app.engine:
                    app.engine.request_stop()
            except Exception as e:
                try:
                    sse_data({"error": {"message": f"{type(e).__name__}: {e}",
                                        "type": "server_error"}})
                except Exception:
                    pass
            finally:
                try:
                    self.close()
                except Exception:
                    pass
        except RuntimeError as e:
            self._json(500, {"error": {"message": str(e), "type": "server_error"}})
        except Exception as e:
            traceback.print_exc()
            self._json(500, {"error": {"message": f"{type(e).__name__}: {e}",
                                       "type": "server_error"}})
