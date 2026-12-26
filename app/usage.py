"""usage.py — UsageMixin: telemetry line, transcript, usage ledger, usage trend (c-214; c-216 ledger).

Holds the Chloe methods telemetry_line, _resume_tail, _record_transcript, transcript, usage_rows,
_seed_usage_state, is_harness_conv, is_live_row, _pcts, _median, _record_provider_usage,
_record_usage, usage_trend plus the HARNESS_*/LIVE_CALLERS class attributes — moved verbatim
from chloe.py (c-214; _record_usage moved c-216). All ledger paths read settings.USAGE_LOG /
settings.CACHE_EVENTS at call time so the test seam is location-independent.
"""
from __future__ import annotations

import json
import os
import time
import traceback

import settings
from settings import BUILD_ID, _safe_int
from textbits import read_jsonl


class UsageMixin:
    """Usage/transcript/telemetry methods mixed into Chloe (c-214; bodies verbatim)."""


    def telemetry_line(self, mid: str, eng, live: dict | None = None,
                       conv: str | None = None) -> str:
        """One compact, MEASURED line reported as a sidecar on `done` — never in the prompt.

        c-329: the line is SIDECAR-ONLY. Writing it into the prompt tail costs the whole
        prompt cache (7,136 tokens, 5 tail tokens changed -> reused 0, 3,513 ms; sidecar
        instead -> reused 7,132, prefill 88 ms; c-328 E1). Nothing here is inferred -
        every field was measured by this process.

        CLOCK (read before adding a field). This line is built BEFORE generation,
        so it cannot know its own outcome. It reports the turn in flight (`turn=`)
        plus the prompt size it is about to send (`ctx_so_far`), and describes the
        PREVIOUS turn's outcome in `last_*` fields. Do not blend the two without
        saying which clock you are on.

        `live` carries the in-flight numbers: {"ctx_so_far": int, "reused": int|None}.
        Passing it explicitly is the point - a builder that reaches into
        self.last_stats is describing history, not the turn, and the two diverge
        exactly when it matters (a cancelled or errored turn never writes them).

        `last_expert_cache` is the expert-WEIGHT cache (HIT_RE). It is NOT the prompt
        cache - that is `reused` from STATS_RE, reported as `last_prompt_reused`.
        """
        # A conversation that has no recorded turn yet must report NO previous turn, not
        # borrow the machine's last one. Falling back to self.last_stats here reintroduced
        # exactly the defect this keying exists to remove: BETA's first turn was measured
        # reporting last_ctx_used=533, which was another conversation's prompt+output.
        # The global is only for a client that sends no id at all.
        if conv is not None:
            last = self.last_stats_by_conv.get(conv) or {}
        else:
            last = self.last_stats or {}
        live = live or {}
        win = int(getattr(eng, "max_context", 0) or 0)
        # in-flight prompt size, when the caller could measure it before sending
        so_far = int(live.get("ctx_so_far") or 0)
        used = int(last.get("ctx_used") or 0)      # this conversation's previous turn
        # The turn number is per conversation when we were given one: a second tab used to
        # be told `turn=6` because the counter is the engine's, not the conversation's.
        turn_n = int(live.get("turn") or (self.conv_turns.get(conv) if conv else 0)
                     or int(getattr(eng, "gens", 0)))
        bits = ["[telemetry - injected by the server, not your own memory]",
                "model=%s" % mid,
                "turn=%d" % turn_n]
        # Chloe's fix for her own problem 4: without `session=` a reader cannot tell a session boundary
        # from an 11,266-token prompt shrink. `last_*` fields are stale carry-over from the PREVIOUS
        # session, so the line mixes two sessions and its numbers cannot be read as one series. Naming the
        # session makes that visible instead of inferrable. Unfixed this costs exactly one confused line.
        if conv:
            bits.append("session=%s" % str(conv)[:5])
        if win and so_far:
            bits.append("ctx_so_far=%d/%d" % (so_far, win))
        if win:
            # last_ctx_used is a real measurement of the previous turn's occupancy.
            # free_after_last used to sit beside it as max(0, win - used): arithmetic on
            # the field next to it, printed as if it were a reading from the allocator
            # (Chloe's fifth thing). It can never disagree with win - last_ctx_used, so
            # it carried no information and only invited the reader to treat a
            # subtraction as a measurement. Removed; anyone who wants it can subtract.
            bits.append("last_ctx_used=%d/%d" % (used, win))
        if last.get("finish"):
            bits.append("last_finish=%s" % last["finish"])
        if last.get("ttft_s") is not None:
            bits.append("last_ttft=%.2fs" % float(last["ttft_s"]))
        if last.get("tok_s"):
            bits.append("last_decode=%stok/s" % last["tok_s"])
        if last.get("cache") is not None:
            bits.append("last_expert_cache=%d%%" % int(last["cache"]))
        # the prompt cache, measured: reused of prompt_tokens (0 on every prompt-side
        # turn logged so far - the engine logs `reused` only for conversation cache)
        reused = last.get("reused")
        ptoks = int(last.get("prompt_tokens") or 0)
        if reused is not None and ptoks > 0:
            bits.append("last_prompt_reused=%d/%d" % (int(reused), ptoks))
        # Chloe's three questions, answered where she can see them every turn:
        #  - ctx_so_far is THE PROMPT ABOUT TO BE SENT, this turn (not history length)
        #  - last_ctx_used is the PREVIOUS turn's prompt+output total
        #  - last_prompt_reused is the engine's own `reused` field: aggregate prompt-token reuse
        #    (conversation-cache restore + prefix), NOT the expert cache
        #    (corrected 2026-12-20 from "conversation-cache prefix reuse"; see the note below)
        # Chloe, 2026-12-20 (reply c-2): the engine's `reused` is ONE aggregate number. The engine's own
        # log shows 308 of 1923 reused>0 lines carry a nearby conversation-cache attribution
        # (restored/borrowed, all equal to `reused`), 1615 carry none -> it is a union of cached
        # tokens (restore + prefix), not the conversation cache alone. Do not name one cache for it.
        bits.append("(defs: ctx_so_far=prompt about to send; last_ctx_used=prev turn "
                    "prompt+output; last_prompt_reused=engine 'reused' field, "
                    "aggregate (restore+prefix), reused+read=prompt_tokens; "
                    "last_expert_cache=expert WEIGHTS cache hit rate "
                    "(engine 'decode expert cache hit rate', hits/lookups))")
        return " ".join(bits)

    def _resume_tail(self, prefix: str, eff: str) -> str:
        """Where a resumed turn continues from.

        With thinking on, the rendered prompt already opened a think block, so the
        prefix must be preceded by a closing tag or the model treats the partial
        answer as more reasoning and starts a fresh answer over the top of it."""
        if not prefix:
            return ""
        if eff == "off":
            return prefix
        return "</think>" + prefix

    def _record_transcript(self, mid: str, messages: list[dict], result: dict,
                           skip: bool = False):
        """Append one completed turn to the on-disk transcript.

        Deliberately append-only and crash-tolerant: a transcript that loses a turn is
        worse than one that has an extra line, because the UI then shows a conversation
        that did not happen. Each line is a self-contained JSON object.
        """
        # The LAST user message, and with any injected operator-notes block stripped:
        # notes are prepended to messages[0], so recording it verbatim shows standing
        # context as if the human had typed it.
        user_text = ""
        for m in reversed(messages or []):
            if m.get("role") == "user":
                user_text = str(m.get("content") or "")
                break
        marker = "---\n\n"
        if user_text.startswith("[OPERATOR NOTES") and marker in user_text:
            user_text = user_text.split(marker, 1)[1]
        # The telemetry block is appended to the LAST user message every few turns, so a
        # recorded turn used to store the machine's own stats as part of what the human
        # typed. It is always the tail, so cut from the marker to the end.
        tm = user_text.find("[telemetry - injected by the server")
        if tm >= 0:
            user_text = user_text[:tm].rstrip()
        entry = {
            "t": time.time(),
            "model": mid,
            "user": user_text,
            # The engine returns STATS ONLY - the answer text exists solely in the
            # on_token stream. It must be captured there (see _answer_buf below), not
            # read off `result`, where no such key exists.
            "assistant": str(self._answer_buf or ""),
            # Ruling 2: the count doubles as the split offset - reasoning_chars plus
            # len(assistant) re-derives the raw generation length, so the split can be
            # CHECKED rather than believed.
            "reasoning_chars": int(getattr(self, "_reasoning_chars", 0) or 0),
            # Ruling 3: never defaulted to "ui".
            "caller": str(getattr(self, "_caller", "") or "unknown"),
            "tokens": result.get("tokens") or 0,
            "prompt_tokens": len(result.get("prompt_ids") or []) or result.get("prompt_tokens"),
            "finish": result.get("finish"),
            # Which limit stopped it, so a reloaded chat keeps the true label instead of
            # falling back to "cut at length limit" for everything.
            "stopped_by": result.get("stopped_by"),
        }
        # The verification suite drives this server with prompts like "Say OK" and
        # "Write 300 words about the sea". Recording those makes the transcript look like
        # a conversation record when it is test noise. The harness sets this env var.
        # `skip` is the CALLER's own verdict about this one request. It used to be read from
        # a machine-wide app attribute, which meant a probe arriving while a real turn was
        # still generating silenced that turn at record time. See verify/transcript_race.py.
        if skip or os.environ.get("CHLOE_NO_TRANSCRIPT"):
            return
        path = self.transcript_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def transcript(self, limit: int = 200) -> list:
        """Most recent turns, oldest first. Corrupt lines are skipped, never fatal."""
        out = read_jsonl(self.transcript_path)
        return out[-limit:]

    def usage_rows(self, limit: int = 200):
        """(most recent rows, total) from the append-only usage ledger."""
        out = read_jsonl(settings.USAGE_LOG)
        return out[-max(1, int(limit or 1)):], len(out)

    def _seed_usage_state(self):
        """Seed previous-turn state from the ledger so a restart does not call an
        existing conversation 'cold'. Uses the same bounded LRU map as live turns."""
        try:
            rows, _ = self.usage_rows(limit=10 ** 9)
        except Exception:
            return
        for r in rows:
            cid = str(r.get("conversation_id") or "")
            if not cid:
                continue
            self.last_usage_by_conv.pop(cid, None)
            self.last_usage_by_conv[cid] = {
                "prompt_tokens": _safe_int(r.get("prompt_tokens"), 0),
                "reused": r.get("reused"), "t": r.get("t")}
            while len(self.last_usage_by_conv) > self.CONV_STATE_MAX:
                oldest = next(iter(self.last_usage_by_conv))
                if oldest == cid:
                    break
                self.last_usage_by_conv.pop(oldest, None)

    # Conversation ids written by the harness rather than by the chat UI. Kept as a
    # fallback for rows written before the usage ledger carried `caller`; new rows
    # are classified by caller first.
    HARNESS_CONV_PREFIXES = ("suite-", "eng-", "seam-", "cont-", "cache-",
                             "probe-", "conv-usage-test")
    LIVE_CALLERS = ("ui", "duet", "review", "engineer")
    HARNESS_CALLERS = ("probe", "harness")

    @classmethod
    def is_harness_conv(cls, cid: str) -> bool:
        cid = str(cid or "")
        return (not cid) or any(cid.startswith(p) for p in cls.HARNESS_CONV_PREFIXES)

    @classmethod
    def is_live_row(cls, row: dict) -> bool:
        """Harness callers and known harness ids are excluded; caller marks live path."""
        caller = str(row.get("caller") or "").strip().lower()
        if caller in cls.HARNESS_CALLERS:
            return False
        if cls.is_harness_conv(str(row.get("conversation_id") or "")):
            return False
        if caller in cls.LIVE_CALLERS:
            return True
        return True

    @staticmethod
    def _pcts(values: list) -> dict | None:
        """p25/p50/p75 for the CONDITIONAL reuse distribution (Chloe's Q2).

        She ruled: "Report turns_with_no_reuse as a MEASURED count, and p25/p50/p75 CONDITIONAL on reuse > 0."
        Conditional matters because the distribution is bimodal -- a point mass at zero plus a tight spread at
        95-99 %. A percentile over the pooled set would sit inside the empty gap and mean nothing.

        Returns None for an empty set rather than zeros: 'no turns had reuse' and 'reuse was 0 %' are different
        statements and must not render the same.
        """
        vals = sorted(v for v in values if v > 0)
        if not vals:
            return None

        def pct(q):
            i = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
            return round(vals[i], 1)

        return {"n": len(vals), "p25": pct(.25), "p50": pct(.50), "p75": pct(.75),
                "min": round(vals[0], 1), "max": round(vals[-1], 1)}

    @staticmethod
    def _median(values: list) -> float:
        if not values:
            return 0.0
        vals = sorted(values)
        mid = len(vals) // 2
        return float(vals[mid]) if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0

    def _record_usage(self, mid: str, result: dict, turn_id: int = 0,
                      conv: str | None = None):
        """One append-only JSONL line per completed turn - the usage ledger (Chloe's schema).

        Fields: timestamp, turn_id, conversation_id, model, build_id, prompt_tokens, reused,
        reused_total, ttft_s, decode_tok_s, finish, expert_cache_pct, ctx_so_far, caller, folded.

        RENAMED 2026-12-18 (Chloe's naming sweep): `reused_total` -> `engine_prompt_tokens` and
        `ctx_so_far` -> `ctx_this_turn`, plus a new `ttft_source`. The old names described metrics somebody
        intended; the values were the ones that were easy to write.

        SCHEMA BOUNDARY -- READ THIS BEFORE PARSING A ROW (Chloe, 2026-12-18):
            rows written before commit fcd15ee carry   reused_total, ctx_so_far
            rows written at or after  commit fcd15ee carry engine_prompt_tokens, ctx_this_turn, ttft_source
        This log is APPEND-ONLY by contract, so historical rows are never rewritten. A reader spanning the
        boundary WILL see both sets of names and must handle each. There is no in-place migration and there
        will not be one -- rewriting an append-only log would destroy the property that makes it trustworthy.
        `build_id` on every row names the build that wrote it, so a row can always be attributed to a side
        of the boundary without relying on timestamp heuristics.
        Append-only by contract: a line is never edited, so eviction vs truncated tail can be
        told apart later. conversation_id is null for stateless clients (/v1, briefs, probes).
        `caller` names the path (ui/duet/review/engineer/probe/harness/unknown), so the
        cache-health view can separate live chat from harness traffic without guessing from id
        prefixes. `folded` is the number of turns the auto/manual compress removed before this
        turn; a post-fold zero is a planned head rewrite, not an eviction. Older rows lack both
        keys; the prefix/zero fallbacks remain for them.
        """
        st = result.get("stats") or {}
        try:
            prompt = _safe_int(result.get("prompt_tokens") or st.get("prompt_tokens"), 0)
            reused = st.get("reused")
            folded = _safe_int(result.get("folded"), 0)
            caller = str(getattr(self, "_caller", "") or "unknown")
            prev = self.last_usage_by_conv.get(conv) if conv else None
            entry = {
                "t": round(time.time(), 2),
                "turn_id": int(turn_id or 0),
                "conversation_id": conv,
                "model": mid,
                "build_id": BUILD_ID,
                "prompt_tokens": prompt,
                "reused": reused,
                # RENAMED 2026-12-18 per Chloe's naming sweep. The old names and what they actually held:
                #   "reused_total" -> held st["prompt_tokens"], the PROMPT SIZE, not a reuse total. It disagreed
                #                     with `reused` on 1789 of 1789 extension turns because they are different
                #                     quantities. The engine's own prompt count is worth keeping -- under its
                #                     own name.
                #   "ctx_so_far"   -> held prompt + tokens generated THIS TURN, not a cumulative total across
                #                     the conversation. Note this is a DIFFERENT quantity from the telemetry
                #                     line's ctx_so_far (chloe.py:2151-2215), which is "the prompt about to be
                #                     sent". Two meanings under one name in one file; the row's meaning is the
                #                     one that was wrong, so only the row is renamed.
                "engine_prompt_tokens": st.get("prompt_tokens"),
                "ttft_s": result.get("first_token_s"),
                # TTFT PROVENANCE. Chloe: the engine's figure excludes page-in, the server's includes it, and
                # weights page at start then live in the OS file cache -- so the two regimes differ and pooling
                # them is the median_reuse_pct fault again. The row must say WHICH timer produced the value or
                # the regimes can never be separated after the fact.
                "ttft_source": result.get("_ttft_source") or "server_wall",
                "decode_tok_s": st.get("decode_tok_s"),
                "finish": result.get("finish"),
                "expert_cache_pct": st.get("cache_hit_pct"),
                "ctx_this_turn": prompt + _safe_int(result.get("tokens"), 0),
                "caller": caller,
                "folded": folded,
            }
            if prev:
                prev_prompt = _safe_int(prev.get("prompt_tokens"), 0)
                entry["prev_prompt_tokens"] = prev_prompt
                entry["prev_reused"] = prev.get("reused")
                entry["prompt_delta"] = prompt - prev_prompt
            with open(settings.USAGE_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if conv:
                with self.conv_lock:
                    self.last_usage_by_conv.pop(conv, None)
                    self.last_usage_by_conv[conv] = {
                        "prompt_tokens": prompt, "reused": reused, "t": entry["t"]}
                    while len(self.last_usage_by_conv) > self.CONV_STATE_MAX:
                        oldest = next(iter(self.last_usage_by_conv))
                        if oldest == conv:
                            break
                        self.last_usage_by_conv.pop(oldest, None)
            # The event ledger is for live extension turns only. A first turn is cold,
            # not an eviction; a post-fold zero is a rewrite; a shrunken prompt is a
            # known-cause prefix change, not a cache eviction.
            reused_n = _safe_int(reused, -1) if reused is not None else None
            if conv and prev and reused_n is not None and reused_n <= 0 and self.is_live_row(entry):
                prev_prompt = _safe_int(prev.get("prompt_tokens"), 0)
                if folded > 0:
                    event, cause = "rewrite", "fold"
                elif prompt < prev_prompt:
                    event, cause = "shrink", "prompt_shrank"
                else:
                    event, cause = "eviction", "head_changed"
                ev = {
                    "t": entry["t"],
                    "turn_id": entry["turn_id"],
                    "conversation_id": conv,
                    "build_id": BUILD_ID,
                    "caller": caller,
                    "event": event,
                    "cause": cause,
                    "prev_prompt_tokens": prev_prompt,
                    "prompt_tokens": prompt,
                    "prompt_delta": prompt - prev_prompt,
                    "prev_reused": prev.get("reused"),
                    "reused": reused,
                    "folded": folded,
                    "finish": entry["finish"],
                    "ttft_s": entry["ttft_s"],
                }
                with open(settings.CACHE_EVENTS, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
        except Exception:
            traceback.print_exc()

    def _record_provider_usage(self, mid: str, spec: dict, res: dict, wall_s: float,
                               conv: str | None = None) -> dict:
        """One ledger row for a provider turn (Chloe's Block 3 ruling, 2026-12-16).

        `model` is required; cache fields are null AND labelled (`cache_fields`); token
        fields get their own label (`usage_fields`) when the provider omits usage - two
        scoped labels, never one blanket string. `decode_tok_s` is computed here from the
        measured wall and ttft: it is a property of any generation, not engine-only.
        """
        prov = spec.get("provider") or {}
        usage = res.get("usage") or {}
        p_tok = usage.get("prompt_tokens")
        o_tok = usage.get("completion_tokens")
        ttft = res.get("ttft_s")
        total = round(float(wall_s or 0), 3)
        decode = None
        if o_tok is not None and ttft is not None and total > float(ttft):
            decode = round(float(o_tok) / (total - float(ttft)), 1)
        entry = {
            "t": round(time.time(), 2), "turn_id": 0, "conversation_id": conv,
            "model": prov.get("model") or mid, "build_id": BUILD_ID,
            "provider_id": prov.get("id") or "hf",
            "provider_type": prov.get("type") or "openai",
            "prompt_tokens": p_tok, "output_tokens": o_tok,
            "usage_fields": (None if (p_tok is not None and o_tok is not None)
                             else "not reported by provider"),
            "reused": None, "engine_prompt_tokens": None,
            "cache_fields": "not reported by provider",
            "ttft_s": ttft, "decode_tok_s": decode, "total_s": total,
            "finish": res.get("finish"), "expert_cache_pct": None, "ctx_this_turn": None,
            "ttft_source": "provider_reported",
            "caller": str(getattr(self, "_caller", "") or "unknown"), "folded": 0,
        }
        try:
            with open(settings.USAGE_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return entry

    def usage_trend(self, days: int = 14) -> dict:
        """Daily aggregation computed here, never in the browser (Chloe's U4 ruling).

        One entry per day across a continuous range: a day with no traffic reports
        turns=0 (a gap on the chart), never an absent day. Today carries
        `partial_today: true` - a partial day must not read as a collapse. Engine and
        provider rows are separate buckets so one series never silently mixes two
        different measurements.
        """
        days = max(1, min(int(days or 14), 365))
        rows, _ = self.usage_rows(limit=10 ** 9)
        today = time.strftime("%Y-%m-%d")
        out = {}
        for i in range(days):
            ts = time.time() - i * 86400
            key = time.strftime("%Y-%m-%d", time.localtime(ts))
            out[key] = {"day": key, "engine": {"turns": 0, "prompt_tokens": 0, "output_tokens": 0},
                        "provider": {"turns": 0, "prompt_tokens": 0, "output_tokens": 0}}
        for r in rows:
            try:
                key = time.strftime("%Y-%m-%d", time.localtime(float(r.get("t") or 0)))
            except (TypeError, ValueError):
                continue
            slot = out.get(key)
            if slot is None:
                continue
            bucket = "provider" if r.get("cache_fields") else "engine"
            slot[bucket]["turns"] += 1
            slot[bucket]["prompt_tokens"] += _safe_int(r.get("prompt_tokens"), 0)
            slot[bucket]["output_tokens"] += _safe_int(r.get("output_tokens"), 0)
        ordered = [out[k] for k in sorted(out)]
        for d in ordered:
            if d["day"] == today:
                d["partial_today"] = True
        return {"from": ordered[0]["day"] if ordered else today,
                "to": ordered[-1]["day"] if ordered else today,
                "days": ordered,
                "definition": ("engine = rows without cache_fields (engine measurement); "
                               "provider = rows carrying cache_fields; today is partial")}
