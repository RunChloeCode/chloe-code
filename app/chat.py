"""chat.py — ChatMixin: generation, context compression, next-prompt suggestion (c-214 split).

Holds the Chloe methods compress, generate, _suggest_capture_turn, _suggest_worth, _suggest_run,
suggest and the module-level _last_user_text helper — moved verbatim from chloe.py (c-214).
Named chat.py because it covers both the generation path and the post-turn suggestion path,
and ring_sample is imported from watchers.py (A1: no chat -> cli edge).
"""
from __future__ import annotations

import os
import re
import time
import traceback

import suggestion
from engine import LOG_PATH
from sampling import sampling_keys, _prompt_breakdown
from settings import BUILD_ID, EFFORTS
from textbits import (TAIL_MAX_CONTEXT_FRACTION, _build_verbatim_user_section,
                      _build_recovery_footer, fold_split, middle_cut, strip_notes)
from watchers import ENGINE_STOP_RESERVE, LoopWatch, ProgressWatch, ring_sample, stop_reason

TAIL_RESERVE = ENGINE_STOP_RESERVE     # 8: the window margin kept back for the engine's stop slot
MIN_RESCUE_TOKENS = 64


def _rescue_budget(max_context, prompt_tokens, reserve):
    """(max_new, room) for the answer-rescue continuation; max_new == 0 means skip.

    max_context == 0 means the engine exposes no window, so the reserve is used as-is
    (room None).  With a window, the rescue prompt is prompt + generated + closing tag;
    the engine rejects prompt + max_new > max_context, so TAIL_RESERVE stays back and a
    continuation shorter than MIN_RESCUE_TOKENS is skipped rather than emitting a fragment.
    """
    reserve = int(reserve)
    mc = int(max_context or 0)
    if not mc:
        return reserve, None
    room = mc - int(prompt_tokens) - TAIL_RESERVE
    if room < MIN_RESCUE_TOKENS:
        return 0, room
    return min(reserve, room), room


def build_prompt_text(lang, messages, effort: str, prefix: str, resume_tail) -> str:
    """c-329: the one prompt-body builder.

    Renders the caller's messages plus the resume tail and NOTHING else. Telemetry is a
    sidecar on `done`, never a prompt tail: a line that differs every turn costs the whole
    prompt cache (measured: 7,136-token prompt, 5 tail tokens changed -> reused 0, 3,513 ms;
    sidecar -> reused 7,132, prefill 88 ms, c-328 E1). Unit test:
    verify/test_telemetry_sidecar.py.
    """
    return lang.render(messages, effort=effort) + resume_tail(prefix, effort)


def _rescue_off_ids(lang, messages, prefix, resume_tail) -> list[int]:
    """c-220: the encoded answer-rescue prompt, rendered at effort="off".

    The same final ``messages`` that produced the main prompt, re-rendered with the template's
    reasoning_effort="off" (its system line says so and the think block is pre-closed), plus the
    resume tail at effort off (``_resume_tail(prefix, "off")`` returns the prefix as-is, so the
    block is still closed exactly once).  Raises when the template rejects effort="off"; the
    caller logs the distinct ``rescue off-render failed:`` status, counts it, and falls back to
    the pre-c-220 continuation.
    """
    text = lang.render(messages, effort="off") + resume_tail(prefix, "off")
    return lang.encode(text)


def _last_user_text(messages) -> str:
    """The text of the last user message in ``messages`` ('' when there is none).  c-208: the offer
    is scored and the repeat-of-last-prompt guard reads this, exactly as Hermes reads its transcript."""
    for m in reversed(list(messages or [])):
        if isinstance(m, dict) and m.get("role") == "user":
            return str(m.get("content") or "").strip()
    return ""


def _fold_try(app, mid, messages, eff, prefix, on_status, label):
    """One middle-fold attempt shared by the auto-compress and hard-wall sites (c-289).

    Module-level (not a ChatMixin method) so the c-216 F1 58-name parity gate stays intact.
    RAISES on a compress error so each caller's `except` stays live. Returns
    (messages, text, ids, folded_n, folded_msgs), or None when there is nothing to fold.
    """
    lang = app.langs[mid]
    fold = app.compress(mid, messages, keep_last=3, effort="off")
    if not (fold.get("messages") and not fold.get("nothing_to_do")
            and not fold.get("error")):
        return None
    messages = fold["messages"]
    text = lang.render(messages, effort=eff) + app._resume_tail(prefix, eff)
    ids = lang.encode(text)
    folded_n = int(fold.get("removed") or 0)
    folded_msgs = fold.get("messages")
    try:
        on_status(f"{label} {folded_n}")
    except Exception:
        pass
    return messages, text, ids, folded_n, folded_msgs


class ChatMixin:
    """Generation / compression / suggestion methods mixed into Chloe (c-214; verbatim)."""

    def compress(self, mid: str, messages: list[dict], keep_last: int = 4,
                 effort: str = "off", on_status=None) -> dict:
        """Fold the middle of a conversation into a summary, keep the recent tail verbatim.

        Stolen from Hermes' /compress only as far as it pays off here: a preview with
        token deltas, a verbatim tail, a summary that is anchored so the model still
        reads a coherent sequence, and a non-destructive contract (the caller keeps the
        original - this never mutates the history it was handed).

        What is deliberately NOT copied: the multi-surface lock, watermark and archive
        machinery. Those exist because six front-ends share one session; Chloe has one
        front-end and the chat lives in the browser.
        """
        eng = self.ensure_engine(mid, on_progress=lambda secs: None)
        lang = self.langs[mid]
        eff = effort if effort in EFFORTS else "off"
        msgs = [dict(m) for m in (messages or []) if (m or {}).get("content")]
        keep_last = max(1, min(20, int(keep_last or 4)))
        tail_n = keep_last * 2

        def toks(seq):
            try:
                return len(lang.encode(lang.render(seq, effort=eff)))
            except Exception:
                return sum(len(str(m.get("content", ""))) // 4 for m in seq)

        before = toks(msgs)
        if len(msgs) <= tail_n + 1:
            return {"nothing_to_do": True, "before_tokens": before, "after_tokens": before,
                    "removed": 0, "summary": "", "messages": msgs}

        # One rule for the fold split, tested pure in test_a_definition.py: the verbatim tail is
        # where the current ask must live. The token-based growth below may only ENLARGE it.
        head, middle, tail = fold_split(msgs, keep_last)
        # Hermes layers the tail by TOKENS, not by turn count: a fixed 2N rows is a large
        # share of an 8K window and a rounding error in a 64K one. Grow the verbatim tail
        # while it stays inside a fixed share of the window, so what is kept is a constant
        # fraction of what the model can actually hold.
        if middle:
            win = int(getattr(eng, "max_context", 0) or 0)
            if win:
                # Budget the tail as a share of the WHOLE conversation, not of the window:
                # in a 64K window a 20% tail is 13K tokens, which folds almost nothing.
                # Hermes clamps against the window because its trigger fires near the wall;
                # a proactive fold must leave the bulk of the chat summarisable.
                budget = int(max(toks(msgs) * TAIL_MAX_CONTEXT_FRACTION,
                                 toks(tail) if tail else 0))
                grew = 0
                while len(middle) > 1 and grew < 40:
                    nxt = [middle[-1]] + tail
                    if toks(nxt) > budget:
                        break
                    tail, middle = nxt, middle[:-1]
                    grew += 1
        if not middle:
            return {"nothing_to_do": True, "before_tokens": before, "after_tokens": before,
                    "removed": 0, "summary": "", "messages": msgs}

        transcript = "\n\n".join(
            ("User: " if m.get("role") != "assistant" else "Chloe: ") + str(m.get("content"))[:1500]
            for m in middle)
        prompt = ("Summarise the conversation below so it can replace the original turns without "
                  "losing anything that matters later. Keep: decisions, facts, names, numbers, "
                  "open questions, and anything the user asked to remember. Drop: pleasantries, "
                  "repetition, and your own reasoning. Write dense notes, not prose - at most 220 "
                  "words, as a flat list.\n\nCONVERSATION:\n" + transcript)
        # generate() returns stats, not text: the text only exists in the token
        # callback (decode() is cumulative, so the last call is the whole reply).
        seen = {"text": ""}
        def _grab(ids):
            try:
                t = lang.decode(ids)
            except Exception:
                return
            if t and len(t) >= len(seen["text"]):
                seen["text"] = t
        self.generate(mid, [{"role": "user", "content": prompt}], {},
                      max_new=420, effort="off", on_token=_grab,
                      on_status=on_status or (lambda s: None),
                      telemetry=False, allow_fold=False, notes=False,
                      # A fold is not a conversation turn. Recording it wrote the summary
                      # PROMPT into the transcript as if the owner had typed it - visible
                      # in N4's byte growth, and wrong on its own terms.
                      skip_transcript=True)   # never fold a fold, never record a fold
        summary = seen["text"].strip()
        # the pack can emit the template's own end tokens into the text: they are
        # control tokens, not content, and they must never reach a summary
        summary = re.sub(r"<\|[^|>]{0,32}\|>", "", summary).strip()
        summary = re.sub(r"\n{3,}", "\n\n", summary)
        summary = re.sub(r"(?im)^\s*[-*]?\s*(\[?telemetry[^\n]*|model=\S+.*(?:turn|ctx_used)=[^\n]*)$", "", summary).strip()
        if not summary:
            return {"error": "the model returned an empty summary; nothing was changed",
                    "before_tokens": before, "after_tokens": before, "removed": 0,
                    "summary": "", "messages": msgs}

        note = {"role": "user", "content":
                "[Earlier conversation, summarised so it fits the context window]\n" + summary
                # Hermes' two additions: the user's own words survive the fold verbatim,
                # and the summary says the originals are still retrievable. A paraphrase
                # alone is what makes a long chat drift.
                + _build_verbatim_user_section(middle)
                + _build_recovery_footer(len(middle))}
        out = head + [note] + tail
        # two user turns in a row confuse strict templates: merge them
        if len(out) > 1 and out[-len(tail)].get("role") == "user" and tail and tail[0].get("role") == "user":
            merged = dict(note)
            merged["content"] = note["content"] + "\n\n" + str(tail[0].get("content", ""))
            out = head + [merged] + tail[1:]
        after = toks(out)
        return {"nothing_to_do": False, "before_tokens": before, "after_tokens": after,
                "removed": len(middle), "summary": summary, "messages": out,
                "kept_tail": len(tail)}

    def generate(self, mid: str, messages: list[dict], sampling: dict,
                 max_new: int, effort: str, on_token, on_status, prefix: str = "",
                 telemetry: bool | None = None, allow_fold: bool = True,
                 notes: bool | None = None, conv: str | None = None,
                 skip_transcript: bool = False, caller: str = "",
                 answer_rescue: bool = True, answer_reserve: int = 400,
                 on_force_answer=None) -> dict:
        # c-84: reset the per-request record FIRST.  threading.local is per-thread, not
        # per-request: a pooled/reused thread would otherwise read the previous request's
        # six fields and every raising property would return happily (stale, not unset).
        for _rf in ("_caller", "last_telemetry", "last_telemetry_text", "telemetry_due",
                    "notes_words", "notes_block_words"):
            try:
                delattr(self._reqctx, _rf)
            except AttributeError:
                pass
        lang = self.langs[mid]
        eff = effort if effort in EFFORTS else "high"
        # IDLE CLOCK, RESTARTED BEFORE THE BLOCKING START.
        #
        # DEFECT FOUND by the 600 s run: this used to sit BELOW ensure_engine, which blocks for the whole ~12 s cold
        # start. The watcher ticks every 5 s, so during a cold start it read a stale _engine_last_used and released
        # the engine that the request was still waiting for -- the engine log shows GEN-ENTERED, CAPTURE, then
        # "idle release: engine unloaded" on the same request. Touch first: a request that has ARRIVED is not idle
        # simply because the engine is still loading.
        self.touch_engine()
        eng = self.ensure_engine(mid, on_progress=lambda secs: on_status(f"load {secs}"))
        self.touch_engine()
        # CHLOE'S DISCRIMINATOR: a marker at the very TOP of generate(), written at fd level to stderr.
        # No buffering, no format surface, no try/except inside the write itself. If this appears with
        # conversation_id set, generate() IS entered and the problem is downstream; if it does not appear,
        # generate() is never reached and the problem is routing. Ten static eliminations could not settle it.
        try:
            os.write(2, ("=== GEN-ENTERED conv=%r mid=%s ===\n" % (conv, mid)).encode())
        except Exception:
            pass
        try:
            with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                _lf.write("=== GEN-ENTERED-LOG conv=%r mid=%s ===\n" % (conv, mid))
        except Exception:
            pass
        eng.gens = int(getattr(eng, "gens", 0)) + 1     # counts /v1 too, not just /api/generate
        # Per-conversation turn counter. Two tabs on one engine must not be numbered as one
        # session, so each conversation counts its own turns.
        turn_n = eng.gens
        if conv:
            with self.conv_lock:
                self.conv_turns[conv] = int(self.conv_turns.get(conv, 0)) + 1
                turn_n = self.conv_turns[conv]
                while len(self.conv_turns) > self.CONV_STATE_MAX:
                    oldest = next(iter(self.conv_turns))
                    if oldest == conv:
                        break
                    self.conv_turns.pop(oldest, None)
        # c-208: a new turn voids the previous capture for this conversation (Hermes: a newer turn
        # discards the offer) and settles the previous suggestion against the message just sent.
        if conv:
            try:
                _lu = _last_user_text(messages)
                with self.conv_lock:
                    self.suggest_capture.pop(conv, None)
                    suggestion.score(self.suggest_state.get(conv), _lu)
            except Exception:
                traceback.print_exc()
        self.last_telemetry = ""          # reset first: when telemetry is off this used
                                          # to keep reporting the previous turn's block
        # Operator notes: her file, injected once at the front of the conversation so she
        # stops starting from zero. The file is read per request, so an edit takes effect
        # on the next turn without a restart.
        self.notes_words = 0
        self.notes_block_words = 0
        want_notes = self.settings.get("notes", True) if notes is None else notes
        notes_text = self.operator_notes() if want_notes else ""
        if notes_text and messages:
            block = ("[OPERATOR NOTES - standing context about the user from earlier sessions, "
                     "not part of this message]\n" + notes_text)
            head = dict(messages[0])
            head["content"] = block + "\n\n---\n\n" + str(head.get("content") or "")
            messages = [head] + list(messages[1:])
            # Two different counts, deliberately. `notes_words` is HER words and is the
            # one bounded by the 200-word cap in operator_notes(); the block also carries
            # an 11-word server header, so a single number could not satisfy both the
            # documented cap and an honest token total.
            self.notes_words = len(notes_text.split())
            self.notes_block_words = len(block.split())

        # telemetry=None keeps the setting; False suppresses the sidecar for this request
        # only (the summariser must not fold the telemetry block into its notes).
        #
        # c-329: telemetry is SIDECAR-ONLY — it is never written into the prompt. A line
        # that changes every turn at the tail costs the whole prompt cache: 7,136-token
        # prompt, 5 changed tail tokens -> reused 0, 3,513 ms (2026-12-15); with the line
        # out of the prompt (sidecar on done) the same prompt reuses 7,132 and prefills in
        # 88 ms (c-328 E1). The prompt below is rendered from the caller's messages alone;
        # nothing per-turn is appended. `telemetry_every` is retired with the injection.
        want_tel = self.settings.get("telemetry", True) if telemetry is None else telemetry
        text = build_prompt_text(lang, messages, eff, prefix, self._resume_tail)
        so_far = len(lang.encode(text))
        tel = ""
        if want_tel and messages and messages[-1].get("role") == "user":
            tel = self.telemetry_line(mid, eng, live={"ctx_so_far": so_far, "turn": turn_n},
                                      conv=conv)
        self.last_telemetry_text = tel      # sidecar only; never in the prompt
        self.telemetry_due = False          # retired with telemetry_every (c-329)
        ids = lang.encode(text)
        # CHLOE'S CAPTURE, authorised and bounded: FOUR INTEGERS, NO PROMPT CONTENT.
        #   lcp      server-side longest common prefix against the prompt last SENT for this conversation
        #   n_prompt prompt length in tokens
        #   n_past   the slot's stored length before this request (unavailable until after the call)
        #   n_match  the engine's own matched length (its `reused` field)
        # Her discriminator: if server-side lcp > 0 but n_match = 0, it is slot state; if both are 0, it is
        # content. Bound: first 64 token IDs on turns 1 and 2 ONLY, and only when CHLOE_PROMPT_IDS is set.
        try:
            with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                _lf.write("=== capture-reached: conv=%r n_ids=%d ===\n" % (conv, len(ids)))
        except Exception as _e:
            try:
                with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                    _lf.write("=== capture-marker-failed: %s ===\n" % _e)
            except Exception:
                pass
        # WINDOWS APPEND TRAP (bpo-42606 / bpo-45237): `open(path, "a")` is NOT atomic append on Windows.
        # The CRT lseek()s to end and then write()s, so a SECOND handle's bytes are overwritten by the first
        # handle's next write at its stale offset. Measured here: "AAAA"+"MARKER" then "BBBB" from the first
        # handle yields "AAAABBBBER" -- the marker is destroyed. Neither buffering=0 nor CreateFileW with
        # FILE_APPEND_DATA fixes it, because the overwriter is the FIRST handle.
        # So the durable record goes through the one writer that never seeks: the engine's own log handle.
        try:
            _eng = self.engine
            if _eng is not None and getattr(_eng, "logf", None):
                _eng.logf.write("=== CAPTURE conv=%r n_ids=%d lcp_prev=%s ===\n"
                                % (conv, len(ids), getattr(self, "last_capture_lcp", None)))
                _eng.logf.flush()
        except Exception:
            pass
        # c-224: the exact-extension LCP, recorded per request (server-built prompt incl. any
        # telemetry line). Absent on the first turn of a conversation: there is no previous
        # prompt to compare against, and 0 would read as "nothing matched".
        _req_lcp = None
        try:
            if str(conv or "") != "":
                with self.conv_lock:
                    _prev = self._prev_prompt_ids.get(conv)
                    _lcp = 0
                    if _prev:
                        for _a, _b in zip(_prev, ids):
                            if _a != _b:
                                break
                            _lcp += 1
                    self._prev_prompt_ids[conv] = list(ids)
                    self.last_prompt_lcp = {"lcp": _lcp, "n_prompt": len(ids)}
                    if _prev is not None:
                        _req_lcp = _lcp
                # write straight to LOG_PATH: App has no log() helper and no logf attribute (the engine
                # handle has one). Numbers only, flushed per turn so a crash cannot hide the last line.
                with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                    _lf.write("=== lcp: lcp=%d n_prompt=%d%s ===\n"
                              % (_lcp, len(ids),
                                 (" ids64=%s" % ",".join(str(x) for x in ids[:64]))
                                 if (os.environ.get("CHLOE_PROMPT_IDS") and turn_n <= 2) else ""))
        except Exception:
            pass
        else:
            # Instrument the GUARD, not the outcome. Two runs produced zero lcp lines and I guessed twice at
            # why. This line makes the next run say which branch was taken instead of leaving it to inference.
            try:
                with open(LOG_PATH, "a", encoding="utf-8", errors="replace") as _lf:
                    _lf.write("=== lcp-guard: conv=%s skipped=%s ===\n"
                              % (repr(conv)[:40], str(conv or "") == ""))
            except Exception:
                pass
        folded_n = 0
        # The folded history, handed back on `done` so the client can ADOPT it. Without
        # this the client keeps the unfolded list, the next turn crosses the threshold
        # again, and every turn re-folds instead of appending - measured reused=0 and
        # TTFT 7-9 s against 0.17 s for an appending turn.
        folded_msgs = None
        # Automatic compression: fold the middle of the chat once it reaches the soft
        # threshold, so a long conversation never has to hit the wall mid-answer. The
        # hard-wall fold below is still the backstop for a single oversized turn.
        auto_limit = 0
        if eng.max_context and self.settings.get("auto_compress", True):
            try:
                frac = float(self.settings.get("compress_at", 0.8) or 0.8)
            except (TypeError, ValueError):
                frac = 0.8
            if frac > 0:
                auto_limit = int(eng.max_context * frac)
        if (auto_limit and len(ids) > auto_limit and len(messages) > 8):
            try:
                r = _fold_try(self, mid, messages, eff, prefix, on_status, "auto-compress")
                if r:
                    messages, text, ids, folded_n, folded_msgs = r
            except Exception:
                pass
        if (eng.max_context and allow_fold and len(ids) + 40 > eng.max_context
                and len(messages) > 8):
            # Outgrew the window. Dropping turns was the old answer, and it threw the
            # conversation away silently. Fold the middle into a summary first; only
            # drop turns if folding cannot get us under the window.
            try:
                r = _fold_try(self, mid, messages, eff, prefix, on_status, "fold")
                if r:
                    messages, text, ids, folded_n, folded_msgs = r
            except Exception:
                pass
        if eng.max_context:
            # Still over the window (or folding was not possible): fall back to
            # dropping the oldest non-system turns, and say so.
            trimmed = 0
            while len(ids) + 40 > eng.max_context and len(messages) > 1:
                for i, m in enumerate(messages):
                    if m.get("role") != "system" and i < len(messages) - 1:
                        del messages[i]
                        trimmed += 1
                        break
                else:
                    break
                text = lang.render(messages, effort=eff) + self._resume_tail(prefix, eff)
                ids = lang.encode(text)
            # Still too big after dropping turns? Then it is one oversized message
            # (a pasted document). Chloe's rule: the ask is the last thing to go, so the
            # injected notes are dropped FIRST and the message is then cut in the middle,
            # keeping both ends. The old code kept only the head, which discarded the ask
            # and left the notes answering in its place (verify/tide_probe.json).
            cut = 0
            dropped_notes = False
            if len(ids) + 40 > eng.max_context and messages:
                orig = messages[-1].get("content") or ""
                body, had_notes = strip_notes(orig)
                if had_notes and body.strip():
                    messages[-1]["content"] = body
                    orig = body
                    dropped_notes = True
                    text = lang.render(messages, effort=eff) + self._resume_tail(prefix, eff)
                    ids = lang.encode(text)
                while len(ids) + 40 > eng.max_context and len(orig) > 400 and cut < 40:
                    orig = middle_cut(orig)
                    messages[-1]["content"] = orig
                    cut += 1
                    text = lang.render(messages, effort=eff) + self._resume_tail(prefix, eff)
                    ids = lang.encode(text)
            if trimmed or cut or dropped_notes:
                try:
                    on_status(f"trim {trimmed + cut}")
                except Exception:
                    pass
        if max_new is None or int(max_new) <= 0:
            # "until done". This used to be a flat 8192, which silently capped answers
            # at the old window size even when the context was larger.
            max_new = int(eng.max_context or 8192)
        max_new = max(1, min(32768, int(max_new)))
        if eng.max_context:
            # Margin 8: the engine counts the template's think-prefill and reserves
            # its own stop slot, so filling to ctx-1 gets "exceeds the context" back.
            room = eng.max_context - len(ids) - TAIL_RESERVE
            if room < 32:
                raise RuntimeError(
                    f"prompt is {len(ids)} tokens; the engine's {eng.max_context} context "
                    f"leaves no room to answer. Shorten the conversation or raise --max-context.")
            # Asking for more than the remaining room means "fill it", not "fail":
            # clamp, so a large max_tokens never kills an otherwise valid request.
            if max_new > room:
                max_new = room
        keys = sampling_keys(sampling)
        # Prompt composition, in characters: the engine exposes no per-role
        # tokenizer, so the Monitor's mix bar is labelled chars, not tokens. It
        # still shows *why* a prompt grows (assistant history accumulating) at a
        # glance, which is the signal her #5 was after.
        role_chars = {}
        for _m in messages:
            _r = str(_m.get("role") or "?")
            role_chars[_r] = role_chars.get(_r, 0) + len(str(_m.get("content") or ""))
        # Her #5 proper: TOKENS per part, not characters. Each injection has a
        # marker, so the prompt text is cut on that marker and the parts are
        # re-encoded individually. `template` absorbs the residue (chat markup,
        # think prefill, resume tail) so the segments sum to len(ids) exactly.
        breakdown = _prompt_breakdown(lang, messages, ids, eff, prefix)
        self.req_id += 1
        self.total_requests += 1
        self._answer_buf = ""            # transcript source: the ANSWER text, per turn
        # Reasoning is never transcript content: it is counted, not stored.
        self._reasoning_chars = 0
        self._caller = (caller or "").strip().lower() or "unknown"
        rec = {"id": self.req_id, "t": time.time(), "model": mid, "status": "ok",
               "prompt_tokens": len(ids), "role_chars": role_chars,
               "prompt_breakdown": breakdown}
        if _req_lcp is not None:
            rec["prompt_lcp"] = _req_lcp      # c-224: server-computed exact-extension prefix
        _gen_ids: list[int] = []
        # A resumed turn (prefix) is the same stream as the turn that was cut: seed the loop
        # detector with the prefix tail so a repeat spanning the seam is measured as one thing.
        _loop = LoopWatch(prefix=prefix)
        # OFF by default, on evidence. Three rules were tried against real turns:
        #   3 total hits  -> cut two legitimate answers (suite M1/M4 failed)
        #   6 total hits  -> missed the real 3,400-token loop entirely
        #   span 300 words-> also missed it, because the repeated phrase varies between repeats
        # Until a rule separates them, the detector reports and does not cut. Chloe's original
        # ruling stands on the evidence; the breaker stays available as an explicit setting.
        # Three breaker strategies, all runnable so the choice is measured rather than argued:
        #   report   - never cut (default; the detector still reports)
        #   count3   - cut on 3 repeats of a 6-gram (known false positives)
        #   progress - cut when novelty stays below the floor for 3 windows
        loop_mode = str(self.settings.get("loop_mode", "report") or "report").lower()
        _prog = ProgressWatch()
        self._loop_cut = False
        self._loop_cut_phrase = ""
        loop_breaker = loop_mode in ("count3", "progress")

        def _tap(ids_so_far):
            if self._loop_cut and loop_breaker:
                return
            # on_token receives the list of generated token IDs, NOT text. Decoding here
            # (only when a transcript is wanted) keeps the caller's path unchanged.
            _gen_ids[:] = list(ids_so_far)
            try:
                txt = lang.decode(ids_so_far) if hasattr(lang, "decode") else ""
                # The generated ID list includes the chat end-of-turn marker; decoding it
                # puts "<|im_end|>" in the transcript as if the model had typed it.
                for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                    txt = txt.replace(tok, "")
                # The rendered prompt opens a think block, so the decoded ids include the
                # reasoning. This is the only place the raw generation exists, so the split
                # happens here: before  is reasoning (counted), after it is the answer
                # (stored). Before this, entry 11 of the transcript held 8,044 chars of
                # reasoning glued to a 3,147-char plan with no boundary.
                # Built from chr() on purpose: the raw tag literal has been eaten by
                # tooling before, leaving an empty close marker that classifies the
                # WHOLE generation as reasoning (rfind("") == len(txt)).
                _close = chr(60) + "/think" + chr(62)
                _i = txt.rfind(_close)
                if _i >= 0:
                    self._reasoning_chars = len(txt[:_i])
                    self._answer_buf = txt[_i + len(_close):].strip()
                elif eff != "off":
                    self._reasoning_chars = len(txt)
                    self._answer_buf = ""
                else:
                    self._reasoning_chars = 0
                    self._answer_buf = txt.rstrip()
                _loop.feed_resumed(txt)
                _prog.feed(txt)
                _cut_now = ((loop_mode == "count3" and _loop.fired)
                            or (loop_mode == "progress" and _prog.fired))
                if (_cut_now and not self._loop_cut):
                    # Chloe's ruling: the breaker is justified by the 33,168-token loop. It cuts the
                    # STREAM at the first three-fold repeat; the engine call itself finishes, so this
                    # saves the reader, not the GPU - stated rather than implied.
                    self._loop_cut = True
                    on_status("loop_cut")
                    self._loop_cut_phrase = _loop.fired_phrase
            except Exception:
                pass
            if on_token:
                on_token(ids_so_far)

        try:
            result = eng.generate(ids, max_new, keys, _tap, on_status)
            # ---- Guaranteed answer: Chloe's idea 1, 2026-12-14 --------------------
            # A turn can spend its WHOLE budget inside reasoning and deliver nothing: an
            # empty bubble after 1,800 tokens. It happened twice in one session, both times
            # while asking her a question. So when a generation ends inside the think block
            # with no answer at all, close the block ourselves and spend a reserve on the
            # answer. The reserve is EXTRA budget on purpose - a worse answer beats no
            # answer - and it is capped, so cost is bounded. Disable with answer_rescue:false,
            # which is also how the falsifier proves this can fail.
            if (answer_rescue and eff != "off" and result.get("finish") == "length"
                    and not self._answer_buf and self._reasoning_chars > 0 and _gen_ids):
                _close = chr(60) + "/think" + chr(62)
                try:
                    close_ids = lang.encode(_close)
                except Exception:
                    close_ids = []
                # c-220: the rescue continuation is rendered at effort="off" from the same final
                # messages, so the model cannot think again and spend the reserve in a second
                # think block.  C1: the `eff != "off"` guard on the line above scopes this - an
                # effort-off caller has no think block to rescue from (no reasoning tokens).
                # C4: a template that rejects effort="off" is loud (status line + counter) and
                # falls back to the pre-c-220 continuation (ids + generated + closing tag).
                _r_ids = None
                try:
                    _r_ids = _rescue_off_ids(lang, messages, prefix, self._resume_tail)
                    _rc = getattr(self, "rescue_counters", None)
                    if isinstance(_rc, dict):
                        _rc["off"] = int(_rc.get("off", 0)) + 1
                except Exception as _e:
                    _why = str(_e).replace("\n", " ")[:160]
                    if on_status:
                        on_status("rescue off-render failed: %s" % _why)
                    _rc = getattr(self, "rescue_counters", None)
                    if isinstance(_rc, dict):
                        _rc["off_failed"] = int(_rc.get("off_failed", 0)) + 1
                if _r_ids is None and close_ids:
                    _r_ids = list(ids) + list(_gen_ids) + list(close_ids)
                if _r_ids:
                    _new, _room = _rescue_budget(getattr(eng, "max_context", 0),
                                                 len(_r_ids), answer_reserve)
                    if _new <= 0:
                        # c-218: at the context edge the continuation prompt cannot fit
                        # (H3 flake: ids 13257 + 3119 generated + close = 16377 > 16384 - 8);
                        # skip and keep a clean finish=length instead of an engine error.
                        if on_status:
                            on_status("rescue skipped: room=%s" % _room)
                    else:
                        if on_force_answer:
                            on_force_answer()      # transport: reasoning over, route as answer
                        if on_status:
                            on_status("answer reserve")

                        def _tap2(ids2):
                            try:
                                t2 = lang.decode(ids2)
                                for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                                    t2 = t2.replace(tok, "")
                                t2 = t2.lstrip()
                                if t2.startswith(_close):
                                    t2 = t2[len(_close):]
                                self._answer_buf = t2.strip()
                            except Exception:
                                pass
                            if on_token:
                                on_token(ids2)

                        res2 = eng.generate(_r_ids, int(_new), keys, _tap2, on_status)
                        result["tokens"] = int(result.get("tokens") or 0) + int(res2.get("tokens") or 0)
                        result["continued_tokens"] = int(res2.get("tokens") or 0)
                        result["finish"] = res2.get("finish") or "stop"
                        result["answer_rescued"] = True
        except Exception as e:
            rec.update(status="error", error=str(e)[:200])
            self.requests.append(rec)
            raise
        result["prompt_tokens"] = len(ids)
        result["folded"] = folded_n
        # Only present when a fold actually happened. The client treats absence as
        # "nothing to adopt", so the manual Compress path and this one cannot collide.
        if folded_msgs:
            result["folded_messages"] = folded_msgs
        rec["gen_index"] = int(getattr(eng, "gens", 0))   # turns since load: 1 = cold
        # One place decides which limit stopped the turn; the record, the transcript
        # and the done payload all read the same value.
        result["stopped_by"] = stop_reason(
            result.get("finish"), result.get("tokens"),
            (result.get("stats") or {}).get("prompt_tokens"),
            max_new, getattr(eng, "max_context", 0))
        if getattr(self, "_loop_cut", False):
            # The visible answer was cut by the breaker; say so, and say which repeat did it.
            # The engine call itself finishes, so this saves the reader, not the GPU.
            result["finish"] = "loop_cut"
            result["stopped_by"] = "loop"
            result["loop_cut_phrase"] = getattr(self, "_loop_cut_phrase", "")
        result["loop_mode"] = loop_mode
        result["progress"] = _prog.report()
        result["loop_report"] = _loop.report()
        rec.update(status="ok", finish=result.get("finish"),
                   output_tokens=result.get("tokens"), seconds=result.get("seconds"),
                   first_token_s=result.get("first_token_s"), stats=result.get("stats"),
                   stopped_by=result["stopped_by"],
                   folded=folded_n,   # turns folded away by auto-compress this request
                   conversation_id=conv,
                   turn=len(self.requests) + 1,
                   build_id=BUILD_ID,
                   caller=self._caller,
                   provider="local",
                   loop_mode=loop_mode,
                   loop_report=_loop.report(),
                   progress=_prog.report())
        _fts = result.get("first_token_s")
        _pms = (result.get("stats") or {}).get("prefill_ms")
        if _fts and _pms:
            # first-token time minus prefill = time spent waiting behind a live
            # generation plus the first decode step (~1/decode_tps s, negligible
            # warm). That is the queue wait, measured, not estimated from a sleep.
            rec["queue_wait_s"] = round(max(0.0, float(_fts) - float(_pms) / 1000.0), 1)
        result["queue_wait_s"] = rec.get("queue_wait_s")
        result["request_id"] = rec.get("id")
        result["caller"] = str(getattr(self, "_caller", "") or "unknown")
        result["role_chars"] = role_chars
        result["prompt_breakdown"] = breakdown
        self.requests.append(rec)
        ring_sample(self)        # her #7: one measured point per turn, never per poll
        # Server-side transcript: chats used to live only in the browser's localStorage,
        # so a conversation held through the API (or /v1) was invisible in the UI and
        # unrecoverable. One transcript here, written by whichever path finished the turn,
        # means the Chat tab can show what actually happened.
        try:
            self._record_transcript(mid, messages, result, skip=skip_transcript)
        except Exception:
            traceback.print_exc()
        try:
            # c-87 delay knob: widen the arrival -> row-write window (default 0).
            _rdms = float(os.environ.get("CHLOE_ROW_DELAY_MS") or 0)
            if _rdms > 0:
                time.sleep(_rdms / 1000.0)
            self._record_usage(mid, result, turn_id=len(self.requests), conv=conv)
        except Exception:
            traceback.print_exc()
        st = result.get("stats") or {}
        t = self.totals
        t["prompt_tokens"] += len(ids)
        t["output_tokens"] += result.get("tokens") or 0
        t["reused"] += st.get("reused") or 0
        t["prompt_ms"] += st.get("prefill_ms") or 0
        t["decode_ms"] += st.get("decode_ms") or 0
        if not t["since"]:
            t["since"] = rec["t"]
        # Report-only, so the caller can measure the rate before anything cuts a stream.
        result["loop"] = _loop.report()
        # c-208: keep this turn's pre-render inputs for the idle next-prompt prediction (UI turns
        # with a conversation id only; probes and briefs never qualify).  A4: stored only when a
        # fresh render of the same list equals the prompt this turn actually sent.
        if conv and not skip_transcript and str(self._caller or "") == "ui" and not prefix:
            try:
                self._suggest_capture_turn(conv, mid, eff, messages, text, keys, eng, result)
            except Exception:
                traceback.print_exc()
        return result

    # -- c-208 next-prompt suggestion ------------------------------------------------------------
    def _suggest_capture_turn(self, conv, mid, eff, messages, text, keys, eng, result):
        """Store the finished turn's pre-render inputs for the idle prediction (caller ui + conv id).

        A4 (Chloe): the list is kept only after a fresh render of it equals the prompt this turn
        actually sent, byte for byte - otherwise the measured cache reuse would be luck, not design.
        """
        lang = self.langs[mid]
        if lang.render(messages, effort=eff) != text:
            return
        st = result.get("stats") or {}
        cap = {"turn_id": int(getattr(eng, "gens", 0)), "epoch": int(getattr(eng, "epoch", 0)),
               "mid": mid, "effort": eff, "keys": keys,
               "messages": [dict(m) for m in messages],
               "answer": str(self._answer_buf or "").strip(),
               "last_user": _last_user_text(messages),
               "reused": int(st.get("reused") or 0),
               "output": int(result.get("tokens") or 0),
               "conv_turn": int(self.conv_turns.get(conv, 0)),
               "at": time.time()}
        with self.conv_lock:
            self.suggest_capture.pop(conv, None)
            self.suggest_capture[conv] = cap
            while len(self.suggest_capture) > suggestion.MAX_CONV:   # A3: one LRU bound
                self.suggest_capture.pop(next(iter(self.suggest_capture)), None)

    def _suggest_worth(self, cap):
        """Hermes ``_worth_predicting`` in Chloe's fields: a text answer, some history, a warm turn."""
        if not cap.get("answer"):
            return False, "not-worthy"
        msgs = cap.get("messages") or []
        if sum(1 for m in msgs if isinstance(m, dict) and m.get("role") == "assistant") < 2:
            return False, "not-worthy"
        if int(cap.get("reused") or 0) <= 0:
            return False, "not-worthy"
        if int(cap.get("output") or 0) > suggestion.MAX_OUTPUT_TURN:
            return False, "not-worthy"
        return True, ""

    def _suggest_run(self, eng, cap):
        """One prediction request on the idle engine: the turn's prompt + reply + PROMPT.

        Returns ``(text|None, reason, stats)``.  Never streams; wall capped at suggestion.WALL_MS.
        """
        lang = self.langs[cap["mid"]]
        msgs = list(cap["messages"]) + [{"role": "assistant", "content": cap["answer"]},
                                        {"role": "user", "content": suggestion.PROMPT}]
        text = lang.render(msgs, effort=cap["effort"])
        # A4: the prediction prompt must extend the turn's own prompt byte for byte, or it would
        # re-read the conversation instead of reading the warm cache.
        if not text.startswith(lang.render(cap["messages"], effort=cap["effort"])):
            return None, "not-worthy", {}
        ids = lang.encode(text)
        base_stats = {"prompt_tokens": len(ids), "max_new": suggestion.MAX_NEW}
        room = int(getattr(eng, "max_context", 0) or 0) - len(ids) - TAIL_RESERVE
        if room < suggestion.MAX_NEW:
            return None, "too-long", base_stats
        t0 = time.monotonic()
        got = {"ids": [], "stop": False}

        def tap(ids_now):
            got["ids"] = ids_now
            if not got["stop"] and (time.monotonic() - t0) * 1000.0 > suggestion.WALL_MS:
                got["stop"] = True
                eng.request_stop()

        res = eng.generate(ids, suggestion.MAX_NEW, cap.get("keys") or "", tap, None)
        wall_ms = round((time.monotonic() - t0) * 1000.0, 1)
        st = dict(res.get("stats") or {})
        st.update(base_stats)
        st.update({"wall_ms": wall_ms, "tokens": int(res.get("tokens") or 0),
                   "finish": res.get("finish"), "stopped": bool(got["stop"])})
        raw = ""
        if got["ids"]:
            try:
                raw = lang.decode(got["ids"])
                for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                    raw = raw.replace(tok, "")
                if cap["effort"] != "off":
                    ix = raw.rfind("</think>")
                    raw = raw[ix + len("</think>"):] if ix >= 0 else ""
                raw = raw.strip()
            except Exception:
                raw = ""
        if got["stop"]:
            return None, "timeout", st
        if res.get("finish") != "stop":
            return None, "truncated", st
        answer, why = suggestion.clean_suggestion(raw, cap.get("last_user") or "")
        if why:
            return None, "rejected:" + why, st
        return answer, "ok", st

    def suggest(self, conv: str, turn_id=None) -> dict:
        """c-208: one bounded next-prompt prediction for ``conv``, only while the engine is idle on
        that turn.  Pulled by the web UI right after ``done`` (Chloe c-208 ruling: default on).

        Amendment A1: ``gens_before`` is pinned at entry and compared against - never re-read from
        the live counter, which our own request would move.  The answer is published only when the
        turn is still the newest one: a newer turn, a wait, or a restarted engine -> ``stale``.
        """
        out = {"suggestion": None, "turn_id": turn_id, "reason": "", "eng_epoch": None, "stats": {}}

        def end(reason, stats=None, text=None):
            out["reason"] = reason
            if stats:
                out["stats"] = stats
            if text:
                out["suggestion"] = text
            # a plain counter, no lock: end() is called while conv_lock is held too
            self.suggest_counters[reason] = int(self.suggest_counters.get(reason, 0)) + 1
            return out

        if not self.settings.get("prompt_suggestion", True):
            return end("disabled")
        eng = self.engine
        if not (eng and eng.alive() and eng.status == "ready"):
            return end("busy")
        out["eng_epoch"] = int(getattr(eng, "epoch", 0))
        if eng.busy or int(getattr(self, "waiters", 0) or 0) > 0:
            return end("busy")
        gens_before = int(getattr(eng, "gens", 0))     # A1: pinned at entry
        epoch = out["eng_epoch"]
        with self.conv_lock:
            cap = self.suggest_capture.get(conv)
            if cap is None:
                return end("no-capture")
            if turn_id is not None:
                try:
                    if int(turn_id) != int(cap["turn_id"]):
                        return end("stale")
                except (TypeError, ValueError):
                    return end("stale")
            if (int(cap["turn_id"]) != gens_before or int(cap["epoch"]) != epoch
                    or int(cap.get("conv_turn") or 0) != int(self.conv_turns.get(conv, 0))):
                return end("stale")
            if getattr(eng, "suggesting", False):   # A10: the one flag (engine), no App-side copy
                return end("busy")
            worth, why = self._suggest_worth(cap)
            if not worth:
                return end(why)
            state = self.suggest_state.get(conv)
            if state is None:
                state = suggestion.new_state()
                self.suggest_state[conv] = state
                while len(self.suggest_state) > suggestion.MAX_CONV:   # A3: same LRU bound
                    self.suggest_state.pop(next(iter(self.suggest_state)), None)
            if not suggestion.due(state):
                return end("backoff")
            eng.suggesting = True      # A10: the single flag; handler._stream_generate pre-empts on it
        try:
            text, reason, stats = self._suggest_run(eng, cap)
        except Exception as e:          # a prediction is optional; never raise into the request
            traceback.print_exc()
            text, reason, stats = None, "error", {"error": f"{type(e).__name__}: {e}"[:200]}
        finally:
            with self.conv_lock:
                try:
                    eng.suggesting = False
                except Exception:
                    pass
        with self.conv_lock:
            stale = (self.engine is not eng
                     or int(getattr(eng, "gens", 0)) != gens_before
                     or int(getattr(eng, "epoch", 0)) != epoch
                     or int(self.conv_turns.get(conv, 0)) != int(cap.get("conv_turn") or 0))
            if not stale and text is not None:
                st = self.suggest_state.get(conv) or suggestion.new_state()
                st["offered"] = text
                self.suggest_state.pop(conv, None)
                self.suggest_state[conv] = st               # newest = the last offer made
                self.suggest_capture.pop(conv, None)        # one offer per turn
        if stale:
            return end("stale", stats)
        if text is None:
            return end(reason, stats)
        return end("ok", stats, text)
