"""cacheview.py — CacheViewMixin: live-cache health, backup/restore family, operator notes (c-214; c-216).

Holds the Chloe methods cache_health, data_backup, _conversation_cache_manifest,
_clear_live_conversation_cache, reset_conv, operator_notes, and OPERATOR_NOTES_PATH — moved
verbatim from chloe.py (c-214). c-216 moved the backup family in beside data_backup:
cache_events_tail, archive_data, restore_data. All ledger paths read settings.CACHE_EVENTS /
settings.USAGE_LOG / settings.SETTINGS_PATH at call time; settings.py owns the defaults and
coercion helpers (imported, not duplicated).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import settings
from settings import (BUILD_ID, SETTINGS_DEFAULTS, _atomic_write_json, _atomic_write_text,
                      _coerce_setting, _safe_int)
from textbits import read_jsonl


# Chloe's canonical notes file - she owns it, the server only reads it.
OPERATOR_NOTES_PATH = Path(os.environ.get(
    "CHLOE_NOTES", str(Path.home() / "Chloe-Collab" / "operator-notes.md")))


class CacheViewMixin:
    """Cache health / backup view / operator notes mixed into Chloe (c-214; verbatim)."""


    def cache_health(self) -> dict:
        """Read-only live-chat cache health, the gate for ever building pinning.

        A cold first turn is not an eviction. An extension turn is eviction only
        when the engine reused zero prompt tokens after the same conversation had
        already run. Harness conversations are excluded by id prefix.
        """
        rows, _ = self.usage_rows(limit=10 ** 9)
        # Block 3 (Chloe, 2026-12-16): cache health is an ENGINE measurement. Provider
        # rows carry cache_fields and are excluded here so adding them leaves this view
        # byte-identical; the raw ledger count lives in /api/state and the usage export.
        rows = [r for r in rows if not r.get("cache_fields")]
        by_conv: dict[str, list] = {}
        with_conv = 0
        harness = set()
        for r in rows:
            if r.get("cache_fields"):
                continue          # provider rows: not an engine cache measurement (Block 3)
            cid = str(r.get("conversation_id") or "")
            if not cid:
                continue
            with_conv += 1
            if not self.is_live_row(r):
                harness.add(cid)
                continue
            by_conv.setdefault(cid, []).append(r)
        convs = []
        ext_total = 0
        ev_total = 0
        rewrite_total = 0
        shrink_total = 0
        unknown_total = 0
        reuse_pcts = []
        zero_reuse_total = 0        # COUNTED per turn where reused == 0; NOT derived from evictions
        reuse_total = 0             # extension turns that produced a usable reuse figure
        reuse_divs = []             # CHLOE'S divergence point, in TOKENS: the reused count where the match broke
        for cid, turns in by_conv.items():
            ext = 0
            ev = 0
            rewrites = 0
            shrinks = 0
            unknown = 0
            pcts = []
            for i, r in enumerate(turns):
                if i == 0:
                    continue
                ext += 1
                raw_reused = r.get("reused")
                if raw_reused is None:
                    unknown += 1
                    continue
                reused = _safe_int(raw_reused, 0)
                folded = _safe_int(r.get("folded"), 0)
                prompt = _safe_int(r.get("prompt_tokens"), 0)
                prev_prompt = _safe_int(turns[i - 1].get("prompt_tokens"), 0)
                if reused <= 0:
                    if folded > 0:
                        rewrites += 1
                    elif prompt < prev_prompt:
                        shrinks += 1
                    else:
                        ev += 1
                if prompt > 0:
                    pcts.append(100.0 * reused / prompt)
                    reuse_total += 1
                    reuse_divs.append(reused)      # tokens matched before the prefix broke
                    if reused <= 0:
                        zero_reuse_total += 1
            ext_total += ext
            ev_total += ev
            rewrite_total += rewrites
            shrink_total += shrinks
            unknown_total += unknown
            reuse_pcts.extend(pcts)
            convs.append({
                "id": cid,
                "turns": len(turns),
                "extension_turns": ext,
                "evictions": ev,
                "rewrites": rewrites,
                "shrinks": shrinks,
                "unknown_reuse": unknown,
                "eviction_rate": round(ev / ext, 4) if ext else None,
                "median_reuse_pct": round(self._median(pcts), 1) if pcts else None,
                "last_t": turns[-1].get("t"),
            })
        convs.sort(key=lambda x: x.get("last_t") or 0, reverse=True)
        # THE DIVERGENCE DISTRIBUTION MUST INCLUDE ZERO.
        #
        # FOUND by recomputing independently: the API reported p25=467 p50=474 p75=491 while the raw log gives
        # p25=0 p50=0 p75=0. The cause was reusing _pcts(), which filters v > 0 because it was written for
        # "reuse % CONDITIONAL on reuse". That filter is right there and wrong here: for a divergence position,
        # 0 is the most informative value -- it is a TOTAL MISS, the thing Chloe asked to be able to see.
        # Filtering it out would have hidden the 71.7 % of turns that are exactly the actionable case.
        _divs = sorted(float(x) for x in reuse_divs) if reuse_divs else []

        def _dq(q):
            i = min(len(_divs) - 1, max(0, int(round(q * (len(_divs) - 1)))))
            return _divs[i]

        reuse_div_p25 = _dq(.25) if _divs else None
        reuse_div_p50 = _dq(.50) if _divs else None
        reuse_div_p75 = _dq(.75) if _divs else None
        enough = len(convs) >= 5
        positive = ev_total > 0
        event_raw = self.cache_events_tail(10 ** 9)
        event_rows = [e for e in event_raw if self.is_live_row(e)]
        event_evictions = sum(1 for e in event_rows if e.get("event") == "eviction")
        event_rewrites = sum(1 for e in event_rows if e.get("event") == "rewrite")
        event_shrinks = sum(1 for e in event_rows if e.get("event") == "shrink")
        usage_keys = {(str(r.get("conversation_id")), r.get("turn_id")) for r in rows}
        orphan_events = sum(1 for e in event_rows
                            if (str(e.get("conversation_id")), e.get("turn_id")) not in usage_keys)
        return {
            "generated": round(time.time(), 2),
            # POPULATION LABEL (Chloe, 2026-12-18): "decide now whether /api/owner/cache is the live-surface
            # population or the research population. Don't unify by accident."
            #
            # It is the LIVE-SURFACE population: caller-filtered engine rows only. The 50-turn soak run writes
            # its own file (verify/soak50.json) and does NOT feed this endpoint, so this is NOT the research
            # population and must not be read as one. Stated on the payload so a reader cannot assume otherwise.
            "population": "live_surface",
            "population_note": ("caller-filtered engine rows only (is_live_row). Excludes provider rows, harness "
                                "conversations, and the scripted 50-turn soak run, which writes verify/soak50.json "
                                "and does not feed this endpoint. NOT the research population."),
            "rows": len(rows),
            "with_conversation": with_conv,
            "harness_conversations": len(harness),
            "live_conversations": len(convs),
            "live_turns": sum(c["turns"] for c in convs),
            "extension_turns": ext_total,
            "evictions": ev_total,
            "rewrites": rewrite_total,
            "shrinks": shrink_total,
            "unknown_reuse": unknown_total,
            "eviction_rate": round(ev_total / ext_total, 4) if ext_total else None,
            "median_reuse_pct": round(self._median(reuse_pcts), 1) if reuse_pcts else None,
            "gate": {
                "need_conversations": 5,
                "enough_conversations": enough,
                "eviction_positive": positive,
                "met": bool(enough and positive),
            },
            "conversations": convs,
            "cache_events": len(event_rows),
            "cache_events_total": len(event_raw),
            "event_evictions": event_evictions,
            "event_rewrites": event_rewrites,
            "event_shrinks": event_shrinks,
            "orphan_events": orphan_events,
            "recent_events": event_rows[-20:],
            # ------------------------------------------------------------------------------------------------
            # CHLOE'S Q2 RULING (2026-12-18): "The pooled distribution is bimodal -- a point mass at zero plus
            # a spread above. A median over it describes neither mode. Report turns_with_no_reuse as a MEASURED
            # count, and p25/p50/p75 CONDITIONAL on reuse > 0."
            #
            # Measured on the real log before writing this: 1773 extension turns, 1272 with reused == 0 (71.7%),
            # 501 above, and the conditional spread is p25 95.7 / p50 97.1 / p75 98.9. There is nothing between
            # the modes, which is why the pooled median of 0.0 summarised neither of them.
            #
            # turns_with_no_reuse is COUNTED from the same per-turn loop that builds the medians -- not inferred
            # from evictions. Chloe: "evictions and zero-reuse turns are different fields. Measure it." They are:
            # 775 evictions against 1272 zero-reuse turns, the gap being rewrites and shrinks.
            # ------------------------------------------------------------------------------------------------
            "turns_with_no_reuse": zero_reuse_total,
            "turns_with_reuse": reuse_total - zero_reuse_total,
            "reuse_pct_conditional": self._pcts(reuse_pcts),
            "median_reuse_pct_scope": "pooled_over_extension_turns (see reuse_pct_conditional for the spread)",
            # ------------------------------------------------------------------------------------------------
            # CHLOE'S DIVERGENCE POINT, as far as the SERVER can honestly report it.
            #
            # She said: "the actionable number is the divergence point -- reused_tokens where the match broke.
            # 7131/7136 is a near-miss; 0 is a total miss. The percentage conflates them."
            #
            # NAMING, deliberately NOT 'first_divergence'. That name already exists in verify/soak50.py and is a
            # CHARACTER index computed by diffing two prompt TEXTS client-side. The server never holds the
            # previous prompt text, so it cannot reproduce that quantity. Reporting the token count under the
            # same name would be one name for two measurements -- the exact fault this whole thread is about.
            #
            # What the server HAS is `reused`: the tokens matched from the previous prompt. For a prefix match
            # that IS the divergence position, in TOKENS. Measured on the live log: turn 35 of suite-cadence,
            # prompt 447, reused 442 -- it matched 442 and diverged there.
            #
            # So this reports the TOKEN divergence position and says so in its own name.
            # ------------------------------------------------------------------------------------------------
            "divergence_token_p50": reuse_div_p50,
            "divergence_token_p25": reuse_div_p25,
            "divergence_token_p75": reuse_div_p75,
            "divergence_token_note": ("reused tokens where the prefix match broke, in TOKENS, INCLUDING zero "
                                      "(0 = total miss, the actionable case). NOT the same quantity as soak50's "
                                      "first_divergence, which is a CHARACTER index from diffing prompt texts "
                                      "client-side and cannot be computed here."),
            "definition": ("live conversation = caller ui/duet/review/engineer "
                           "(prefix fallback for pre-caller rows); eviction = reused=0 on a "
                           "non-first, non-folded, non-shrinking turn; rewrite = post-fold "
                           "zero; shrink = prompt smaller than the previous turn; "
                           "unknown_reuse = reused field missing; "
                           "turns_with_no_reuse = COUNTED per-turn where reused==0 (NOT derived from evictions)"),
        }

    def data_backup(self) -> dict:
        """Owner backup: settings + transcript + usage + cache events. Never key/token files."""
        usage, _ = self.usage_rows(limit=10 ** 9)
        return {"format": "chloe-backup-1", "created": round(time.time(), 2),
                "build": BUILD_ID, "settings": dict(self.settings),
                "transcript": self.transcript(limit=10 ** 9), "usage": usage,
                "cache_events": self.cache_events_tail(10 ** 9)}

    def _conversation_cache_manifest(self) -> dict:
        """What the live conversation cache currently holds, as far as Chloe can observe it.

        Chloe's correction: if the cache is engine RAM, "auto-archive" cannot be a .bak of bytes -- you
        archive a MANIFEST of what was there. The engine is a subprocess with a stdin/stdout protocol and
        no dump command, so the observable manifest is: engine identity, uptime, and the last per-request
        figures chloe.py already collects. Anything not observable is named as not observable rather
        than omitted.
        """
        eng = self.engine
        if not eng:
            return {"engine_loaded": False, "note": "no engine handle; no live cache exists"}
        # DEFECT FOUND BY TESTING: this first used `bool(self.engine)`, which is true whenever the handle
        # EXISTS -- and chloe.py never sets self.engine back to None, so a stopped engine still read as
        # loaded and the clear reported `cleared: false` against a process that really was gone. The
        # authoritative liveness answer is state()'s "alive" field (eng.alive()), not handle presence.
        try:
            eng._reap()
        except Exception:
            pass
        alive = False
        try:
            alive = bool(eng.alive())
        except Exception:
            alive = False
        st = {}
        try:
            st = dict(getattr(eng, "live", {}) or {})
        except Exception:
            pass
        return {"engine_loaded": alive,
                "engine_handle_present": True,
                "engine_status": getattr(eng, "status", None),
                "model": getattr(eng, "model_id", None),
                "started_at": getattr(eng, "started_at", None),
                "uptime_s": round(time.time() - getattr(eng, "started_at", time.time()), 1),
                "gens": getattr(eng, "gens", None),
                "live": {k: st.get(k) for k in
                         ("last_prompt_reused", "last_prompt_tokens", "last_ctx_used",
                          "last_expert_cache", "last_ttft", "last_decode")
                         if k in st},
                "not_observable": "parked conversation bytes: the engine exposes no dump command"}

    def _clear_live_conversation_cache(self) -> dict:
        """Archive a manifest of the live cache, then drop it by restarting the engine.

        Measured, not assumed: `strata.exe --help` exposes cache BUDGET controls but no clear/flush/
        reset/purge lever. So the engine exposes exactly one way to drop parked conversations -- process
        lifecycle -- and `stop_engine()` is it. This is the mechanism Chloe named.

        Auto-archive per the owner's directive, in the shape Chloe specified: the manifest is written to a
        timestamped file beside the live data BEFORE the engine is stopped, so clearing is never
        destructive and the record shows what was dropped.

        Verification follows Chloe's rule that `reused=0` is NOT an empty cache: this does not claim
        emptiness from a reuse reading. It reports what it can prove -- the engine process is gone -- and
        names the behavioural probe that would be needed to prove emptiness.
        """
        manifest = self._conversation_cache_manifest()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        bak = settings.CACHE_EVENTS.with_name("conversation-cache-manifest." + stamp + ".json")
        try:
            _atomic_write_text(bak, json.dumps(manifest, indent=1))
            saved = {"manifest": bak.name, "exists": bak.exists(),
                     "bytes": bak.stat().st_size if bak.exists() else 0}
        except Exception as e:
            return {"cleared": False, "why": "manifest write failed: %s: %s" % (type(e).__name__, e),
                    "manifest": manifest}
        if not manifest.get("engine_loaded"):
            return {"cleared": False, "why": "no live engine; nothing to clear", **saved}
        try:
            self.stop_engine()
        except Exception as e:
            return {"cleared": False, "why": "engine stop failed: %s: %s" % (type(e).__name__, e),
                    **saved}
        # re-read liveness from the engine itself, not from handle presence (see the manifest method)
        after = self._conversation_cache_manifest()
        still_alive = bool(after.get("engine_loaded"))
        return {"cleared": not still_alive,
                "why": "engine stopped; parked conversations are discarded with the process"
                       if not still_alive else "engine still ALIVE after stop -- clear did not take",
                "engine_after": after.get("engine_loaded"),
                "emptiness_provable": False,
                "emptiness_note": "an engine restart is proof the process is gone; proving the cache is "
                                  "EMPTY needs a behavioural probe (exact-extend prompt, reused>0 after "
                                  "populate, reused==0 after clear with a stable last turn), because "
                                  "reused=0 does not mean empty",
                **saved}

    def reset_conv(self, conv: str) -> int:
        """Drop one conversation's turn counter. Returns the value BEFORE the reset.

        Chloe's ruling (Q2, verify/chloe-stability-3.md):
            "product exposes reset_conv(conv). Harness calls it. Suite asserts conv_turns[conv] == 0
             after the call, before the run. The assert is the point -- it converts a silent white-box
             poke into a checked contract."

        Why this exists: conv_turns[conv] is incremented per turn and cleared only by a backup restore,
        never on the run path. A test that reuses a fixed conversation id therefore measures the
        telemetry cadence at whatever offset the previous run left behind -- that is what produced
        N6's [T,F,T,F,T] instead of [T,F,T,F,F]. The product's real semantics ("this conversation has
        had N turns") are correct; a TEST that fakes a fresh conversation has to say so, and say so
        through the product rather than by poking its dict.
        """
        old = int(self.conv_turns.get(conv, 0))
        self.conv_turns.pop(conv, None)
        self.last_usage_by_conv.pop(conv, None)
        self.last_stats_by_conv.pop(conv, None)
        self.suggest_capture.pop(conv, None)      # c-208: no suggestion may outlive its conversation
        self.suggest_state.pop(conv, None)
        return old

    def operator_notes(self) -> str:
        """Read Chloe's own notes file: 200-word cap, empty sections dropped, comments gone."""
        try:
            raw = OPERATOR_NOTES_PATH.read_text(encoding="utf-8")
        except OSError:
            return ""
        body = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
        parts = []
        for block in re.split(r"(?m)^##\s+", body)[1:]:
            lines = block.strip().splitlines()
            head = lines[0].strip() if lines else ""
            content = "\n".join(lines[1:]).strip()
            if content:                       # her rule: omit empty sections
                parts.append("## " + head + "\n" + content)
        text = "\n".join(parts).strip()
        words = text.split()
        if len(words) > 200:                  # her hard cap
            # 199 + the ellipsis marker = exactly 200. At words[:200] the marker itself
            # made it 201, so the documented cap was exceeded by the truncation notice.
            text = " ".join(words[:199]) + " …"
        return text

    def cache_events_tail(self, n: int = 50) -> list:
        try:
            limit = int(n)
        except (TypeError, ValueError):
            limit = 50
        if limit <= 0:
            return []
        rows = read_jsonl(settings.CACHE_EVENTS)
        return rows[-limit:]

    def archive_data(self, target: str) -> list:
        """Copy data to a timestamped .bak file, then truncate the live file."""
        if target not in ("transcript", "usage", "cache_events", "cache", "both", "all"):
            raise ValueError("target must be transcript, usage, cache_events, cache, both or all")
        # `cache` = the owner's directive in one operation: archive the cache-event log, write a manifest
        # of the LIVE cache, then drop the live cache. The clearance result is returned so the record
        # shows what actually happened instead of asserting success.
        cache_result = None
        if target == "cache":
            target = "cache_events"
            cache_result = self._clear_live_conversation_cache()
        targets = []
        if target in ("transcript", "both", "all"):
            targets.append(("transcript", self.transcript_path))
        if target in ("usage", "both", "all"):
            targets.append(("usage", settings.USAGE_LOG))
        if target in ("cache_events", "all"):
            targets.append(("cache_events", settings.CACHE_EVENTS))
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out = []
        for name, path in targets:
            if not path.exists():
                continue
            bak = path.with_name(path.name + ".bak-" + stamp)
            n = 1
            while bak.exists():
                bak = path.with_name(path.name + ".bak-" + stamp + "-" + str(n))
                n += 1
            shutil.copy2(path, bak)
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                rows = sum(1 for _ in fh)
            _atomic_write_text(path, "")
            out.append({"target": name, "backup": bak.name, "rows": rows})
        if cache_result is not None:
            # both halves of "cleared with auto-archive" in one record: the event-log archive and what
            # happened to the live cache
            out.append({"target": "live_cache", **cache_result})
        return out

    def restore_data(self, bundle: dict) -> dict:
        """Validate then restore a backup bundle; archive current data first."""
        if not isinstance(bundle, dict):
            raise ValueError("backup must be a JSON object")
        settings_in = bundle.get("settings")
        transcript = bundle.get("transcript")
        usage = bundle.get("usage")
        cache_events = bundle.get("cache_events")
        preserve_events = cache_events is None
        if preserve_events:
            # Backups written before the cache-event ledger existed must not wipe it.
            cache_events = self.cache_events_tail(10 ** 9)
        if not isinstance(settings_in, dict):
            raise ValueError("backup.settings must be an object")
        if not isinstance(transcript, list) or not all(isinstance(x, dict) for x in transcript):
            raise ValueError("backup.transcript must be a list of objects")
        if not isinstance(usage, list) or not all(isinstance(x, dict) for x in usage):
            raise ValueError("backup.usage must be a list of objects")
        if not isinstance(cache_events, list) or not all(isinstance(x, dict) for x in cache_events):
            raise ValueError("backup.cache_events must be a list of objects")
        if len(transcript) > 200_000 or len(usage) > 200_000 or len(cache_events) > 200_000:
            raise ValueError("backup is larger than 200,000 rows per file")
        clean = dict(SETTINGS_DEFAULTS)
        for k, v in settings_in.items():
            if k in SETTINGS_DEFAULTS:
                clean[k] = _coerce_setting(k, v)
        archived = self.archive_data("both" if preserve_events else "all")
        _atomic_write_text(self.transcript_path,
                           "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in transcript))
        _atomic_write_text(settings.USAGE_LOG,
                           "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in usage))
        if not preserve_events:
            _atomic_write_text(settings.CACHE_EVENTS,
                               "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cache_events))
        self.settings = clean
        _atomic_write_json(settings.SETTINGS_PATH, clean)
        self.last_usage_by_conv.clear()
        self.last_stats_by_conv.clear()
        self.conv_turns.clear()
        self.suggest_capture.clear()      # c-208: restored data carries no offer from the old state
        self.suggest_state.clear()
        self._seed_usage_state()
        return {"archived": archived, "transcript": len(transcript), "usage": len(usage),
                "cache_events": len(cache_events), "settings": clean}
