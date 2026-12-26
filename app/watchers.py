"""watchers.py — engine bounds, stop reason, progress/loop watchers (Stage 8, cut 2); ring_sample (c-214 A1).

Placement note (c-216): sampling.py holds sampling-*parameter* keys only (sampling_keys,
_prompt_breakdown, _x_chloe); ring_sample is the engine-monitor sparkline ring buffer, so
watchers.py is its home (moved here in c-214 A1).
"""
import os
import re


ENGINE_STOP_RESERVE = 8   # measured, not assumed: see verify/window_bound.py

# Watchdog: an alive engine that emits nothing for this many seconds is stopped and an error
# is returned; the next request starts a fresh engine (ensure_engine). Override for tests with
# CHLOE_HUNG_S. 180 s is >5x the worst measured wait (33 s prefill at 124,217 tokens).
HUNG_AFTER_S = float(os.environ.get("CHLOE_HUNG_S") or 180)


def engine_bounds(window, prompt_tokens, cap=0, reserve=None) -> dict:
    """The output range the engine can actually produce for one request.

    Chloe's correction on the reachability rule: a test that derives its expectation BY CALLING
    this function is tautological and can never fail. So this helper exists for the code's use,
    and the tests derive their expectation independently from the same configuration numbers,
    then assert this function agrees.
    """
    r = ENGINE_STOP_RESERVE if reserve is None else int(reserve)
    win = int(window or 0)
    pt = int(prompt_tokens or 0)
    c = int(cap or 0)
    if not win:
        return {"window": 0, "prompt": pt, "remaining": None, "window_stop": None,
                "max_output": c if c else 0}
    remaining = win - pt
    window_stop = max(0, remaining - r)
    max_output = window_stop if not c else max(0, min(window_stop, c))
    return {"window": win, "prompt": pt, "remaining": remaining,
            "window_stop": window_stop, "max_output": max_output}


PROGRESS_WINDOW = 100     # words per measurement window
PROGRESS_FLOOR = 0.15     # novelty below this is not making progress
PROGRESS_WINDOWS = 3      # consecutive windows before the breaker may act


class ProgressWatch:
    """Novelty-based runaway detector: a loop stops introducing new content.

    Count-based rules could not separate a real loop from a legitimate list: three hits cut
    honest answers and six hits missed the runaway. This measures something different - the
    fraction of 8-grams in each 100-word window that have not appeared before. A list keeps
    finding new phrases; a loop stops.
    """

    def __init__(self, window=PROGRESS_WINDOW, floor=PROGRESS_FLOOR, windows=PROGRESS_WINDOWS,
                 n=8):
        self.window = max(20, int(window))
        self.floor = float(floor)
        self.windows = max(1, int(windows))
        self.n = max(3, int(n))
        self.seen: set = set()
        self.ratios: list[float] = []
        self.fired = False
        self._consumed = 0

    def feed(self, text: str):
        # Incremental: the tap passes cumulative text on every token, so re-reading from the start
        # made windows_seen=24,632 on a 3,400-token answer and drove every novelty ratio to 0 -
        # an instrument bug that reads exactly like a system finding.
        words = re.findall(r"[a-z0-9']+", (text or "").lower())
        n = self.n
        while len(words) >= self._consumed + self.window + n:
            chunk = words[self._consumed:self._consumed + self.window]
            grams = [tuple(chunk[i:i + n]) for i in range(0, self.window - n + 1)]
            fresh = sum(1 for g in grams if g not in self.seen)
            ratio = fresh / max(1, len(grams))
            for g in grams:
                self.seen.add(g)
            self.ratios.append(ratio)
            if (len(self.ratios) >= self.windows
                    and max(self.ratios[-self.windows:]) <= self.floor):
                self.fired = True
            self._consumed += self.window

    def report(self) -> dict:
        tail = self.ratios[-self.windows:]
        return {"windows_seen": len(self.ratios), "tail": [round(r, 3) for r in tail],
                "fired": self.fired}


def stop_reason(finish, tokens, prompt_tokens, max_new, window) -> str | None:
    """Why a turn ended, in terms that can be checked.

    finish="length" from the engine only means "a limit stopped me". The UI turned every
    one of those into "context full", which contradicts the ctx readout sitting next to
    it (420 / 65,536) whenever the per-turn cap was what ran out. The server knows both
    numbers, so it should say which.
    """
    if (finish or "") != "length":
        return None
    out = int(tokens or 0)
    cap = int(max_new or 0)
    win = int(window or 0)
    p = int(prompt_tokens or 0)
    if not win:                                   # no window known: only the cap can bind
        return "max_tokens" if (cap and out >= cap) else "length"
    # The window wins if the generation actually reached it. Testing "out >= cap"
    # first was wrong: a run that filled the window also satisfies it, so a
    # window-bound turn was reported as a cap-bound one.
    remaining = win - p
    # The engine keeps ENGINE_STOP_RESERVE tokens of the window back: three
    # window-bound runs on a 512-token window all stopped at exactly 504, not 512
    # (verify/window_bound.py). So the window's real stop point is remaining - reserve,
    # and a turn that reached it is window-bound however small the cap was.
    window_stop = remaining - ENGINE_STOP_RESERVE
    if out >= window_stop:
        return "context"
    if cap and out >= cap - 1:
        return "max_tokens"
    return "length"


LOOP_N = 6          # words in the tracked phrase
LOOP_HITS = 3       # appearances that make a phrase a suspected loop (report)
LOOP_SPAN = 300     # words: a loop repeats WITHIN this span; a list repeats ACROSS a document
# Measured: at 3 total hits the breaker cut two legitimate answers; at 6 it missed the real
# 33,168-token loop entirely. Count alone cannot separate them. Span can: a loop fires three
# times within a few hundred words, a legitimate repetition is spread through the text.


class LoopWatch:
    """Report-only repetition detector for one generation.

    Deliberately not a breaker. Cutting a stream on a heuristic can destroy a legitimate
    list, a table or a deliberate refrain, and a wrong cut is worse than a long answer.
    This only records what happened, so the real rate and the false-positive cost can be
    measured before anything cuts. It watches the decoded text, which is the only place
    the answer exists (the engine returns stats, not text).
    """

    def __init__(self, n: int = LOOP_N, hits: int = LOOP_HITS, prefix: str = ""):
        self.n = max(2, int(n))
        self.hits = max(2, int(hits))
        self.counts: dict[tuple, int] = {}
        self.positions: dict[tuple, list] = {}   # word indices, for span-based evidence
        self.flags: list[dict] = []
        self.words: list[str] = []
        self._seen = 0          # words already turned into n-grams
        self._worst = 0
        self._worst_gram: tuple = ()
        self.fired = False          # the breaker reads this; report-only mode ignores it
        self.fired_phrase = ""
        self.fired_at = 0
        # A continuation is one stream split across two generations. Keep the tail of the text
        # already produced; feed_resumed() prepends it so a phrase whose third repeat lands
        # after the boundary is counted once, not as two clean halves. Only the last LOOP_SPAN
        # words can contribute to a within-span fire, and keeping just those bounds the state.
        pwords = re.findall(r"[a-z0-9']+", (prefix or "").lower())
        self._prefix = " ".join(pwords[-LOOP_SPAN:])

    def feed_resumed(self, text: str) -> None:
        """Feed cumulative text for a turn that resumes a prefix (or has none)."""
        self.feed((self._prefix + " " + text) if self._prefix else text)

    def feed(self, text: str) -> None:
        words = re.findall(r"[a-z0-9']+", (text or "").lower())
        self.words = words
        n = self.n
        # The final word may still be growing: decoding is cumulative, and a token
        # boundary can fall mid-word ("un" + "derstanding"). Counting grams that touch
        # it made the same text score differently depending on how it was chunked.
        usable = max(0, len(words) - 1)
        start = max(0, self._seen - n + 1)
        end = max(0, usable - n + 1)
        for i in range(start, end):
            g = tuple(words[i:i + n])
            c = self.counts.get(g, 0) + 1
            self.counts[g] = c
            self.positions.setdefault(g, []).append(i)
            if c > self._worst:
                self._worst, self._worst_gram = c, g
            if c == self.hits:
                self.flags.append({"phrase": " ".join(g), "at_word": i, "run": c})
                pos = self.positions.get(g) or []
                tight = len(pos) >= self.hits and (pos[-1] - pos[-self.hits]) <= LOOP_SPAN
                if tight and not self.fired:
                    self.fired = True
                    self.fired_phrase = " ".join(g)
                    self.fired_at = i
        self._seen = max(self._seen, usable)

    def report(self) -> dict:
        return {"n": self.n, "hits": len(self.flags), "worst": self._worst,
                "phrase": " ".join(self._worst_gram) if self._worst_gram else "",
                "at_word": self.flags[0]["at_word"] if self.flags else None,
                "words": len(self.words), "fired": self.fired}


def ring_sample(app) -> None:
    """Append one ring sample per committed request, where the numbers are real.

    A sparkline must show measured turns. Sampling on a 1 s client poll invents
    plateau points between requests that no turn produced, and loses the trace on
    reload. Called from the shared generate() path so /v1 turns are included too.
    """
    try:
        eng = app.engine
        if eng is None or not app.requests:
            return
        rec = app.requests[-1]
        st = rec.get("stats") or {}
        ring = getattr(eng, "samples", None)
        if ring is None:
            ring = eng.samples = []
        ring.append({
            "t": round(float(rec.get("t") or 0), 1),
            "gen_index": rec.get("gen_index"),
            "prefill_tok_s": st.get("prefill_tok_s"),
            "decode_tok_s": st.get("decode_tok_s"),
            "ttft_s": rec.get("first_token_s"),
            "max_gap_ms": st.get("max_gap_ms"),
            "expert_hit_pct": st.get("cache_hit_pct"),
            "prompt_tokens": rec.get("prompt_tokens"),
        })
        if len(ring) > 200:
            del ring[:-200]
    except Exception:
        pass
