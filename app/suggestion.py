"""Next-prompt suggestions (c-208): the message the user is likely to type after a finished turn.

Hermes's ``agent/prompt_suggestion.py`` rules, adopted to Chloe's server:

- ``PROMPT`` verbatim and ``clean_suggestion`` with the same rejections (empty / NONE, several lines,
  > 120 chars, > 14 words, markup, the assistant's own voice, a repeat of the last user prompt).
- ``score`` / ``due``: a published offer is settled against the message the user actually sends next
  (taken = starts with the offer on a word boundary); after ``BACKOFF_AFTER`` misses in a row the
  server offers only every ``BACKOFF_EVERY``-th eligible turn until one is taken.
- ``track``: the Python twin of the web composer's rule (a new turn resets; a suggestion counts only
  for the turn it was made for and only after that turn is done) - the contract the UI implements.

Chloe's c-208 ruling (verify/chloe-c-208.md) pins what is Chloe's, not Hermes's: ``MAX_NEW`` 64,
``WALL_MS`` 2000 (wall from request start, not adaptive), the turn's effort and sampling (so the
request extends the finished turn's prompt and reads the engine's warm conversation cache), and ONE
``MAX_CONV`` bound shared by the capture and the back-off state (A3).  Nothing here writes the
transcript, the usage ledger, the turn counters or the request ring.
"""
from __future__ import annotations

import re

PROMPT = ("Predict the next message the user will type in this chat, in their own voice. "
          "Reply with only that message: one line of 2 to 12 words, no quotes, no tools. "
          "Reply NONE only if there is no plausible follow-up.")

MAX_CHARS = 120
MAX_WORDS = 14
MAX_NEW = 64                 # generation cap for the prediction request
MAX_OUTPUT_TURN = 8000       # Hermes: a turn longer than this is re-read uncached; not worth it
WALL_MS = 2000.0             # wall cap from the request start (M3: fixed, never adaptive)
BACKOFF_AFTER = 20           # consecutive offers not taken before the back-off begins
BACKOFF_EVERY = 10           # then: offer only every Nth eligible turn
MAX_CONV = 8                 # A3: capture + back-off state share this one LRU bound

# Every reason /api/suggest can return.  The client paints a suggestion only for "ok"; anything else
# is "no suggestion".  "rejected:<why>" is built from REJECT_REASONS (enumerated, never an open string).
REASONS = ("ok", "disabled", "busy", "stale", "no-capture", "backoff", "not-worthy", "too-long",
           "timeout", "truncated", "error")
REJECT_REASONS = ("empty", "no-answer", "not-one-short-line", "markup", "assistant-voice",
                  "repeats-last-prompt")

_LABEL = re.compile(r"^(?:suggestion|prediction|next|user|me)\s*:\s*", re.IGNORECASE)
# The assistant talking, not the user: "I'll run it", "Let me check", "Here's the diff", "You can...".
_ASSISTANT_VOICE = re.compile(r"^(?:i'll|i will|let me|here's|here is|you can|you could|you should)\b",
                              re.IGNORECASE)
_NO_ANSWER = frozenset({"none", "no suggestion", "nothing", "n/a"})
_MARKUP_FIRST = "[(<#*>-|"


def clean_suggestion(text, last_user_text=""):
    """``(suggestion, "")`` for a usable reply, else ``(None, why)``.  Hermes ``_rejection`` rules."""
    if not text:
        return None, "empty"
    candidate = _LABEL.sub("", str(text).strip()).strip().strip("\"'“”‘’`").strip()
    if not candidate or candidate.lower().rstrip(".!") in _NO_ANSWER:
        return None, "no-answer"
    if "\n" in candidate or len(candidate) > MAX_CHARS or len(candidate.split()) > MAX_WORDS:
        return None, "not-one-short-line"
    if candidate[0] in _MARKUP_FIRST or "**" in candidate:
        return None, "markup"
    if _ASSISTANT_VOICE.match(candidate):
        return None, "assistant-voice"
    if str(last_user_text or "").strip().lower() == candidate.lower():
        return None, "repeats-last-prompt"
    return candidate, ""


def new_state():
    """The per-conversation back-off record (Hermes ``_Backoff``)."""
    return {"offered": None, "misses": 0, "skipped": 0}


def taken(user_text, offered):
    """True when ``user_text`` starts with ``offered`` on a word boundary (accepted, maybe extended)."""
    text, guess = str(user_text or "").casefold(), str(offered or "").casefold()
    if not guess:
        return False
    return text == guess or (text.startswith(guess) and not text[len(guess)].isalnum())


def score(state, user_text):
    """Settle the previous offer against the message the user sent next.  Returns the offer scored."""
    if state is None or state.get("offered") is None:
        return None
    offered = state["offered"]
    state["offered"] = None
    if taken(user_text, offered):
        state["misses"] = 0
        state["skipped"] = 0
    else:
        state["misses"] = int(state.get("misses") or 0) + 1
    return offered


def due(state):
    """Whether this eligible turn may be offered a prediction.  Only call once the turn qualifies."""
    if state is None:
        return True
    if int(state.get("misses") or 0) < BACKOFF_AFTER:
        return True
    state["skipped"] = int(state.get("skipped") or 0) + 1
    return state["skipped"] % BACKOFF_EVERY == 0


# -- the client rule (hermes_cli/prompt_suggestion.py's twin; the web composer implements this) ------

def track(record, kind, payload):
    """The track after one frame: ``{"turn_id", "turn_done", "text", "dismissed"}``.

    A new turn resets it; a suggestion is kept only when its ``turn_id`` is the current turn and that
    turn is done; Esc marks it dismissed until the next turn's suggestion arrives.
    """
    rec = dict(record or {})
    rec.setdefault("turn_id", None)
    rec.setdefault("turn_done", False)
    rec.setdefault("text", None)
    rec.setdefault("dismissed", False)
    payload = payload if isinstance(payload, dict) else {}
    if kind == "turn.start":
        turn_id = payload.get("turn_id")
        return {"turn_id": turn_id if isinstance(turn_id, str) and turn_id else None,
                "turn_done": False, "text": None, "dismissed": False}
    if kind == "turn.done":
        return rec if rec["turn_done"] else dict(rec, turn_done=True)
    if kind == "suggestion":
        text = payload.get("text")
        if (not isinstance(text, str) or not text.strip() or rec["turn_id"] is None
                or payload.get("turn_id") != rec["turn_id"] or not rec["turn_done"]):
            return rec
        return dict(rec, dismissed=False, text=text.strip())
    if kind == "dismiss":
        return rec if rec["text"] is None or rec["dismissed"] else dict(rec, dismissed=True)
    return rec


def offered(rec, *, has_draft, busy=False, blocked=False):
    """The ghost text to paint now, or None (Hermes ``offered_prompt_suggestion``)."""
    if (not rec or rec.get("text") is None or rec.get("dismissed") or not rec.get("turn_done")
            or has_draft or busy or blocked):
        return None
    return rec["text"]


def accepts(key, *, is_composing=False, alt=False, ctrl=False, meta=False, shift=False, menu_open=False):
    """Whether a key press accepts a painted suggestion: plain Tab or RightArrow, never composing."""
    if menu_open or is_composing or alt or ctrl or meta or shift:
        return False
    return key in ("Tab", "ArrowRight")
