"""textbits.py — pure text/context helpers split out of chloe.py (Stage 8, cut 1)."""
import json


LEAN_USER_BUDGET_CHARS = 24_000      # ~6K tokens of verbatim user words
LEAN_USER_MAX_CHARS = 4_000          # per message; a straddler is elided, not dropped
# Hermes clamps the protected tail to a share of the window (TAIL_MAX_CONTEXT_FRACTION):
# the floor alone is 61% of a 16K window and 122% of an 8K one, so on a small window the
# "protected" tail was the whole request and every fold reclaimed nothing.
TAIL_MAX_CONTEXT_FRACTION = 0.20
# scaffolding rows that are not the user's own words
_SYNTHETIC_ROW_PREFIXES = (
    "[System:", "[CONTEXT", "[PRIOR CONTEXT", "[IMPORTANT:", "[OPERATOR NOTES",
    "[telemetry", "[Earlier conversation", "[OUT-OF-BAND", "[Your active task list",
)


def _is_synthetic_row(content: str) -> bool:
    """True for scaffolding rows that carry no real user words."""
    if not isinstance(content, str) or not content.strip():
        return True
    return content.lstrip().startswith(_SYNTHETIC_ROW_PREFIXES)


def _build_verbatim_user_section(turns: list[dict]) -> str:
    """The compacted region's REAL user messages, verbatim, newest-first under a budget.

    Newest first so the cut falls on the oldest words: what survives is what is most
    likely to still be load-bearing.
    """
    collected: list[str] = []
    used = 0
    for msg in reversed(turns):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "")
        if _is_synthetic_row(content):
            continue
        remaining = LEAN_USER_BUDGET_CHARS - used
        if remaining <= 0:
            break
        text = content.strip()
        cap = min(LEAN_USER_MAX_CHARS, remaining)
        if len(text) > cap:
            text = text[: max(0, cap - 40)] + "\n[...elided to fit the summary budget]"
        collected.append("> " + text.replace("\n", "\n> "))
        used += len(text)
    if not collected:
        return ""
    return ("\n\n## User Messages (verbatim, newest first)\n" + "\n\n".join(collected) +
            "\n(Every real user message from the compacted region, quoted verbatim. "
            "These are the user's actual words and override any paraphrase of them above.)")


def _build_recovery_footer(region_len: int) -> str:
    """A deterministic pointer saying the folded turns still exist in the chat itself."""
    if region_len <= 0:
        return ""
    return ("\n\n## Context Recovery\n"
            f"The {region_len} folded message(s) are still in this chat, above the summary. "
            "If you need a detail this summary does not carry (exact wording, a number, an "
            "error message), say so and ask for it to be replayed - do not guess at lost "
            "specifics when they can be looked up.")




NOTES_MARKER = "\n\n---\n\n"
MIDCUT_MARK = "\n\n[...middle of this message truncated to fit the context...]\n\n"


def strip_notes(content: str, marker: str = NOTES_MARKER) -> tuple[str, bool]:
    """Split the injected operator-notes block off the front of a user message.

    The notes are standing context the server added; the human's ask sits after the marker.
    Returns (body, had_notes). If there is no notes block, the content is returned untouched.
    """
    if content.startswith("[OPERATOR NOTES") and marker in content:
        _notes, body = content.split(marker, 1)
        return body, True
    return content, False


def middle_cut(content: str, keep: float = 0.72) -> str:
    """Shorten a message by removing its middle, keeping both ends.

    Keeping the HEAD alone (what this did before) throws away the ask whenever the ask is at
    the end - which is how a 12-paragraph prompt produced an answer about the operator notes
    instead of about tide tables (verify/tide_probe.json). Keeping both ends preserves the
    instruction whether it leads or follows the material, and the marker says a cut happened.
    """
    keep = max(0.2, min(0.9, float(keep)))
    if len(content) <= 600:          # nothing to gain and everything to lose
        return content
    head_n = int(len(content) * keep / 2)
    tail_n = int(len(content) * keep / 2)
    if head_n + tail_n >= len(content):
        return content
    return content[:head_n] + MIDCUT_MARK + content[-tail_n:]


def fold_split(messages, keep_last: int = 3):
    """Split a conversation for folding: (head, middle, tail).

    The tail is kept verbatim, so this is where the current ask has to live. GATE 0 fixed the
    trim; this is the same invariant for the fold path, as a pure function so it can be tested
    without an engine.
    """
    msgs = [m for m in (messages or []) if (m or {}).get("content")]
    keep_last = max(1, min(20, int(keep_last or 3)))
    tail_n = keep_last * 2
    if len(msgs) <= tail_n + 1:
        return [], [], msgs            # nothing to fold
    head = [msgs[0]] if msgs[0].get("role") == "system" else []
    body = msgs[len(head):]
    return head, body[:-tail_n], body[-tail_n:]


def read_jsonl(path) -> list:
    """Every JSON object in a JSONL file, in file order (c-289 dedupe of 4 readers).

    Forward read, not seek-from-end: all four callers already read the whole file and slice the
    tail, so the complexity class is unchanged. Blank lines and corrupt lines (`ValueError`) are
    skipped. `OSError` returns [] - missing and unreadable are deliberately indistinguishable
    here (the UI callers only need "no rows"); a caller that must tell them apart cannot use it.
    """
    rows = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return rows


