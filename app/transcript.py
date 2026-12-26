"""Message-flow invariants for the agent transcript.

WHY THIS FILE EXISTS, AND WHY IT IS NOT A GATE (Chloe's ruling, 2026-12-17):

The Hermes harness reference states strict role alternation as a hard invariant. That rule
applies to transcripts carrying NATIVE tool_calls, where every assistant tool call must be
paired with one tool result before the next assistant turn, or the provider returns 400.

This engine does NOT use native tool_calls. The model emits fenced text - a ```tool_call
block containing {"tool": ..., "args": ...} - and the reply goes back to the provider as
ordinary assistant/user text with no tool_call_id anywhere on the wire. So the 400 that the
alternation rule exists to prevent cannot be produced here. Sources: FlexAI's OpenAI
compatibility page (tool -> user is accepted on every served model, and gateways normalise
it for template-strict models), Meta's API docs (the pairing rule is about tool_call_id).

RETURN CONDITION: the runtime grammar returns the day native tool_calls are enabled. If a
future change stops sending fenced text and starts sending `tools`/`tool_calls` to a
provider, the full alternation rule becomes load-bearing and this file is where it lives.

Meanwhile the checks below are INSTRUMENTATION, not enforcement: callers count anomalies and
report them. A check that can fire on a legal transcript must never be able to end a run -
that trains people to ignore it, and the first real firing is then disbelieved.

Two sequences that are LEGAL and must not be flagged (checked against this engine directly):
    assistant -> tool -> assistant -> tool     two calls in one reply
    assistant -> tool                          a run parked awaiting approval
"""
ROLES = ("system", "user", "assistant", "tool")

# which roles may FOLLOW a given role
LEGAL_NEXT = {
    "system": ("user", "assistant"),
    "user": ("assistant", "tool"),      # tool: a scripted result before the first model call
    "assistant": ("tool", "user", "assistant"),   # assistant->assistant only with tool_calls
    "tool": ("assistant", "tool", "user"),        # tool->tool: one result per call in a batch
}


def check_transcript(messages, allow_tool_first=False):
    """Return a list of violations: [(index, reason)]. Empty list means the shape is legal.

    A violation is reported with the index of the message that breaks the rule, so the caller
    can name the exact append that did it rather than the whole transcript.

    `allow_tool_first` exists for tests and for fragments: a two-message snippet
    [tool, assistant] is testing the PAIR, not whether a transcript may open with a result.
    """
    bad = []
    prev = None
    for i, m in enumerate(messages or []):
        role = (m or {}).get("role")
        if role not in ROLES:
            bad.append((i, "unknown role %r" % (role,)))
            prev = role
            continue
        if prev is None:
            if role == "tool" and not allow_tool_first:
                bad.append((i, "a tool result cannot be the first message"))
            prev = role
            continue
        if role not in LEGAL_NEXT.get(prev, ()):
            bad.append((i, "%s -> %s" % (prev, role)))
        # assistant -> assistant is legal ONLY when the first carries a tool call, because the
        # providers accept an assistant turn followed by another assistant turn only in that
        # shape. A bare assistant -> assistant is the bug this module exists to catch.
        if prev == "assistant" and role == "assistant":
            if not (messages[i - 1] or {}).get("tool_calls"):
                bad.append((i, "assistant -> assistant with no tool call between them"))
        prev = role
    return bad


def count_anomalies(messages):
    """How many shape anomalies a transcript carries. INSTRUMENTATION: never raises.

    Chloe's amendment 1: a counter in the run record, not a log line - a log nobody reads is
    not a measurement, a field in the record is. A transcript that fails these checks is still
    sendable in this engine (see the module docstring), so this must not be able to end a run.
    """
    try:
        return len(check_transcript(messages, allow_tool_first=True))
    except Exception:
        return -1          # -1 = the check itself failed; distinguishable from 0 = clean


def assert_transcript(messages, where=""):
    """Raise on a violation.

    NOT called from the loop. Chloe's ruling: with no native tool_calls on the wire this rule
    has no real failure to prevent, so it stays available for tests and for the day native
    tool_calls are enabled - it must not become a way for a legitimate run to end.
    """
    bad = check_transcript(messages)
    if bad:
        i, why = bad[0]
        raise TranscriptShapeError("%s: illegal transcript at message %d (%s)"
                                   % (where or "transcript", i, why))
    return True


class TranscriptShapeError(AssertionError):
    """A transcript that no provider will accept, caught before it reaches one."""
