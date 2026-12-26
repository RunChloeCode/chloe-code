"""sampling.py — sampling keys, x-chloe block, token count, prompt breakdown (Stage 8, cut 3)."""


def sampling_keys(s: dict) -> str:
    """The engine's qwen4 key string, same grammar the vendor server uses."""
    keys = ""
    t = s.get("temperature")
    if isinstance(t, (int, float)) and not isinstance(t, bool) and 0 <= float(t) <= 2:
        keys += f" temperature={float(t)!r}"
    tp = s.get("top_p")
    if isinstance(tp, (int, float)) and not isinstance(tp, bool) and float(tp) < 1:
        keys += f" top_p={float(tp)!r}"
    tk = s.get("top_k")
    if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
        keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
    mp = s.get("min_p")
    if isinstance(mp, (int, float)) and not isinstance(mp, bool) and 0 < float(mp) <= 1:
        keys += f" min_p={float(mp)!r}"
    seed = s.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        keys += f" seed={seed}"
    # Penalties. The engine's protocol key table (read out of the binary, not its
    # --help, which omits them) carries penalty_present / penalty_freq /
    # penalty_repeat / penalty_last_n. They are sent only when a caller asks for
    # them, so a request that does not mention penalties builds the same key
    # string it always did.
    for api, eng_key, lo, hi in (("presence_penalty", "penalty_present", -2.0, 2.0),
                                 ("frequency_penalty", "penalty_freq", -2.0, 2.0),
                                 ("repetition_penalty", "penalty_repeat", 0.0, 2.0)):
        v = s.get(api)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= float(v) <= hi:
            if float(v) != 0.0 or api == "repetition_penalty":
                keys += f" {eng_key}={float(v)!r}"
    ln = s.get("penalty_last_n")
    if isinstance(ln, int) and not isinstance(ln, bool) and ln >= 0:
        keys += f" penalty_last_n={min(ln, 1 << 20)}"
    return keys


# ---------------------------------------------------------------------- http
def _x_chloe(result, eng):
    """Same measurements /api/generate reports, for OpenAI-compatible clients."""
    st = result.get("stats") or {}
    w = int(getattr(eng, "max_context", 0) or 0) if eng else 0
    pr = int(result.get("prompt_tokens", 0) or 0)
    ou = int(result.get("tokens", 0) or 0)
    return {"finish": result.get("finish"),
            "gen_index": int(getattr(eng, "gens", 0)) if eng else 0,
            "ctx": {"window": w, "prompt": pr, "output": ou,
                    "free": max(0, w - pr - ou) if w else 0},
            "cache_pct": st.get("cache_hit_pct")}


ATTACH_MARK = "\U0001F4CE "        # the composer's attachment prefix, "\U0001F4CE name:\ntext"


def _tok(enc, text: str) -> int:
    """Token count of one prompt part; 0 for whitespace-only, never raises."""
    if not text or not text.strip():
        return 0
    try:
        return len(enc(text))
    except Exception:
        return 0


def _prompt_breakdown(lang, messages: list[dict], ids: list[int],
                      eff: str, prefix: str) -> dict:
    """Tokens the prompt spends on each part Chloe controls.

    Her #5 asked for prompt_breakdown{notes, telemetry, history, attachment, user}.
    The Monitor's mix bar before this was in *characters* ("the engine exposes no
    per-role tokenizer"), which is an estimate; tokens are what actually fill the
    window, so each part is cut on its own injection marker and encoded on its own.

    `total` is always len(ids) - the real prompt - and `template` holds the residue
    (chat markup, think prefill, role headers, resume tail), so the segments add up
    to exactly the number the context gauge shows.

    `system` is its own bucket (c-169: a system message used to be filed under
    `history`, which made "history 31" on a history-free brief look like a bug and
    launched a probe cycle chasing a phantom dropped system prompt). `history` is
    now strictly non-system, non-user roles (assistant turns, folded summaries).
    """
    out = {"notes": 0, "telemetry": 0, "system": 0, "history": 0, "attachment": 0,
           "user": 0, "template": 0, "total": 0}
    enc = getattr(lang, "encode", None)
    if enc is None or not ids:
        return out
    last = len(messages) - 1 if messages else -1
    for i, m in enumerate(messages):
        body = str(m.get("content") or "")
        if not body:
            continue
        role = str(m.get("role") or "")
        # The composer inlines attached files as "\U0001F4CE <name>:\n<text>" blocks
        # appended after the typed message (see sendUnlocked in app.js). That emoji
        # is the only fence there is - do not invent a [ATTACHED FILE:] marker.
        m = body.find(ATTACH_MARK)
        if m >= 0:
            out["attachment"] += _tok(enc, body[m:])
            body = body[:m]
        # operator notes sit at the head of the first turn, before the --- divider
        if i == 0 and body.lstrip().startswith("[OPERATOR NOTES"):
            cut = body.find("\n---\n")
            if cut >= 0:
                out["notes"] += _tok(enc, body[:cut])
                body = body[cut + 5:]
            else:
                out["notes"] += _tok(enc, body)
                body = ""
        # telemetry is appended to the tail of the last user turn
        if i == last and role == "user" and "[telemetry - injected" in body:
            k = body.rindex("[telemetry - injected")
            out["telemetry"] += _tok(enc, body[k:])
            body = body[:k]
        if not body.strip():
            continue
        if role == "user":
            out["user"] += _tok(enc, body)
        elif role == "system":
            out["system"] += _tok(enc, body)
        else:
            out["history"] += _tok(enc, body)
    if prefix:
        # resumed text continues the previous answer: history, not her message
        out["history"] += _tok(enc, prefix if eff == "off" else "</think>" + prefix)
    total = len(ids)
    out["total"] = total
    out["template"] = max(0, total - (out["notes"] + out["telemetry"]
                                      + out["system"] + out["history"]
                                      + out["attachment"] + out["user"]))
    return out


