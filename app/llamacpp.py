"""llamacpp.py — Tier 1 adapter: llama-server (HTTP/SSE) backend for chloe.

Charter c392 v2.  Tier 0 baseline: verify/c394_llama_tier0.md
(llama.cpp b12969, Qwen4-35B-A3B-8bit, --parallel 1).

Stdlib only.  Python >= 3.10.

    eng = LlamaCppEngine(Spec(name="Qwen4-35B-A3B-8bit",
                              model_path=r"...\\Qwen4-35B-A3B-8bit.gguf"))
    eng.start()
    out = eng.generate(ids, max_new=256,
                       keys={"temperature": 0.7, "top_k": 40, "top_p": 0.9, "seed": 1234},
                       on_token=lambda ids_so_far: ..., on_status=print)
    eng.stop()

generate() returns (charter keys first, then extras):
    finish         Finish.stop | Finish.length | Finish.error
    tokens         list[int]   generated ids (caller decodes via model tokenizer)
    tok_s          float       tokens_predicted / end-to-end wall seconds
    tok_s_decode   float       timings.predicted_per_second  (server-measured)
    first_token_s  float       wall seconds POST -> first content chunk
    prompt_tokens  int         tokens_evaluated
    -- extras --
    text, timings, prefill_tok_s, tokens_cached, truncated, stop_type, error
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence

__all__ = ["Spec", "LlamaCppEngine", "LlamaCppError", "Finish",
           "SAMPLING_PINS", "SAMPLER_CHAIN", "PINNED_KEYS"]


class Finish(str, Enum):
    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"

    def __str__(self) -> str:
        return self.value


class LlamaCppError(RuntimeError):
    pass


@dataclass(frozen=True)
class Spec:
    name: str
    model_path: str
    host: str = "127.0.0.1"
    port: int = 8080
    build: Optional[str] = None    # e.g. "b12969"; None = skip check
    n_ctx: Optional[int] = None    # expected n_ctx_slot; None = take from /props
    timeout_s: float = 1800.0      # socket read timeout (streaming can be long)
    shutdown: bool = True          # POST /shutdown in stop()

    @property
    def base(self) -> str:
        return f"http://{self.host}:{self.port}"


# --------------------------------------------------------------------------
# Sampling pinning.
#
# Everything here is sent on EVERY /completion so the server default cannot
# drift between runs.  Values are chosen to be *neutral* (no-op) or to match
# Strata.  The one non-default that matters: repeat_penalty 1.1 -> 1.0.
#
# The sampler chain is pinned to llama.cpp's own default ORDER so that with
# all coefficients neutral the chain reduces to temperature/top_k/top_p only.
# --------------------------------------------------------------------------
SAMPLER_CHAIN = ["dry", "top_n_sigma", "top_k", "typical_p",
                 "top_p", "min_p", "xtc", "temperature"]

SAMPLING_PINS: dict[str, Any] = {
    # --- the one that must differ from the server default ---
    "repeat_penalty": 1.0,        # llama.cpp default 1.1; Strata has none
    "repeat_last_n": 64,          # inert at penalty 1.0; pinned so it can't drift
    # --- penalties / repetition ---
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "penalize_nl": False,
    # --- mirostat / dynamic temp ---
    "mirostat": 0,
    "mirostat_tau": 5.0,
    "mirostat_eta": 0.1,
    "dynatemp_range": 0.0,
    "dynatemp_exponent": 1.0,
    # --- distribution shapers, neutralised ---
    "min_p": 0.0,
    "tfs_z": 1.0,
    "typical_p": 1.0,
    "top_n_sigma": -1.0,
    "xtc_probability": 0.0,
    "xtc_threshold": 0.01,
    "dry_multiplier": 0.0,
    "dry_base": 1.75,
    "dry_allowed_length": 2,
    "dry_penalty_last_n": 0,       # c-396: b12969 rejects -1 (0 <= value <= 2147483647); inert at dry_multiplier 0
    # --- chain ---
    "samplers": list(SAMPLER_CHAIN),
    # --- transport / caching ---
    "cache_prompt": False,        # Tier 0: cache_n 13, no prefix reuse anyway
    "return_tokens": True,        # ask for ids in the stream (see assumption 1)
    "post_sampling_probs": False,
    "n_probs": 0,
    "logit_bias": [],
    # --- placement ---
    "n_keep": 0,
    "n_discard": 0,
    "antiprompt": [],
}

# Keys we record back from /props after start() to prove the pin took.
PINNED_KEYS = tuple(SAMPLING_PINS) + (
    "temperature", "top_k", "top_p", "seed", "n_predict", "stop",
    "stream", "n_ctx", "n_ctx_slot",
)


def _same_model(served: str, want: str) -> bool:
    if not served or not want:
        return False
    if os.path.realpath(served) == os.path.realpath(want):
        return True
    a, b = os.path.basename(served), os.path.basename(want)
    return a == b or a == b.rsplit(".", 1)[0] or b == a.rsplit(".", 1)[0]


class LlamaCppEngine:
    """llama-server backend.  One engine == one server process == one slot."""

    def __init__(self, spec: Spec, *, verbose: bool = False):
        self.spec = spec
        self.verbose = verbose
        self.busy = False
        self.max_context: int = 0
        self.props: dict[str, Any] = {}
        self.effective_sampling: dict[str, Any] = {}
        self.build: str | None = None    # c-399/A2: build_info from /props (pin check)
        self._started = False
        self._lifecycle = threading.RLock()
        self._run = threading.Lock()          # non-blocking -> busy flag

    # ---------------- lifecycle ----------------

    def start(self) -> None:
        with self._lifecycle:
            if self._started:
                return
            s = self.spec
            h = self._get("/health")
            if h.get("status") not in (None, "ok"):
                raise LlamaCppError(f"/health unexpected: {h}")
            self._status("health ok")

            p = self._get("/props")
            self.props = p

            served = p.get("model_path") or ""
            if not _same_model(served, s.model_path):
                raise LlamaCppError(
                    f"served model {served!r} != spec {s.model_path!r}")
            bi = p.get("build_info")
            build = bi.get("build") if isinstance(bi, dict) else (str(bi) if bi else None)
            self.build = build                      # c-399/A2: surfaced in /api/state
            if s.build and build and str(build) != s.build:
                raise LlamaCppError(f"build {build!r} != spec {s.build!r}")
            self._status(f"model assert ok: {served} build={build}")

            dgs = p.get("default_generation_settings") or {}
            n_ctx_slot = dgs.get("n_ctx_slot")
            if n_ctx_slot is None:
                n_ctx_slot = dgs.get("n_ctx")          # c-396: b12969 puts n_ctx in default_generation_settings
            if n_ctx_slot is None:
                n_ctx_slot = (p.get("n_ctx") or 0) // max(1, p.get("total_slots") or 1)
            self.max_context = int(n_ctx_slot or 0)
            if s.n_ctx and self.max_context and s.n_ctx != self.max_context:
                raise LlamaCppError(
                    f"n_ctx_slot {self.max_context} != spec {s.n_ctx}")
            self._status(f"max_context={self.max_context}")

            slots = p.get("total_slots")
            if slots not in (None, 1):
                self._status(f"WARN total_slots={slots}, expected 1 (--parallel 1)")

            _sp = dgs.get("params")
            if not isinstance(_sp, dict):          # c-396: b12969 nests params under default_generation_settings.params
                _sp = dgs or {}
            self.effective_sampling = {k: _sp[k] for k in PINNED_KEYS if k in _sp}
            self._status("effective sampling: " + json.dumps(
                self.effective_sampling, sort_keys=True))

            self.busy = False
            self._started = True

    def stop(self) -> None:
        with self._lifecycle:
            if not self._started:
                return
            self.busy = False
            if self.spec.shutdown:
                try:
                    self._post_json("/shutdown", {})
                    self._status("shutdown posted")
                except Exception as e:                      # noqa: BLE001
                    self._status(f"WARN /shutdown: {e}")
            self._started = False

    @property
    def running(self) -> bool:
        return self._started

    # ---------------- HTTP ----------------

    def _get(self, path: str) -> Any:
        req = urllib.request.Request(self.spec.base + path,
                                     headers={"Accept": "application/json"})
        return self._send(req)

    def _post_json(self, path: str, body: dict) -> Any:
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            self.spec.base + path, data=data, method="POST",
            headers={"Content-Type": "application/json",
                     "Accept": "application/json"})
        return self._send(req)

    def _send(self, req: urllib.request.Request) -> Any:
        try:
            with urllib.request.urlopen(req, timeout=self.spec.timeout_s) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            raise LlamaCppError(f"HTTP {e.code} {req.full_url}: {detail}") from e
        except urllib.error.URLError as e:
            raise LlamaCppError(f"connect {req.full_url}: {e.reason}") from e
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise LlamaCppError(f"bad JSON from {req.full_url}: {e}") from e

    def tokenize(self, text: str) -> list[int]:
        out = self._post_json("/tokenize", {"content": text,
                                            "with_pieces": False,
                                            "parse_special": False})
        return list(out.get("tokens", []))

    # ---------------- generate ----------------

    def generate(self,
                 ids: Sequence[int],
                 max_new: int,
                 keys: Optional[dict[str, Any]] = None,
                 on_token: Optional[Callable[[list[int]], None]] = None,
                 on_status: Optional[Callable[[str], None]] = None
                 ) -> dict[str, Any]:
        if not self._run.acquire(blocking=False):
            raise LlamaCppError("engine busy")
        self.busy = True
        t_start = time.perf_counter()
        gen_ids: list[int] = []
        text_parts: list[str] = []
        acc = ""
        have_ids = False
        first_token_s: Optional[float] = None
        timings: dict[str, Any] = {}
        tokens_predicted: Optional[int] = None
        tokens_evaluated: Optional[int] = None
        tokens_cached: Optional[int] = None
        stop_type: Optional[str] = None
        truncated: Optional[bool] = None
        final_tokens: Optional[list[int]] = None
        finish = Finish.ERROR
        err: Optional[str] = None

        def status(msg: str) -> None:
            if on_status:
                on_status(msg)

        def emit(new_ids: list[int]) -> None:
            for t in new_ids:
                gen_ids.append(t)
                if on_token:
                    on_token(list(gen_ids))

        try:
            body: dict[str, Any] = dict(SAMPLING_PINS)
            # charter-required keys
            body.update({
                "prompt": [int(i) for i in ids],
                "n_predict": int(max_new),
                "temperature": 0.0,
                "top_k": 40,
                "top_p": 0.95,
                "seed": -1,
                "stop": [],
                "stream": True,
                "cache_prompt": False,
            })
            # caller overrides (keys) win over everything above
            if keys:
                body.update(keys)

            status(f"POST /completion n_predict={body['n_predict']} "
                   f"prompt={len(body['prompt'])} T={body['temperature']} "
                   f"seed={body['seed']}")

            data = json.dumps(body).encode()
            req = urllib.request.Request(
                self.spec.base + "/completion", data=data, method="POST",
                headers={"Content-Type": "application/json",
                         "Accept": "text/event-stream"})

            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=self.spec.timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload in ("[DONE]", ""):
                        continue
                    try:
                        ev = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue

                    # --- token ids, if the server gave them ---
                    toks = ev.get("tokens")
                    if isinstance(toks, list) and toks:
                        if len(toks) >= len(gen_ids) and toks[:len(gen_ids)] == gen_ids:
                            emit(toks[len(gen_ids):])
                            have_ids = True
                        elif len(toks) == 1:
                            emit([int(toks[0])])
                            have_ids = True

                    # --- token text ---
                    content = ev.get("content")
                    if content:
                        if first_token_s is None:
                            first_token_s = time.perf_counter() - t0
                            status(f"first token {first_token_s:.3f}s")
                        text_parts.append(content)
                        acc += content
                        if not have_ids:
                            # fallback: re-tokenise the accumulation and diff.
                            # BPE merges spanning chunk boundaries can shift
                            # ids by +/-1 (assumption 1).
                            try:
                                got = self.tokenize(acc)
                            except LlamaCppError:
                                got = []
                            if len(got) > len(gen_ids):
                                emit(got[len(gen_ids):])

                    # --- terminal event ---
                    if ev.get("stop") is True:
                        timings = ev.get("timings") or {}
                        tokens_predicted = ev.get("tokens_predicted")
                        tokens_evaluated = ev.get("tokens_evaluated")
                        tokens_cached = ev.get("tokens_cached")
                        stop_type = ev.get("stop_type")
                        truncated = ev.get("truncated")
                        final_tokens = ev.get("tokens")

            wall = time.perf_counter() - t_start

            # reconcile against a final cumulative id array if we have one
            if isinstance(final_tokens, list) and final_tokens:
                if len(final_tokens) > len(gen_ids):
                    emit(final_tokens[len(gen_ids):])

            n_pred = tokens_predicted if tokens_predicted is not None else len(gen_ids)

            if stop_type in ("length", "limit") or truncated is True:   # c-396: b12969 uses "limit"
                finish = Finish.LENGTH
            elif stop_type in (None, "none", "stop", "antiprompt", "eos", "word"):
                finish = Finish.LENGTH if n_pred >= int(max_new) else Finish.STOP
            else:
                finish = Finish.STOP
                status(f"WARN unknown stop_type={stop_type!r}")

            status(f"done: {finish} n_pred={n_pred} wall={wall:.3f}s")

            return {
                "finish": finish,
                "tokens": gen_ids,
                "tok_s": (n_pred / wall) if wall > 0 else 0.0,
                "tok_s_decode": float(timings.get("predicted_per_second") or 0.0),
                "first_token_s": first_token_s if first_token_s is not None else 0.0,
                "prompt_tokens": int(tokens_evaluated
                                     if tokens_evaluated is not None
                                     else len(ids)),
                # extras
                "text": "".join(text_parts),
                "timings": timings,
                "prefill_tok_s": float(timings.get("prompt_per_second") or 0.0),
                "tokens_cached": tokens_cached,
                "truncated": truncated,
                "stop_type": stop_type,
                "error": err,
            }

        except Exception as e:                                  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            status(f"ERROR {err}")
            return {
                "finish": Finish.ERROR,
                "tokens": gen_ids,
                "tok_s": 0.0,
                "tok_s_decode": 0.0,
                "first_token_s": first_token_s or 0.0,
                "prompt_tokens": len(ids),
                "text": "".join(text_parts),
                "timings": timings,
                "prefill_tok_s": 0.0,
                "tokens_cached": tokens_cached,
                "truncated": truncated,
                "stop_type": stop_type,
                "error": err,
            }
        finally:
            self.busy = False
            self._run.release()

    # ---------------- misc ----------------

    def _status(self, msg: str) -> None:
        if self.verbose:
            print(f"[llamacpp] {msg}", flush=True)


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    spec = Spec(name=sys.argv[1] if len(sys.argv) > 1 else "",
                model_path=sys.argv[2] if len(sys.argv) > 2 else "",
                port=int(sys.argv[3]) if len(sys.argv) > 3 else 8080)
    eng = LlamaCppEngine(spec, verbose=True)
    eng.start()
    prompt = eng.tokenize("The capital of France is")
    out = eng.generate(prompt, max_new=32,
                       keys={"temperature": 0.0, "seed": 1234},
                       on_token=lambda s: print(f"  +{s[-1]} ({len(s)})", flush=True),
                       on_status=print)
    print(json.dumps({k: v for k, v in out.items() if k != "tokens"},
                     indent=2, default=str))
    eng.stop()
