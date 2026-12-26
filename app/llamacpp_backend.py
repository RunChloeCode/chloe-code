"""llamacpp_backend.py — Engine-shaped wrapper over llamacpp.LlamaCppEngine (c-397).

Lets chloe's chat path (chat.py -> ensure_engine -> eng.generate) use a llama-server (HTTP,
OpenAI-free /completion API) instead of a Strata engine child process. Selected when the model
spec in models.json carries "backend": "llamacpp"; the endpoint comes from the spec's "endpoint"
or env CHLOE_LLAMACPP_URL (default http://127.0.0.1:18435).

The wrapper mirrors the attributes/methods engine.Engine exposes to chloe: model_id, status,
error, max_context, busy, suggesting, gens, samples, tok_s_peak, live, proc, on_load_progress,
_end_ids, start(), stop(), _reap(), request_stop(), alive(), generate(), tail_log().
"""
from __future__ import annotations

import os
import time
from urllib.parse import urlparse

import llamacpp

DEFAULT_URL = "http://127.0.0.1:18435"

# sampling_keys() names (Strata key grammar) -> llama.cpp /completion names
KEY_MAP = {
    "penalty_present": "presence_penalty",
    "penalty_freq": "frequency_penalty",
    "penalty_repeat": "repeat_penalty",
    "penalty_last_n": "repeat_last_n",
}


def parse_keys(keys: str) -> dict:
    """' temperature=0.0 top_k=20 seed=1234' -> {'temperature': 0.0, 'top_k': 20, 'seed': 1234}."""
    out = {}
    for tok in (keys or "").split():
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        k = KEY_MAP.get(k, k)
        try:
            out[k] = float(v) if any(c in v for c in ".eE") else int(v)
        except ValueError:
            continue
    return out


class LlamaCppAdapter:
    """Engine surface used by chloe, backed by one llama-server endpoint."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.model_id = spec.get("id", "")
        ep = (spec.get("endpoint") or os.environ.get("CHLOE_LLAMACPP_URL") or DEFAULT_URL).strip()
        u = urlparse(ep)
        self.endpoint = ep
        self._lc = llamacpp.LlamaCppEngine(llamacpp.Spec(
            name=self.model_id,
            model_path=spec.get("model_path") or spec.get("tokenizer_gguf") or "",
            host=u.hostname or "127.0.0.1",
            port=int(u.port or 80),
            build=spec.get("build"),
            n_ctx=spec.get("max_context") or None,
            shutdown=False,
        ))
        self.status = "stopped"
        self.error = ""
        self.max_context = 0
        self.busy = False
        self.suggesting = False
        self.gens = 0
        self.samples = []
        self.tok_s_peak = None
        self.live = {"state": "stopped", "prompt_done": 0, "prompt_total": 0,
                     "generated": 0, "tok_s": None, "phase": None}
        self.on_load_progress = None
        self._end_ids = set()
        self.proc = None
        self._job = None
        self.started_at = 0.0
        self.backend = "llamacpp"
        self.build = ""                 # c-399/A2: build_info from /props, surfaced in /api/state

    # -- lifecycle -----------------------------------------------------------
    def start(self):
        self.status = "starting"
        self.live["state"] = "starting"
        self.error = ""
        try:
            self._lc.start()
            self.max_context = int(self._lc.max_context or 0)
            self.build = str(getattr(self._lc, "build", "") or "")
            self.status = "ready"
            self.live["state"] = "idle"
            self.started_at = time.time()
        except Exception as e:                       # noqa: BLE001
            self.status = "error"
            self.live["state"] = "error"
            self.error = f"{type(e).__name__}: {e}"[:500]

    def stop(self):
        try:
            self._lc.stop()
        except Exception:                           # noqa: BLE001
            pass
        self.status = "stopped"
        self.live["state"] = "stopped"

    def _reap(self):
        return None

    def request_stop(self):
        return None

    def alive(self) -> bool:
        return self.status == "ready"

    def tail_log(self, n: int = 40):
        return []

    # -- generation -----------------------------------------------------------
    def generate(self, prompt_ids, max_new: int, keys: str = "", on_token=None, on_status=None) -> dict:
        kd = parse_keys(keys)
        t0 = time.monotonic()
        r = self._lc.generate(prompt_ids, max_new, keys=kd or None,
                              on_token=on_token, on_status=on_status)
        wall = max(time.monotonic() - t0, 0.001)
        n = len(r.get("tokens") or [])
        t = r.get("timings") or {}
        return {
            "finish": str(r.get("finish")),
            "tokens": n,
            "seconds": round(wall, 2),
            "first_token_s": round(float(r.get("first_token_s") or 0.0), 2),
            "_ttft_source": "llamacpp_http_post_to_first_token",
            "tok_s": round(n / wall, 2),
            "tok_s_decode": round(float(r.get("tok_s_decode") or 0.0), 2),
            "stats": None,
            "timings": t,
            "prefill_tok_s": r.get("prefill_tok_s"),
            "stop_type": r.get("stop_type"),
            "error": r.get("error"),
        }
