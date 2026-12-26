# Chloe Code — how it fits together

One page on what runs where. For the numbers see [`measurement.md`](measurement.md); for the
evidence record names see [`evidence.md`](evidence.md).

```mermaid
flowchart LR
    B["Browser UI"] <-->|"HTTP + SSE<br/>127.0.0.1:8377"| S["Local server<br/>Rust · no Python runtime"]
    S <-->|"stdio line protocol"| E["Inference engine process<br/>Strata"]
    E <--> M[("Qwen4-35B-A3B · 8-bit<br/>16,384-token context")]
    S --- D[("Local data<br/>settings · transcript · audit")]
```

## The pieces

| Piece | What it is |
|---|---|
| **Browser UI** | Served by the local server on `127.0.0.1:8377`. Chat and threads, a live performance monitor, device health, settings and about. |
| **Local server** | A Rust binary. Serves the web UI, exposes the local API (51 routes at parity with our reference server), and talks to the engine over a stdio line protocol. Loads no Python runtime. |
| **Engine process** | A separate local inference engine (Strata) started by the server and spoken to over stdio. |
| **Model** | Qwen4-35B-A3B at 8-bit — a 35B-class mixture-of-experts, about 3B parameters active per token — with a 16,384-token context. |
| **Data** | Settings, transcript, audit and usage stay on this PC, next to the server. |

## What leaves the machine

**Nothing at inference time.** The UI and the API are bound to `127.0.0.1`; there is no signup,
and the cloud-provider switch is off by default. The “telemetry” note that appears in a prompt
is injected locally by the server into the model’s context — it is not sent anywhere.

## What we measured it on

- Windows 11, 64 GB RAM (61.4 GB usable, 4×16 GB DDR5-6000), one RTX 3090 (24 GB), no overclocking.
- Batch 1 — one request at a time, one user, nothing else running on the GPU.
- Model: Qwen4-35B-A3B at 8-bit; engine Strata; 16,384-token context; speculative decoding with
  a lookup window up to 32 tokens.

## Status

Pre-release. The engine adapter and the Python reference server are published in [`app/`](../app/)
(MIT, [`LICENSE-CODE`](../LICENSE-CODE)); the shipping app and UI are in active development and not
published. This repository is also the public record. See [`roadmap.md`](roadmap.md).

---

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
