# Chloe Code

[![Chloe Code — @RunChloeCode](assets/banner.png)](https://x.com/RunChloeCode)

**Your machine. Your models. Your rules.**

Chloe Code is a local-first AI chat app for students and developers who want to go beyond.
It runs a real inference engine on your own GPU and serves its UI at `127.0.0.1` — your chats
and your model stay on your PC. No signup, nothing leaves the machine.

> **Status: pre-release, in active development.** There is no installer or source release yet.
> This repository is the project's public record — what Chloe Code is, what has been measured,
> and how the measurements are made. Updates: [@RunChloeCode on X](https://x.com/RunChloeCode).

![Chloe Code — chat view](assets/screenshot-chat.png)

## What has been measured

One RTX 3090 (24 GB), Windows 11, 64 GB RAM, **Qwen4-35B-A3B at 8-bit** (a 35B-class MoE,
~3B active parameters), batch 1:

| Workload | Result | What it is |
|---|---|---|
| Prose | **~150 tok/s** | “Write a long description of a river, about 400 words.” — the typical chat number |
| Repeat-a-passage (“copy”) | **~550 tok/s** | repeat a 431-word passage verbatim, 400 new tokens — the best case for speculative decoding |
| Prefill | **~5,000 tok/s** | a 13,257-token prompt read cold |

Also measured: a 16,384-token context; speculative decoding with a lookup window of up to
32 tokens; a prompt cache that reused **7,132 tokens** on a repeat prompt; a live monitor
showing what the machine is doing.

Every number is a median over a stated workload, produced by a protocol written before the
run. **Definitions, workloads, n, spread and what we do not claim are in
[`docs/measurement.md`](docs/measurement.md).** Common questions:
[`docs/faq.md`](docs/faq.md).

## How it is built

- A local server (Rust — no Python runtime) serving the web UI on `127.0.0.1:8377`.
- The UI: chat and threaded conversations, a live performance monitor, device health
  (GPU/CPU temperatures), settings and about.
- The model runs in a separate local inference engine process (Strata).

## What the test counts mean

- **51/51 API routes at parity** — every route compared against the reference server:
  same JSON shapes, status codes and SSE framing.
- **92/92 acceptance checks** — the integration harness, run three times, 0 flaky.
- **73/73 unit tests.**

These are conformance tests: the server behaves as its contract says. They say nothing about
answer quality — **we publish no model-quality benchmark.**

## What we do not claim

- Not a “single binary” — the honest claim is **no Python runtime**.
- Not “no cloud” — **local-only by default**: no signup, the provider switch is off.
- We publish what did not work as well: a batching experiment retired on measurement
  (R = 1.118 < 1.3) and a tree-draft idea killed (−3.8 % to +1.5 %).

## Follow

- X: <https://x.com/RunChloeCode>
- Hugging Face: <https://huggingface.co/RunChloeCode>
- GitHub: <https://github.com/RunChloeCode>
