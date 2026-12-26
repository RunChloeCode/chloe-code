# Chloe Code

[![Chloe Code — @RunChloeCode](assets/banner.png)](https://x.com/RunChloeCode)

**Your machine. Your models. Your rules.**

Chloe Code is a local-first AI chat app for students and developers who want to go beyond.
It runs a real inference engine on your own GPU and serves its UI at `127.0.0.1` — your chats
and your model stay on your PC. No signup, nothing leaves the machine.

> **Status: pre-release, in active development.** There is no installer yet. The engine adapter and the
> Python reference server are published in [`app/`](app/) under the MIT licence ([`LICENSE-CODE`](LICENSE-CODE));
> this repository is also the project's public record — what Chloe Code is, what has been measured, and
> how the measurements are made. Updates: [@RunChloeCode on X](https://x.com/RunChloeCode).

**Version:** `v0.1.0` versions this public record (the documentation), not an app release.

**To help fund this project:** [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)

![Chloe Code — chat view](assets/screenshot-chat.png)

## What has been measured

One RTX 3090 (24 GB), Windows 11, 64 GB RAM (61.4 usable), **Qwen4-35B-A3B at 8-bit** (a 35B-class MoE,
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
[`docs/faq.md`](docs/faq.md). The rest of the docs: [overview](docs/overview.md) (how the
pieces fit), [evidence](docs/evidence.md) (the claim ledger), [roadmap](docs/roadmap.md)
(status and what is next), [press kit](docs/press-kit.md), [security policy](SECURITY.md).

## How it is built

- A local server (Rust in the shipping app — no Python runtime) serving the web UI on `127.0.0.1:8377`.
  The Python reference server in [`app/`](app/) is what the measurements were made with.
- The UI: chat and threaded conversations, a live performance monitor, device health
  (GPU/CPU temperatures), settings and about.
- The model runs in a separate local inference engine process (Strata).

## A look at the UI

![Chloe Code — performance monitor](assets/screenshot-monitor.png)

*Performance monitor — this request at 188.8 tok/s; **PEAK 473.8** is the server's running
maximum since model load, not this request. Hardware tiles read `n/a` when the
hardware-monitor service is not running.*

![Chloe Code — device health](assets/screenshot-health.png)

*Device health — live GPU / CPU temperatures and load, pictured idle (GPU 24.5 °C, pump
3061 rpm, CPU package 46.5 °C). Both screenshots have the top bar trimmed (the model selector
sits there).*

## What the test counts mean

- **51/51 API routes at parity** — every route compared against the reference server:
  same JSON shapes, status codes and SSE framing.
- **92/92 acceptance checks** — the integration harness, run three times, 0 flaky.
- **73/73 unit tests.**

These are conformance tests: the server behaves as its contract says. They say nothing about
answer quality — **we publish no model-quality benchmark.**

## What we do not claim

- Not a “single binary” — the honest claim for the shipping server is **no Python runtime**.
  The Python reference server in [`app/`](app/) is the one the measurements were made with.
- Not “no cloud” — **local-only by default**: no signup, the provider switch is off.
- We publish what did not work as well: a batching experiment retired on measurement, and a
  tree-draft idea killed.

## Follow

- X: <https://x.com/RunChloeCode>
- Hugging Face: <https://huggingface.co/RunChloeCode> · Space: <https://huggingface.co/spaces/RunChloeCode/chloe-code>
- GitHub: <https://github.com/RunChloeCode>
- Support: <https://buymeacoffee.com/chloecode>

## Licence

Text: CC BY 4.0 with attribution. Images: usable unmodified to refer to Chloe Code. The code in
[`app/`](app/) is MIT ([`LICENSE-CODE`](LICENSE-CODE)); model weights are **not** included and are
not licensed here. Details: [`LICENSE`](LICENSE).
