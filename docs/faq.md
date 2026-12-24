# Chloe Code — FAQ

Short answers; every claim points back to a file in this repository.

### What is Chloe Code?

A local-first AI chat app for students and developers who want to go beyond. It runs a real
inference engine on your own GPU and serves its UI at `127.0.0.1` — your chats and your model
stay on your PC. No signup, nothing leaves the machine.

### Is it available yet?

No. Chloe Code is **pre-release, in active development**: there is no installer and no source
release yet. This repository is the public record — what Chloe Code is, what has been measured,
and how the measurements are made. Updates: [@RunChloeCode on X](https://x.com/RunChloeCode).

### What hardware are the numbers measured on?

One RTX 3090 (24 GB), Windows 11, 64 GB RAM (61.4 usable), driver 621.47 — **Qwen4-35B-A3B at 8-bit**
(a 35B-class MoE, ~3B active parameters), batch 1, one user, no overclocking. Other hardware
has not been measured.

### What is “tok/s” here?

**Decode tok/s = generated tokens ÷ decode time**, from the engine’s own log — it excludes
prefill (reading the prompt). We report medians of per-request runs, and n is stated for every
number. The API’s `done.tok_s` includes prefill and is **not** used for the speed claims.
Details: [`measurement.md`](measurement.md).

### Why is the “copy” number (~550) so much higher than the prose number (~150)?

The copy workload repeats a 431-word passage verbatim — the best case for speculative decoding,
because the lookup window finds long matches in the prompt. **Read it as a ceiling, not a
typical chat speed.** The prose workload (“Write a long description of a river, about 400
words.”) is the typical number.

### What does “prefill ~5,000 tok/s” mean?

A 13,257-token prompt read cold (prefix cache reused 0) at `--prefill 8192`: **5,154 tok/s**.
Prefill tok/s = prompt tokens ÷ prefill ms.

### How do you know the numbers are not cherry-picked?

- Each bar is written **before** the run; the outcome is recorded as WIN / KILL / UNRESOLVED.
- We publish the levers that **failed** too: batching the four slots was retired on
  measurement (R = 1.118 < 1.3); tree-draft cycles were killed (−3.8 % to +1.5 %); CUDA-graph
  capture was already on by default.
- One machine, one GPU: a ~2 % GPU-clock spread between sessions is visible in the data.
- Anything not measured is labelled UNMEASURED and is not quoted.

### Is “92/92 acceptance” an accuracy score?

No. **92/92** is a conformance count: the integration harness checks the server behaves as the
contract says (92 checks, three spaced runs, 0 flaky). **51/51 API routes at parity** means
every route’s JSON shapes, status codes and SSE framing match the reference server.
**73/73** are unit tests. None of these measures answer quality — we publish **no
model-quality benchmark** (MMLU, HumanEval, …).

### Is the model yours?

No. The model is **Qwen4-35B-A3B**, a community merge (Apache 2.0). We did not train it.

### What is it built with?

A local **Rust** server (no Python runtime) serving the web UI on `127.0.0.1:8377`, and a
separate local inference engine process (Strata).

### Is it open source?

Not yet. The harness and UI are in active development and have not been released. This
repository carries project documentation only; no release date is promised.

### “No cloud”? “Single binary”?

**Local-only by default**: no signup, and the cloud-provider switch is off. We do not claim
“single binary” — the honest claim is **no Python runtime**: the Rust server loads no Python
(verified with a process-tree dump), and the engine runs as a separate process.

### Who is behind it, and how do I follow it?

Chloe Code — [@RunChloeCode](https://x.com/RunChloeCode).

- X: <https://x.com/RunChloeCode>
- Hugging Face: <https://huggingface.co/RunChloeCode>
- GitHub: <https://github.com/RunChloeCode>
- Support: <https://buymeacoffee.com/chloecode>

Questions: open an issue on this repository, or ask on X.

---

See also: [overview](overview.md) · [measurement](measurement.md) · [evidence](evidence.md) · [roadmap](roadmap.md)

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
