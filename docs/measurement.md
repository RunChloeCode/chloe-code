# How Chloe Code numbers are measured

*Last updated 2026-12-24. Every figure quoted in our posts comes from a protocol written
before the run; rows that missed their bar are published too.*

## 1. The rig

- **GPU:** 1× NVIDIA RTX 3090 24 GB (spec bandwidth 936 GB/s; 1965–1980 MHz during these runs,
  driver 621.47). No overclocking.
- **Model:** Qwen4-35B-A3B (a 35B-class MoE, ~3B active) at 8-bit, context 16,384.
- **Engine:** strata 0.1.89+C1, batch size 1 — one request at a time, one user, nothing else
  running on the GPU.
- **Host:** Windows 11, 64 GB RAM (61.4 GB usable, 4×16 GB DDR5-6000).

## 2. What "decode tok/s" means here

- **Decode tok/s = generated tokens ÷ decode time**, as logged by the engine
  (`… G generated in M ms (Y tok/s)`). It **excludes prefill** (prompt reading, time to first
  token).
- The API's `done.tok_s` includes prefill for short answers and **is not used** for the speed
  claims.
- We report the **median of per-request measurements**; warm-up requests are discarded; n is
  stated for every number.

## 3. The three numbers in the launch post

### ~550 tok/s — "decode on repeatable text" (copy workload)

- **Prompt:** 981 tokens = preamble + "Repeat the following passage verbatim…" + a 431-word
  block; **max 400 new tokens**, thinking effort off, fresh conversation, no sampling override.
- **Runs:** n = 10 per session, 3 warm-ups discarded; pooled A0 = 40 reps over 4 sessions.
- **Result:** **median 552.5 tok/s**; per-rep spread ~7 %; session medians within ~3.6 tok/s.
- **Read it as a ceiling, not a typical chat speed.** Verbatim repetition is the best case for
  speculative decoding (the lookup window finds long matches in the prompt).

### ~150 tok/s — "on prose"

- **Prompt:** `Write a long description of a river, about 400 words.` (max 400 new tokens,
  effort off, fresh conversation).
- **Runs:** 20 runs × (2 warm-up + 5 samples), median of per-run p50 → **155.6**; other arms
  145–156 across sessions.
- This is the typical chat number.

### ~5,000 tok/s — prefill

- **Prompt:** 13,257 tokens read cold (prefix cache reused 0), `--prefill 8192`.
- **Result:** **5,154 tok/s** (4,939 on a 7,136-token prompt). Before `--prefill 8192` the same
  prompt read at ~3,400 tok/s (3,363 same-day baseline; 3,418 in an earlier session).
- Prefill tok/s = prompt tokens ÷ prefill ms.

## 4. Other claims in the thread

- **Lookup window up to 32 tokens** — `--lookup-max-t 32 --lookup-sizes 1,2,3,4,12,32`.
  Window ladder (n = 10 per arm, 7 sessions, same-day control bracketing): N=32 was **+13.7 %**
  and N=48 **+16.9 %** over the N=12 baseline (483.8 tok/s); N=32 adopted (uniform across reps,
  N=48 showed an unexplained bimodality).
- **7,132 tokens reused on a repeat prompt** — prompt 7,141 tokens (7,136-token base + one
  tail line); 7,132 reused (reused = prompt − 4 scaffold tokens). Before the telemetry line was
  taken out of the prompt, a 5-token tail change reused **0**.
- **Speculative decoding** — MTP draft + suffix-lookup window, T = 1 + drafts.

## 5. What we do not claim

- **No model-quality benchmark.** The numbers above are speed and software conformance.
  We publish no MMLU / HumanEval / etc. The model is Qwen4-35B-A3B, a community merge
  (Apache 2.0), not something we trained.
- **Not a "single binary".** The honest claim is **"no Python runtime"** — the Rust server loads
  no Python (verified with a process-tree dump); the engine is a separate process.
- **No cloud.** Local-only by default: no signup; the provider switch is off.

## 6. Variance and caveats

- One machine, one GPU. A ~2 % spread in GPU clocks between sessions (1950 vs 1965–1980 MHz) is
  visible in the data; numbers are medians over n = 5–10.
- Measurements are pre-registered: the bar is written before the run, and the outcome is
  recorded as WIN / KILL / UNRESOLVED — including the levers that failed (batching the 4 slots:
  retired, R = 1.118 < 1.3; CUDA-graph capture: already on by default; tree draft cycles:
  KILL, −3.8 % to +1.5 %).
- Anything not measured is labelled UNMEASURED and is not quoted.

## 7. What the test counts mean

- **92/92 acceptance checks** — the integration harness run against the server, three spaced
  runs, 0 flaky.
- **51/51 API routes at parity** — every route compared with the reference server: same JSON
  shapes, status codes and SSE framing. A bounded normaliser (key order, float formatting and an
  allowlist of volatile fields) is the only tolerance; every substitution is counted.
- **73/73 unit tests.**
- These are **conformance tests**: the server behaves as the contract says. They say nothing
  about answer quality.

---

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
