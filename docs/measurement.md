# How Chloe Code numbers are measured

*Last updated 2026-12-25. Every figure quoted in our posts comes from a protocol written
before the run; rows that missed their bar are published too.*

## 1. The rig

- **GPU:** 1× NVIDIA RTX 3090 24 GB. No overclocking.
- **Model:** Qwen4-35B-A3B (a 35B-class MoE, ~3B active) at 8-bit, context 16,384.
- **Engine:** Strata (local inference engine), batch size 1 — one request at a time, one user,
  nothing else running on the GPU.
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

- **Prompt:** 13,257 tokens read cold (prefix cache reused 0).
- **Result:** **5,154 tok/s** (4,939 on a 7,136-token prompt). Before a prefill-setting change
  the same prompt read at ~3,400 tok/s.
- Prefill tok/s = prompt tokens ÷ prefill ms.

## 4. Other claims in the thread

- **Lookup window up to 32 tokens** — adopted after a window ladder against same-day controls:
  +13.7 % over the previous setting (n = 10 per arm, 7 sessions). A wider window was faster on
  the median but uneven across reps, so it was not taken.
- **7,132 tokens reused on a repeat prompt** — prompt 7,141 tokens; 7,132 reused. (An earlier
  prompt-cache regression that silently cost reuse was found and fixed.)
- **Speculative decoding** — a small draft model plus a suffix-lookup window.

*The tuned settings behind these numbers (window sizes, chunk sizes, draft depth) are not
published.*

## 5. Same weights, two engines — the 2026-12-25 post

- **Setup:** the same Qwen4-35B-A3B at 8-bit GGUF file, RTX 3090 24 GB, context 16,384, batch 1 (one
  stream), one engine at a time. llama.cpp build b12969 reads the same file.
- **Decode, median of 5 runs each:** **153.5 tok/s** (our engine) vs **29.3 tok/s** (llama.cpp).
- **Cold prefill:** **4,097 tok/s** vs **1,764 tok/s** (one cold read each; prompts 5,179 and 4,751 tokens
  — tokenisers differ).
- **Time to first token:** 1.31 s vs 2.70 s.
- **VRAM:** **23.9 GB** vs **5.5 GB** — llama.cpp leaves 17.9 GB free; that is the point of the second tier,
  not a replacement.
- **Claims from elsewhere, same box:** an 8 GB-card engine's RTX 3090 row says 295 tok/s (their table is
  scaled from an 8 GB card); built from source and run on our 8-bit model it did **37 tok/s**. A
  constant-memory KV method measured **0.951×** the speed of full KV — slower. We publish the misses too.

## 6. What we do not claim

- **No model-quality benchmark.** The numbers above are speed and software conformance.
  We publish no MMLU / HumanEval / etc. The model is Qwen4-35B-A3B, a community merge
  (Apache 2.0), not something we trained.
- **Not a "single binary".** The honest claim is **"no Python runtime"** — the Rust server loads
  no Python (verified with a process-tree dump); the engine is a separate process.
- **No cloud.** Local-only by default: no signup; the provider switch is off.

## 7. Variance and caveats

- One machine, one GPU. A ~2 % spread between sessions is visible in the data; numbers are
  medians over n = 5–10.
- Measurements are pre-registered: the bar is written before the run, and the outcome is
  recorded as WIN / KILL / UNRESOLVED — including the levers that failed (a batching
  experiment, a CUDA-graph idea that was already on, and tree-draft cycles).
- Anything not measured is labelled UNMEASURED and is not quoted.

## 8. What the test counts mean

- **92/92 acceptance checks** — the integration harness run against the server, three spaced
  runs, 0 flaky.
- **51/51 API routes at parity** — every route compared with the reference server: same JSON
  shapes, status codes and SSE framing. A bounded normaliser (key order, float formatting and an
  allowlist of volatile fields) is the only tolerance; every substitution is counted.
- **74/74 unit tests.**
- These are **conformance tests**: the server behaves as the contract says. They say nothing
  about answer quality.

---

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
