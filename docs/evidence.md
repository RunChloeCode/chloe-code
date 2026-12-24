# Chloe Code — evidence ledger

Each number quoted in the README and in our posts, and the run behind it. Definitions,
workload text and interpretation rules are in [`measurement.md`](measurement.md).

The `record` column names the measurement-log file in the project record (the names used in
the development log, cited so a claim traces to one run). The runs themselves are not
published yet — the `sha256` column is the first 16 hex digits of the record file as of
2026-12-24, a commitment to the exact text these claims are read from.

| # | Claim | Value | Workload | n | Record | sha256 (16) |
|---|---|---|---|---|---|---|
| 1 | Prose decode | median **155.6 tok/s** (155.55) | “Write a long description of a river, about 400 words.” — 400 new tokens, effort off, fresh conversation | 20 runs × (2 warm-up + 5 samples) | `c207_ratchet.json` | `4e6b09f6f4f23ca6` |
| 2 | Repeat-a-passage decode | **552.5 tok/s** (pooled) | copy arm B — 981-token prompt “repeat this passage verbatim”, 400 new tokens, effort off, fresh conversation | 40 reps — 4 sessions × 10 (+3 warm-ups each); min 534.1, max 573.4 | `c339_notes.md` | `4324c56b5a216c52` |
| 3 | Prefill, 13,257-token prompt | **5,154 tok/s** | prompt read cold (reused 0), `--prefill 8192` | 5 measured reps per arm (median) | `c344_notes.md` | `6a70d3e37782b7b1` |
| 4 | Prefill, 7,136-token prompt | **4,939.5 tok/s** | prompt read cold (reused 0), `--prefill 8192` | 5 measured reps per arm (median) | `c344_notes.md` | `6a70d3e37782b7b1` |
| 5 | Prefill before `--prefill 8192` | **3,363 tok/s** | 13,257-token prompt, `--prefill auto` | 5 measured reps per arm (median) | `c344_notes.md` | `6a70d3e37782b7b1` |
| 6 | Lookup window 32 (adopted) | **+13.72 %** vs N=12 (483.825 tok/s) | copy arm B ladder — 4 same-day A0 brackets, drift 0.41 % | 10 per arm | `c337_notes.md` | `aebac680d9cf9005` |
| 7 | Prefix cache reuse | **7,132 tokens** | prompt 7,136 = 7,132 reused + 4 read; prompt 7,141 (base + one tail line) also reused 7,132 (reused = prompt − 4 scaffold tokens). Before the telemetry line left the prompt the same shape reused 7,131 (and a 5-token tail change reused 0) | 5 reps per arm | `c331_guard_window.md` | `f04a03aa4471af15` |
| 8 | Context | **16,384 tokens** | model configuration (`--max-context 16384`) | — | model configuration | — |
| 9 | Acceptance checks | **92/92** | integration harness against the server | 3 spaced runs, 0 flaky | `c337_k3_manifest.json` | `e97b7c15a9293b1f` |
| 10 | API parity | **51/51** | every route vs the reference server; bounded normaliser only (key order, float formatting, allowlisted volatile fields) | 57 specs, 136 substitutions logged | `brief-c-311.md` (c-312 sign-off) | `3aaf92f87fdc3f7c` |
| 11 | Unit tests | **73/73** | unit suite | — | `c337_unit_gate.out` | `daf95a4285bc8ad0` |

## How to read a row

- **Value** is a median over the stated workload — never a best-of.
- **n** is the number of measured requests (warm-ups are discarded before counting).
- A row that missed its bar is still in the record (see the failed levers in
  [`measurement.md`](measurement.md) §6).

## Not claimed

- **No baseline and no comparison.** These are single-machine numbers for one model; we have
  not compared them with another engine or a cloud provider.
- **No error bars.** Medians and spreads over n = 5–40 on one RTX 3090; the per-session spread
  and the ~2 % GPU-clock drift are stated, no confidence intervals.
- **No long-context quality claim.** 16,384 is the configured context; we measured speed, not
  how well answers stay accurate at that length.
- **No model-quality benchmark** of any kind (MMLU, HumanEval, …).

---

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
