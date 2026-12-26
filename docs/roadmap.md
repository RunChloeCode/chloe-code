# Chloe Code — status & roadmap

## Now

**Pre-release, in active development.**

- The app runs: a local Rust server, the browser UI on `127.0.0.1:8377`, the inference engine
  and Qwen4-35B-A3B at 8-bit on one RTX 3090.
- What is public today is this repository — the project record: what it is, what has been
  measured, and how the measurements are made.
- There is **no installer yet**; the engine adapter and the Python reference server are published
  in [`app/`](../app/) (MIT, [`LICENSE-CODE`](../LICENSE-CODE)).

## Next

The remaining work is on the app itself — the harness and the UI. When there is something you
can download, it will be announced on [@RunChloeCode](https://x.com/RunChloeCode) and linked
from this repository.

**We are not promising dates**, and we are not publishing a model-quality benchmark (see
[`faq.md`](faq.md)).

## What will be published when it is ready

- Source code and release artefacts (installer / binary).
- A quickstart page: what hardware you need, how to start it, what it does.

## What is published now

| Document | What it is |
|---|---|
| [`../README.md`](../README.md) | What Chloe Code is, the measured numbers, what we do not claim |
| [`measurement.md`](measurement.md) | How every number is produced — definitions, workloads, n, spread |
| [`evidence.md`](evidence.md) | The claim ledger — each number and the record it comes from |
| [`overview.md`](overview.md) | How the pieces fit together |
| [`faq.md`](faq.md) | Short answers to common questions |
| [`press-kit.md`](press-kit.md) | Brand assets and how to use them |

---

*To help fund this project: [buymeacoffee.com/chloecode](https://buymeacoffee.com/chloecode)*
