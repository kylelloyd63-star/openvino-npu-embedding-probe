# OpenVINO 2025.4.0 and 2026.4.1

27 November 2026, Intel AI Boost driver 32.0.100.5540. A separate environment
used OpenVINO 2025.4.0-20398 with the original MiniLM inputs. Each comparison
uses its own runtime's CPU reference. The older batch-2 run recorded only the
first two inputs, so its minimum cannot be compared directly to the six-input value.

## Results (2025.4.0)

| cell | min cos | 2026.4.1 same cell |
|------|---------|--------------------|
| FP32 NPU b1 (sequential) | **0.1048** — chunk 0 = 1.0, chunks 1–5 = 0.10–0.30 | 1.0 (rounded) |
| FP32 NPU b2 | 0.2178 | 0.1630 (six inputs) |
| FP32 NPU b6 | 0.2303 | 0.2303 |
| Quant NPU b1 | 0.162 | 0.319 |

## Verification discipline

- The anomalous FP32-b1 result was NOT accepted at first sight. It was
  rerun unchanged (identical numbers), then rerun with a different
  invocation pattern (fresh InferRequest per call instead of the compiled
  model's callable) — **identical numbers, cell for cell**, with fresh
  compile caches. Deterministic, pattern-independent.
- The CPU reference was checked. CPU FP32 reference embeddings
  computed under 2025.4.0 and under 2026.4.1 agree at cos **1.0 on all six
  chunks**. The divergence is in 2025.4's NPU execution, not the reference.
- One earlier run reported quant b1 = 0.3189; its execution history differed
  (a preceding cell's failed run interrupted the sequence). Three subsequent
  clean-history runs settle at 0.162. The discrepancy remains unexplained.


## Limits

Both versions showed a large discrepancy in the two reported regimes.
The older version also showed a sequential batch-1 discrepancy after the
first request. These observations cannot identify the first affected
release or the cause of the difference.

[Recorded scores](../results/vira-results_bisect2025.json) · [Probe source](../probes/bisect2025_probe_vira.py).
The extra request traces and reference tensors are unavailable here.
