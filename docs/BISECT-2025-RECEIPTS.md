# BRANCH 2 — VERSION BISECT (OpenVINO 2025.4.0 vs 2026.4.1)

Date: 2026-11-27. Vira, driver 32.0.100.5540 (unchanged), scratch venv
D:\npu-bisect-2025\venv with openvino==2025.4.0 (2025.4.0-20398). Canonical
MiniLM probe: FP32 b1/b2/b6 + stock-quant b1, NPU vs same-runtime CPU.

## Results (2025.4.0)

| cell | min cos | 2026.4.1 same cell |
|------|---------|--------------------|
| FP32 NPU b1 (sequential) | **0.1048** — chunk 0 = 1.0, chunks 1–5 = 0.10–0.30 | 1.0 (exact) |
| FP32 NPU b2 | 0.2178 | 0.163–0.226 family |
| FP32 NPU b6 | 0.2303 | 0.226 |
| Quant NPU b1 | 0.162 | 0.319 |

## Verification discipline

- The anomalous FP32-b1 result was NOT accepted at first sight. It was
  rerun unchanged (identical numbers), then rerun with a different
  invocation pattern (fresh InferRequest per call instead of the compiled
  model's callable) — **identical numbers, cell for cell**, with fresh
  compile caches. Deterministic, pattern-independent.
- The CPU reference was impeached and cleared: CPU FP32 reference embeddings
  computed under 2025.4.0 and under 2026.4.1 agree at cos **1.0 on all six
  chunks**. The divergence is in 2025.4's NPU execution, not the reference.
- One earlier run reported quant b1 = 0.3189; its execution history differed
  (a preceding cell's failed run interrupted the sequence). Three subsequent
  clean-history runs settle at 0.162. The discrepancy is recorded, not hidden.

## Verdict

**No regression window at 2025.4 → 2026.4.1 for either reported regime.**
Native-batching FP32 corruption and quantized-graph corruption both predate
2026.4 — they are present, with the same signatures, in 2025.4.0.

Additionally, 2025.4.0 carries a **third defect that 2026.4.1 does not**:
repeated sequential batch-1 inference on one compiled model corrupts after
the first request (first request exact, subsequent requests 0.10–0.30).
Under 2026.4.1 that configuration is exact (verified at production scale by
the batch-1 refinery pattern). So the version story is the opposite of a
regression: 2026.4.1 fixed the sequential-request fault and kept the two
regimes this program reported.

Raw: D:\npu-bisect-2025\results_bisect2025.json + results_bisect2025_req.json
(local copies pool/vira-results_bisect2025*.json), emb_cpu_ref_{2025,2026}.npy.
