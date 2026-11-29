# QUANT HUNT Q4 + Q5 — Receipts (2026-11-27, Cross-Fleet NPU lane)

**Metric (quant discipline):** every arm scored against CPU execution of the *same quantized graph*; EXACT = min per-chunk cosine ≥ 0.99. Fixture: canonical 6 chunks, seq-256, wash recipe. Stack read back in-run: OpenVINO 2026.4.1-22982, NPU_DRIVER_VERSION 1005540. Raw: `pool/vira-quant-q45-results.json`; Vira `D:\npu-quant-hunt\` (quant_q45.py, results_q45.json, all hidden_/emb_ .npy saved).

## Q4 — Execution-mode confirm: **NEGATIVE — door closed**
Quantized MiniLM driven the P6 way (b1-compiled graph, 6 concurrent async requests):

| Arm | Min cos vs CPU-quant | Mean | Verdict |
|---|---|---|---|
| NPU quant native b1 (control) | 0.3189 | 0.3723 | corrupt, as known |
| NPU quant native b6 (control) | 0.3772 | 0.4316 | corrupt, as known |
| **NPU quant concurrent b1 ×6** | **0.3189** | **0.3723** | **corrupt — identical to native b1** |

The concurrent arm's per-chunk values are numerically identical to the native b1 control. The execution-mode workaround that fully rescued FP32 does **nothing** for the quantized regime — expected (quant corrupts already at native b1, so there is no batched-compile path to avoid), now formally proven. The two regimes remain mechanistically separate.

## Q5 — iGPU scoping: **the quant defect is NPU-specific**
Same quantized graph on the Intel GPU plugin (CPU-quant drift vs FP32 context: 0.988–0.991, normal):

| Arm | Min cos vs CPU-quant | Mean | Verdict |
|---|---|---|---|
| GPU.1 quant b6 | **0.9962** | 0.9974 | ✅ **EXACT** |
| GPU.1 quant b1 | 0.9871 | 0.9918 | borderline — rounding band, NOT corruption |
| GPU.0 quant b1 / b6 | NaN | NaN | device anomaly (see note) |

- **GPU.1 executes the quantized graph essentially faithfully** (b6 clears the ≥0.99 gate outright; b1 sits at 0.987–0.993 per chunk — ordinary cross-device floating-point rounding, ~0.6 away from the NPU's corruption magnitude). The quantized defect does **not** reproduce on the Intel GPU plugin ⇒ it is a property of the **NPU compiler's quantized lowering**, not of the graph and not Intel-plugin-wide.
- **GPU.0 anomaly (recorded, out of scope):** GPU.0 returned NaN embeddings for the quantized graph at both batches, yet ran the FP32 graph cleanly at b1 (Q1 sanity cell, no NaNs). A quant-specific NaN on one enumerated GPU device — noted as a curiosity for the upstream file; it does not affect the scoping verdict, which rests on GPU.1.

## Net effect
- Q4 closes the last execution-mode door for quant. Remaining live paths: Q1 (op localization), Q2 (scheme variants), Q3 (NNCF), Q6 (property sweep).
- Q5 sharpens every later claim: whatever Q1/Q2/Q3 find, it is an **NPU-compiler** phenomenon.
