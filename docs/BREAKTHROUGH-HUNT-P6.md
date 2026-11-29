# BREAKTHROUGH HUNT P6 — BATCHING-MODE ISOLATION — Receipts (2026-11-27)

**VERDICT: ISOLATED — BREAKTHROUGH-GRADE, TRIPLE-CHECKED. The FP32 batch≥2 corruption lives specifically in the compiler's NATIVE batching path. Six CONCURRENT batch-1 infer requests against a b1-compiled model are EXACT (min cos 0.999997 vs CPU FP32, bit-identical to serial b1) in all 3 in-process repetitions AND in 3 fresh-process repetitions, while the natively-batched b6 execution in the same runs is corrupt (0.230–0.384). Concurrent batching is therefore both the mechanism isolation AND a verified workaround — and it costs nothing: concurrent-b1 throughput (126.3 chunks/s) is within noise of native-b6 (129.4 chunks/s), and serial b1 (138.4 chunks/s) is actually the fastest mode measured.**

## Arm table (MiniLM FP32, NPU, canonical 6 chunks, seq-256; cos vs fresh CPU FP32 ref)

| arm | per-chunk cos vs CPU ref | min |
|---|---|---|
| native b6 (one infer, control) | [0.230302, 0.383569, 0.304527, 0.378795, 0.369828, 0.272039] | 0.230302 — corrupt, reproduces known values ✓ |
| serial b1 ×6 (control) | [0.999997 ×5, 0.999998] | 0.999997 — exact ✓ |
| **concurrent b1 ×6, rep 0** | [0.999997 ×5, 0.999998] | **0.999997 — EXACT, bit-identical to serial** |
| **concurrent b1 ×6, rep 1** | same | **0.999997 — EXACT, bit-identical to serial** |
| **concurrent b1 ×6, rep 2** | same | **0.999997 — EXACT, bit-identical to serial** |
| concurrent k=2 (chunks 0–1) | [0.999997, 0.999997] | 0.999997 — exact |
| concurrent k=3 | [0.999997 ×3] | 0.999997 — exact |
| concurrent k=4 | [0.999997 ×4] | 0.999997 — exact |
| concurrent ×6, NUM_STREAMS=1 compile | [0.999997 ×5, 0.999998] | 0.999997 — exact (streams setting is not the lever) |

No mixed boundary: exactness holds at every concurrency level tested (2, 3, 4, 6 simultaneous requests). The dividing line is purely native-batch vs not — a b1-shaped graph executed concurrently never enters the corrupt path, no matter how many requests are in flight.

## Triple-check record (mandated for breakthrough-grade claims)
Concurrent arm re-run in **3 FRESH processes** (fresh NPU compile, fresh cache dir, fresh CPU reference each time; serial control in-process):
- Check 1: concurrent min cos **0.999997**, bit-identical to serial ✓
- Check 2: concurrent min cos **0.999997**, bit-identical to serial ✓
- Check 3: concurrent min cos **0.999997**, bit-identical to serial ✓
Total evidence: 6 independent concurrent-6 executions (3 in-process reps + 3 fresh processes), all exact, all bit-identical to the serial control.

## Throughput (post-compile, warm; the workaround costs nothing)
| mode | 6 chunks ×10 reps | chunks/s | 60-chunk workload | chunks/s |
|---|---|---|---|---|
| native b6 | 0.464 s | 129.37 | 0.454 s | 132.05 |
| serial b1 | 0.434 s | 138.36 | 0.440 s | 136.40 |
| concurrent b1 (6 async) | 0.475 s | 126.32 | 0.481 s | 124.70 |

At seq-256 on this model the NPU is latency-bound, not batch-throughput-bound: native batching buys **no** throughput over b1 execution (serial b1 is nominally fastest; concurrent within ~8% of native). So the practice guidance is unconditional: **on this stack, never natively batch FP32 BERT-family embeddings on the NPU — run b1 requests (serial or concurrent) and lose nothing.**

## Property enumeration (NPU device, OpenVINO 2026.4.1)
- No dedicated batching-mode switch exists on the NPU plugin. Batching/stream/request-related keys in `SUPPORTED_PROPERTIES`: `NUM_STREAMS` (device value −1), `OPTIMAL_NUMBER_OF_INFER_REQUESTS` = **1**, `PERFORMANCE_HINT_NUM_REQUESTS` = 1, `RANGE_FOR_ASYNC_INFER_REQUESTS` = (1, 8, 1), `RANGE_FOR_STREAMS` = (0, 8). (Also present but not batching-mode keys: `NPU_RUN_INFERENCES_SEQUENTIALLY`, `NPU_TILES`/`NPU_MAX_TILES`, `NPU_TURBO` — noted for P3.)
- Compiled-b6 model: `NUM_STREAMS` get_property is rejected ("Unsupported configuration key") on the compiled model, but passing `NUM_STREAMS=1` as a compile config for the b1 model was accepted (readback "1") and the concurrent arm stayed exact — recorded above.
- Full 46-key supported-properties list is in the results JSON.

## BATCH virtual device probe
`BATCH` is **not** in `core.available_devices` ([CPU, GPU.0, GPU.1, NPU]). Attempting compile to `BATCH:NPU` fell through to the NPU compiler with the dynamic-batch graph and failed in compilation (vpux: "Reshape node … expected exactly 1 dynamic output bound dimension, got 2"; ZE_RESULT_ERROR_INVALID_NULL_POINTER). Recorded as: device absent in 2026.4.1 on this stack; no auto-batch route exists to test. Not fought further, per design.

## Method / controls
- Vira Intel AI Boost NPU, OpenVINO 2026.4.1-22982, NPU_DRIVER_VERSION 1005540, NPU_COMPILER_VERSION 524291 (read back in-run) ✓ expected stack.
- Model FP32 `D:\npu-probe\model.onnx` SHA-256 759c3cd2… ✓; fixture `D:\npu-fixture\chunks.json` SHA-256 fd1e7ca3… ✓; token lengths 67/61/73/62/73/57 ✓; seq-256; wash recipe (mean-pool f64 over mask, L2-normalize).
- Fresh CACHE_DIR per compile (native_b6, b1, b1_ns1, check1–3). CPU FP32 reference fresh in every process; cross-check vs probe 3 saved reference = **1.0 ×6** ✓.
- Concurrent protocol: 6 infer requests created from the b1-compiled model, `start_async` issued for ALL before any `wait()`; outputs read per-request after wait. Fresh requests per repetition.

## Interpretation for the hunt queue
- **Mechanism:** combined with P1 (no cross-row flow) and P5 (variant selected by position mod odd(b)), the defect is now bounded to the code path the NPU compiler generates for a statically-batched graph dimension — the per-row "variants" of P5 are an artifact of how the batched graph is compiled/scheduled, not of runtime co-execution: six graphs' worth of work in flight simultaneously at b1 is clean. Root-cause naming to a specific op/layer inside the batched compile remains P8's job, but the execution-mode boundary is proven.
- **Workaround (verified, practice-changing):** compile at batch 1 and drive concurrent async requests. Exact, triple-checked, no throughput penalty at this scale. This satisfies breakthrough criterion #2 of SIM-BREAKTHROUGH (verified workaround) and #3 in part (defect isolated to a named execution mode: native static batching).
- P3 (workaround hunt) is largely subsumed for the FP32 regime — its remaining value is quantized-regime cells and any native-batch fix (e.g., NPU_RUN_INFERENCES_SEQUENTIALLY / tiles levers), which would matter only if a workload ever needs true batched graphs.

## Files
- Vira: `D:\npu-hunt-p6\` — hunt_p6.py, hunt_p6_check.py, launchers, run_main.log, run_check_1..3.log, results_p6.json, results_check_1..3.json, .npy (native/serial/concurrent reps + checks, CPU ref), cache dirs per compile.
- VM: raw results `pool/vira-hunt-p6-results.json`, `pool/vira-hunt-p6-check1..3.json`; probe sources `pool/hunt_p6_vira.py`, `pool/hunt_p6_check_vira.py`, launchers; these receipts.
- Nothing posted to GitHub. The wash application was untouched; `D:\npu-fixture` read-only.
