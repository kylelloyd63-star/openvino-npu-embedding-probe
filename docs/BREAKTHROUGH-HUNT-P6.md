# Static batches and concurrent requests

On 27 November 2026, six simultaneous requests to a batch-1 MiniLM graph
met the 0.99 threshold. A single native batch of six missed it. The
concurrent and serial batch-1 outputs matched each other byte for byte.
Their cosines below compare each with the CPU reference.

## Arm table (MiniLM FP32, NPU, canonical 6 chunks, seq-256; cos vs fresh CPU FP32 ref)

| arm | per-chunk cos vs CPU ref | min |
|---|---|---|
| native b6 (one infer, control) | [0.230302, 0.383569, 0.304527, 0.378795, 0.369828, 0.272039] | 0.230302 — corrupt, reproduces known values ✓ |
| serial b1 ×6 (control) | [0.999997 ×5, 0.999998] | 0.999997 — pass ✓ |
| **concurrent b1 ×6, rep 0** | [0.999997 ×5, 0.999998] | **0.999997 — pass, bit-identical to serial** |
| **concurrent b1 ×6, rep 1** | same | **0.999997 — pass, bit-identical to serial** |
| **concurrent b1 ×6, rep 2** | same | **0.999997 — pass, bit-identical to serial** |
| concurrent k=2 (chunks 0–1) | [0.999997, 0.999997] | 0.999997 — pass |
| concurrent k=3 | [0.999997 ×3] | 0.999997 — pass |
| concurrent k=4 | [0.999997 ×4] | 0.999997 — pass |
| concurrent ×6, NUM_STREAMS=1 compile | [0.999997 ×5, 0.999998] | 0.999997 — pass |

The batch-1 graph met the threshold at each tested concurrency level.

## Triple-check record
Concurrent arm re-run in **3 FRESH processes** (fresh NPU compile, fresh cache dir, fresh CPU reference each time; serial control in-process):
- Check 1: concurrent min cos **0.999997**, bit-identical to serial ✓
- Check 2: concurrent min cos **0.999997**, bit-identical to serial ✓
- Check 3: concurrent min cos **0.999997**, bit-identical to serial ✓
Total evidence: 6 concurrent executions (3 in-process reps + 3 fresh processes), all above threshold, all bit-identical to the serial control.

## Throughput after warm-up
| mode | 6 chunks ×10 reps | chunks/s | 60-chunk workload | chunks/s |
|---|---|---|---|---|
| native b6 | 0.464 s | 129.37 | 0.454 s | 132.05 |
| serial b1 | 0.434 s | 138.36 | 0.440 s | 136.40 |
| concurrent b1 (6 async) | 0.475 s | 126.32 | 0.481 s | 124.70 |

In these short trials serial batch 1 was fastest. Concurrent batch 1 was
about 2–6% slower than native batch 6. Variance was not estimated.

## Property enumeration (NPU device, OpenVINO 2026.4.1)
- No dedicated batching-mode switch exists on the NPU plugin. Batching/stream/request-related keys in `SUPPORTED_PROPERTIES`: `NUM_STREAMS` (device value −1), `OPTIMAL_NUMBER_OF_INFER_REQUESTS` = **1**, `PERFORMANCE_HINT_NUM_REQUESTS` = 1, `RANGE_FOR_ASYNC_INFER_REQUESTS` = (1, 8, 1), `RANGE_FOR_STREAMS` = (0, 8). (Also present but not batching-mode keys: `NPU_RUN_INFERENCES_SEQUENTIALLY`, `NPU_TILES`/`NPU_MAX_TILES`, `NPU_TURBO` — noted for P3.)
- Compiled-b6 model: `NUM_STREAMS` get_property is rejected ("Unsupported configuration key") on the compiled model, but passing `NUM_STREAMS=1` as a compile config for the b1 model was accepted (readback "1") and the concurrent arm passed — recorded above.
- Full 46-key supported-properties list is in the results JSON.

## BATCH virtual device probe
`BATCH` is **not** in `core.available_devices` ([CPU, GPU.0, GPU.1, NPU]). Attempting compile to `BATCH:NPU` fell through to the NPU compiler with the dynamic-batch graph and failed in compilation (vpux: "Reshape node … expected exactly 1 dynamic output bound dimension, got 2"; ZE_RESULT_ERROR_INVALID_NULL_POINTER). Recorded as: device absent in 2026.4.1 on this stack; no auto-batch route exists to test.

## Method / controls
- Intel AI Boost NPU, OpenVINO 2026.4.1-22982, NPU_DRIVER_VERSION 1005540, NPU_COMPILER_VERSION 524291 (read back in-run) ✓ expected stack.
- FP32 graph SHA-256 759c3cd2… and original inputs fd1e7ca3… at sequence length 256. Token lengths were 67/61/73/62/73/57. Pooling used the attention mask in float64 with L2 normalization.
- Fresh CACHE_DIR per compile (native_b6, b1, b1_ns1, check1–3). CPU FP32 reference fresh in every process; cross-check vs probe 3 saved reference = **1.0 ×6** ✓.
- Concurrent protocol: 6 infer requests created from the b1-compiled model, `start_async` issued for ALL before any `wait()`; outputs read per-request after wait. Fresh requests per repetition.


## Interpretation

The results distinguish native batching from concurrent requests on this
graph and runtime. They do not isolate an individual compiler transformation.

[Timing and properties](../results/vira-hunt-p6-results.json) ·
[Run 1](../results/vira-hunt-p6-check1.json) ·
[Run 2](../results/vira-hunt-p6-check2.json) ·
[Run 3](../results/vira-hunt-p6-check3.json)
