# Quantization variants and compiler settings

27 November 2026. One weights-only INT8 variant reached a minimum cosine
of 0.9996 against CPU execution of the same graph at batch 1. Historical
`EXACT` labels mean a minimum cosine of at least 0.99.

[Variants](../results/vira-quant-variants-results.json) ·
[Weights only](../results/vira-quant-q2e-results.json) ·
[Conversion log](../results/vira-quant-gen-log.json)

## Q3 — NNCF requantization: measured results
FP32 MiniLM quantized with OpenVINO's own NNCF 3.4.0 (default `nncf.quantize`, calibrated on canonical 6 + 26 additional texts), graph SHA `ccbcee04…`:

| Cell | Min cos | Verdict |
|---|---|---|
| NPU b1 | 0.1075 | ❌ corrupt — *worse than the Xenova export* |
| NPU b6 | 0.1048 | ❌ corrupt |

The vendor's own toolchain produces the *most* corrupt graph tested. The "Xenova export style is the problem" hypothesis is dead: the defect is in the NPU compiler's QDQ lowering itself, regardless of which toolchain authors the graph.

## Q2 — scheme variants (ORT 1.32 quantizer + surgery)

| Variant | NPU b1 min | NPU b6 min | Verdict |
|---|---|---|---|
| Q2a ORT dynamic (MatMul gets dynamic activation quant too) | 0.9328 | 0.3938 | ❌ below gate at b1; b6 corrupt |
| Q2b ORT static QDQ per-channel | — | — | **frontend conversion refusal** (OV ONNX frontend rejects ORT's per-channel DequantizeLinear scale shape) — not corruption, a load failure |
| Q2c ORT static QDQ per-tensor, QInt8 acts | 0.1781 | 0.0851 | ❌ corrupt |
| Q2d ORT static QOperator | — | — | **frontend conversion refusal** (QLinearMatMul/QLinearAdd/QLinearMul conversion failures) |
| **Q2e surgery weights-only INT8 (per-tensor), activations FP32** | **0.9996** | 0.2363 | ✅ **EXACT at b1**; b6 shows the FP32 native-batching signature, as predicted for an FP32-activation graph |

Q2e construction (quant_q2wo_prep.py): every weight-bearing MatMul in the FP32 graph (36: 24×[384,384], 6×[384,1536], 6×[1536,384] — all encoder MatMuls, zero shared) had its weight per-tensor symmetrically quantized to INT8 and re-fed through a DequantizeLinear; activations were never quantized. Graph SHA `fbd63f9b…`. Its own CPU drift vs FP32 is 0.949–0.966 (per-tensor weight quant is coarse — a *quality* cost paid identically on both devices; execution faithfulness is the claim, and per-channel weight quant would narrow the drift).

**Mechanism attribution (now triangulated three ways):** static activation quantization (the QDQ pattern) is the corrupt path — (i) Q1 localized the first catastrophic divergence to a QDQ MatMul; (ii) removing activation quantization entirely (Q2e) restores exactness; (iii) dynamic activation quantization (Q2a) loses only ~0.07 where static QDQ loses ~0.68. Weight quantization alone is executed faithfully.

## Q6 — property sweep on the stock graph: settings tested

| Lever | Result |
|---|---|
| `NPU_QDQ_OPTIMIZATION_AGGRESSIVE=True` | min 0.3189 — *identical to default* (third QDQ lever inert) |
| `PERFORMANCE_HINT=THROUGHPUT` | min 0.3189 — identical (numerics untouched, as expected) |
| `INFERENCE_PRECISION_HINT=f32` | **rejected by the plugin** — supported values are only `f16`, `i8`; not a lever that exists |

The settings tested here did not resolve the observed discrepancy. See the [follow-up comparisons](QUANT-PROOF-CONSOLIDATED.md).
