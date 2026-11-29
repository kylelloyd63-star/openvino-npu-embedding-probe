# QUANT HUNT Q2 + Q3 + Q6 — Receipts (2026-11-27, Cross-Fleet NPU lane)

**Headline: Q2e — a hand-built TRUE weights-only INT8 graph — is EXACT on the NPU at batch 1 (min cos 0.9996 vs its own CPU execution).** Every other scheme/toolchain/lever failed. The exact cell is a *first success*: it is being carried through Kyle's multi-route proof bar (fresh ×3, independent measurement, ORT reference, generalization, adversarial) before being declared done — proof package lands separately. Raw: `pool/vira-quant-variants-results.json`, `pool/vira-quant-q2e-results.json`, `pool/vira-quant-gen-log.json`; Vira `D:\npu-quant-hunt\`.

Metric throughout: cos vs CPU execution of the *same* graph; EXACT = min ≥ 0.99. Canonical fixture, seq-256.

## Q3 — NNCF requantization: **REFUTED**
FP32 MiniLM quantized with OpenVINO's own NNCF 3.4.0 (default `nncf.quantize`, calibrated on canonical 6 + 26 backlog texts), graph SHA `ccbcee04…`:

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

## Q6 — property sweep on the stock graph: **all levers dead**

| Lever | Result |
|---|---|
| `NPU_QDQ_OPTIMIZATION_AGGRESSIVE=True` | min 0.3189 — *identical to default* (third QDQ lever inert) |
| `PERFORMANCE_HINT=THROUGHPUT` | min 0.3189 — identical (numerics untouched, as expected) |
| `INFERENCE_PRECISION_HINT=f32` | **rejected by the plugin** — supported values are only `f16`, `i8`; not a lever that exists |

Combined with probe 3 (both documented QDQ toggles inert) and the compiler probe (both compiler types identical), **no configuration surface on this stack changes the quantized outcome**. The only variables that matter are in the graph itself (Q2) — and only weights-only survives.

## Status
- Workaround hunt: one survivor (Q2e), proof pending.
- Culprit: QDQ activation-quantization lowering in the NPU compiler (Q1 op-level + Q2/Q3 triangulation).
- Remaining per orders: the multi-route proof package for Q2e + Q1's naming, then the post-completion branches.
