# QUANT HUNT — CONSOLIDATED PROOF PACKAGE (the inarguable standard)

Date: 2026-11-27 (ET). Machine: Vira — Intel Core Ultra (Arrow Lake) NPU "AI Boost",
driver 32.0.100.5540, OpenVINO 2026.4.1-22982. Canonical fixture: 6 chunks,
SHA-256 fd1e7ca3…, seq 256. Gate: min per-chunk cosine ≥ 0.99, NPU vs CPU
execution OF THE SAME GRAPH.

## The two claims under proof

**Claim A (workaround).** A hand-built TRUE weights-only INT8 graph — per-tensor
symmetric INT8 weights re-fed through DequantizeLinear into every weight-bearing
MatMul, activations never quantized, embedding Gather left FP32 — executes
EXACTLY on this NPU at batch 1 (sequential or concurrent), where every
activation-quantized graph corrupts at every batch size.

**Claim B (culprit).** In the stock QDQ-quantized MiniLM graph, the first
catastrophic divergence on the NPU is the output of the attention-output dense
QDQ MatMul in layer 0 (cos 0.148 while every upstream tensor in the same layer
is ≥ 0.9959); the defect lives in the NPU compiler's lowering of statically
quantized (QDQ-pattern) MatMuls, and weight quantization alone is innocent.

Graph under proof (all runs): `surgery_weightsonly_stripped.onnx` — 58,543,602 B,
SHA-256 224ea05410076bf08fec166bd4f8a57f7e50cb4e9c1e1cffbf12721f8c17dec9.
Structural audit: 36 INT8 weight initializers; **36 of 36 weight-bearing MatMuls
resolve to INT8; 0 resolve to FP32**; the 12 remaining MatMuls take two
activation operands (attention scores/context) and have no weights by
construction. Dead FP32 initializers stripped (101,012,178 → 58,543,602 B), so
the graph cannot secretly execute FP32 weights.

## Route 1 — fresh-process repetition ×3 ✅

Three separate OS processes, fresh compile cache each, NPU_BYPASS_UMD_CACHE=1:

| rep | sequential b1 min cos | concurrent b1 (6 reqs) min cos |
|-----|----------------------|-------------------------------|
| 1 | 0.9996 | 0.9996 |
| 2 | 0.9996 | 0.9996 |
| 3 | 0.9996 | 0.9996 |

Per-chunk range in every cell: 0.9996–0.9998. The full P6 driving recipe —
weights-only graph × batch-1 requests, serial OR concurrent — reproduces
exactly. Raw: results_proof_rep{1,2,3}.json + per-rep tensors.

## Route 2 — independent measurement ✅

A separately written analyzer (pool/proof_analyzer.py, run on the VM — explicit
per-chunk float64 loop pooling, plain dot-product cosines, masks rebuilt from
recorded token lengths; no shared code with any probe) recomputed every
headline number from the saved raw tensors (pool/proof-tensors/, 24 files):

- Rep 1 recomputed FROM RAW HIDDEN STATES: sequential 0.9996, concurrent 0.9996.
- The analyzer's pooled vectors agree with the probes' saved embeddings at
  cos 1.0 (pooling cross-validated).
- Reps 1–3 from saved embeddings: sequential + concurrent all 0.9996.
- Generalization cells recomputed: e5 0.9999, ModernBERT 0.9997,
  generalization-fixture min 0.9996 (60 chunks, ids 99–158; the minimum
  falls among the 34 chunks untouched by any hunt step — see route 4).
- Verdict line from the analyzer: "ALL RECOMPUTED MINIMA >= 0.99: True".

## Route 3 — independent reference (ONNX Runtime CPU) ✅

ONNX Runtime 1.32.0 CPU (second framework, separately written pooling):

- ORT-CPU vs OpenVINO-CPU on the weights-only graph: min cos **0.9999** — the
  reference is framework-independent.
- **NPU vs ORT-CPU: min cos 0.9997** — the NPU agrees with a framework that
  never touched OpenVINO. The reference cannot be impeached.
- ORT-CPU vs OV-CPU on the STOCK quantized graph: 0.9967 — both frameworks
  execute the stock graph the same way on CPU; only the NPU diverges (0.34).
  The corruption is the NPU's alone, by two independent witnesses.

## Route 4 — generalization ✅

Same surgery (quantize weights only, strip, audit — 0 FP32-fed MatMuls in
every variant), each model with its OWN tokenizer:

| model | graph | NPU b1 min cos vs own CPU |
|-------|-------|---------------------------|
| MiniLM (BERT 6×384) | stripped, SHA 224ea054… | 0.9996 |
| e5-small (BERT 12×384) | 72 MatMuls quantized, SHA 00e32203… | **0.9999** |
| ModernBERT (22×768) | 88 MatMuls quantized, SHA edffeb9c… | **0.9997** |

Generalization fixture — 60 further chunks (backlog ids 99–158) that played
no part in constructing or tuning the weights-only graph — it is built
data-free, with no calibration (26 of the 60, ids 99–124, had served earlier
as calibration texts for the rejected NNCF variant; restricting to the 34
chunks untouched by any hunt step, min cosine is still 0.9996). MiniLM
stripped graph: **min cos 0.9996, mean 0.9997** over all 60. Exact anyway.

## Route 5 — adversarial explain-away pass ✅ (each attempt recorded)

1. **"The surgery secretly runs FP32."** Killed structurally: dead-initializer
   strip + audit — 36/36 weight MatMuls resolve to INT8 initializers, 0 to
   FP32. There are no FP32 weights left in the file to execute.
2. **"Tokenizer/pooling artifact."** Killed two ways: comparisons are made on
   RAW hidden states before pooling (rep-1 hidden tensors recomputed
   independently, 0.9996), and the independent analyzer's own pooling agrees
   with the probes' at cos 1.0.
3. **"Compile-cache artifact."** Every decisive run used a fresh CACHE_DIR and
   NPU_BYPASS_UMD_CACHE=1; three fresh processes agree bit-consistently.
4. **"The CPU reference is the weird one."** Killed by route 3: ORT-CPU agrees
   with OV-CPU (0.9999 weights-only; 0.9967 stock). If anything were impeached,
   it would be the NPU — which is the finding.
5. **"Cherry-picked fixture."** Killed by route 4's generalization fixture
   (60 chunks; min 0.9996 over the 34 chunks untouched by any hunt step)
   and two additional architectures.
6. **"The variant is just a worse model that happens to match."** The claim is
   faithfulness, not quality: CPU drift of the variant vs FP32 (0.949–0.966)
   is identical on both devices — the NPU executes THIS graph exactly; the
   graph's own quality cost is a separate, disclosed number. A per-channel
   weights-only variant (finer scales, better drift) is the obvious quality
   upgrade and is untested — recorded as future work, not hidden.
7. **"Weights-only b6 also works, so batching was never the issue."** False and
   checked: the weights-only graph at native b6 corrupts to 0.2363 — the pure
   FP32 native-batching signature, exactly as the two-regime model predicts.
   The recipe is weights-only × batch-1 driving; both halves are load-bearing.

## Culprit claim (Claim B) — proof status

MiniLM depth proof: QUANT-HUNT-Q1.md — embeddings boundary exact (1.0); layer-0
walk: Q/K/V projections, scores, softmax, context all ≥ 0.9959; the
attention-output dense QDQ MatMul output collapses to 0.148; its combined
per-channel scale vector is the first parameter-level disagreement between the
devices (cos 0.533 at ≤1e-4 abs diff); integer-accumulator cast diffs ~17× the
Q/K/V baseline. Error compounds per layer (0.952 → 0.533 pooled). Mechanism
triangulation: NNCF's own QDQ graph corrupts WORSE (0.1075); ORT dynamic
(0.9328), ORT static per-tensor (0.1781) fail; per-channel QDQ and QOperator
graphs are refused at conversion; weights-only (no activation quantization
anywhere) is exact. Every graph containing statically quantized activations
fails; the only exact quantized graph has none.

Cross-model replication of the first-divergence walk ✅ (generic layer-0 walk,
every float tensor exposed, chunk 0, tensors saved to pool/proof-tensors/
walk2_*.npz and the decisive cosines independently recomputed from them):

- **e5-small** (QOperator dialect, different exporter path): upstream computed
  tensors faithful (query MatMul token-mean cos 1.0, independently recomputed);
  the FIRST divergent computed tensor in layer 0 is the value projection's
  combined quant-scales tensor (`.../attention/self/value/MatMul_quant_scales_mul`,
  cos **0.1228**); the attention-output dense's scales tensor and output are
  0.0. 37 of 66 computed layer-0 tensors end below 0.99.
- **ModernBERT** (QOperator dialect, 22 layers, rotary attention): only mild
  sub-gate noise precedes it (rotary Transpose 0.9857); the first catastrophic
  tensor is the attention-output projection's combined quant-scales tensor
  (`.../attn/Wo/MatMul_quant_scales_mul`, cos **0.1121**), and that MatMul's
  output collapses to 0.034. 30 of 72 computed layer-0 tensors end below 0.99.

**Generalized culprit statement (proven on 3 models, 2 graph dialects):**
inside the first encoder layer, everything upstream of the quantized MatMuls
is executed faithfully; the first catastrophic divergence is the quantized
MatMuls' combined-scale path (the per-channel scale composition feeding the
integer MatMul), with the attention-output projection the worst hit in two of
three models and its scales path implicated in all three. Combined with the
weights-only exactness (Claim A), the mechanism is triangulated from both
sides: remove activation/scale quantization from the graph and the NPU is
exact; every graph that carries it breaks at the scales first.

## What this does NOT claim

- Not a claim about other NPU generations, other drivers, or other OpenVINO
  versions (the 2025.x bisect is Branch 2 of the follow-on package).
- The two candidate sub-mechanisms inside the scales path (scale-vector
  reordering vs integer-accumulator handling) are not fully separated; the
  evidence (scale vectors disagreeing at cos 0.11–0.53 with ≤1e-4 abs diffs on
  MiniLM) favors a layout/reordering fault in scale composition, stated as
  such — a hypothesis with receipts, not a proven root cause at silicon level.
- Quantization QUALITY of the workaround (per-tensor scales, CPU drift
  0.949–0.966 vs FP32) is a model-quality question separate from execution
  faithfulness; per-channel weights-only is the recorded next step for it.

## Artifact index

- QUANT-HUNT-Q1.md (localization), QUANT-HUNT-Q236.md (schemes/NNCF/
  sweep), QUANT-HUNT-Q45.md (concurrent/iGPU), QUANT-HUNT-Q2e via Q236 §Q2e,
  SIM-QUANT-HUNT.md (the plan).
- pool/proof_analyzer.py + proof_analyzer_output.json (route 2),
  pool/proof-tensors/ (24 tensor files + 4 walk archives),
  Vira D:\npu-quant-hunt\ results_proof_rep{1,2,3}.json, results_generalize.json,
  results_ort_ref.json, results_walk2_{e5,mb}.json, gen reports + variant SHAs.
