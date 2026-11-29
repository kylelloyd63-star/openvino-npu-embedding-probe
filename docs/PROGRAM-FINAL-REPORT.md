# CROSS-FLEET NPU PROGRAM — FINAL REPORT

**What this is:** the complete record of the 2026-11-27 investigation into
embedding corruption on Intel's AI Boost NPU — how it was found, isolated to
two distinct compiler defects, worked around twice, proven to an
inarguable standard, and filed upstream. One document, ten minutes.

**Environment:** Vira (Intel Core Ultra / Arrow Lake, "AI Boost" NPU),
driver 32.0.100.5540, OpenVINO 2026.4.1-22982 (bisect: 2025.4.0). Reference
machine: Mac mini (Apple Neural Engine via Core ML). Canonical fixture:
6 text chunks, seq 256, SHA-256 fd1e7ca3…; every claim below traces to a
receipt file in this folder or raw JSON in ../pool/.

---

## 1. The discovery

A fleet embedding wash (the wash application's archive refinery) produced embeddings
that didn't match. Systematic probing found the cause: **the NPU silently
returns wrong embeddings for transformer models in two distinct regimes,
while reporting success.** CPU execution of the same graphs is always
correct. Nothing crashes; the corruption is silent, deterministic, and —
in the worst cell — near-total (cosine 0.027 against the correct answer,
where 1.0 is exact and ~0 is unrelated).

## 2. The five-model matrix (who is affected)

FP32 graphs, min per-chunk cosine vs CPU reference, batch 1 / 2 / 6:

| model | arch | b1 | b2 | b6 |
|-------|------|----|----|----|
| MiniLM-L6 | BERT 6×384 | 1.0 | 0.163 | 0.226 |
| e5-small | BERT 12×384 | 1.0 | 0.650 | — |
| MPNet | BERT 12×768 | 1.0 | **0.027** | — |
| ModernBERT | 22×768 | 1.0 | exact | exact |
| CLIP text | causal 12×512 | 1.0 | exact | exact |

Quantized (INT8) graphs: **all five models corrupt at every batch size,
including batch 1** (e.g. MiniLM 0.338 vs FP32 reference; 0.343 vs the same
quantized graph on CPU — the NPU does not execute the quantized graph
faithfully; the CPU does, showing only normal quantization drift).

## 3. Regime 1 — FP32 native batching (isolated + workaround)

- Corruption appears only at batch ≥ 2, only in the BERT family.
- **Not contamination:** each row's output is bit-identical regardless of
  its companion rows (max diff 0.0). No cross-input leakage.
- **The odd(b) law:** identical rows in a batch of size b produce exactly
  odd(b) distinct corrupted variants — a deterministic function of row
  position and batch size. A layout/tiling fault in the batched lowering,
  not numeric noise.
- **Workaround (verified, throughput-neutral):** drive the batch-1 graph
  with concurrent async requests. Exact (0.999997), at parity with native
  batching (125–127 vs 129–132 chunks/s). Triple-checked in fresh
  processes.
- A driver update (4778 → 5540, hash-verified official installer) changed
  nothing in either regime. FP32 batch-1 stayed exact → driver kept.

## 4. Regime 2 — quantized graphs (culprit named + workaround proven)

- **Localization:** layer walk of the stock QDQ MiniLM graph — embeddings
  exact; layer 0 faithful through Q/K/V, scores, softmax, context
  (≥ 0.9959); the **attention-output dense QDQ MatMul output collapses to
  0.148**. Its combined per-channel scale vector is the first
  parameter-level device disagreement (cos 0.533, ≤1e-4 abs diff);
  error compounds per layer thereafter.
- **Replication:** on e5-small and ModernBERT, layer-0 walks find the same
  signature — the first catastrophic tensor is a quantized MatMul's
  **combined quant-scales tensor** (0.123 / 0.112), everything upstream
  faithful. Three models, two quantization dialects (QDQ, QOperator).
- **Dead ends (all tested):** NNCF requantization (worse, 0.108), ORT
  dynamic (0.933), ORT static per-tensor (0.178), per-channel QDQ and
  QOperator (frontend refuses), both documented QDQ compiler toggles
  (inert), performance hints (inert), concurrent batch-1 (0.319 — the
  batching workaround does not touch this regime). The defect is
  NPU-specific: the iGPU executes the same quantized graph exactly.
- **Workaround:** a hand-built **weights-only INT8** graph (INT8 weights
  via DequantizeLinear; activations never quantized) executes **exactly**
  on the NPU at batch 1 — 0.9996. Mechanism, triangulated from both
  sides: statically quantized activations/scales are the corrupt path;
  weight quantization alone is innocent.

## 5. The proof standard applied to the quant workaround

Per the escalation order ("make the proof inarguable — more than one
way"), the claim was not called until all five routes passed
(QUANT-PROOF-CONSOLIDATED.md):

1. **Fresh-process ×3** — sequential + concurrent, 0.9996 every rep.
2. **Independent measurement** — a separately written analyzer recomputed
   every headline cosine from saved raw tensors; all ≥ 0.99; pooling
   cross-validated at 1.0.
3. **Independent reference** — ONNX Runtime CPU agrees with OpenVINO CPU
   (0.9999); the NPU agrees with ONNX Runtime directly (0.9997).
4. **Generalization** — exact on e5 (0.9999) and ModernBERT (0.9997);
   60 further chunks (backlog ids 99–158) that played no part in
   constructing or tuning the weights-only graph: min 0.9996 (26 of the
   60 had served earlier as calibration texts for the rejected NNCF
   variant; restricting to the 34 chunks untouched by any hunt step, min
   is still 0.9996).
5. **Adversarial pass** — stripped-graph audit (36/36 MatMul weights INT8,
   0 FP32 — it cannot secretly run FP32); fresh caches + UMD bypass
   everywhere; the same graph at native b6 corrupts (0.236), proving both
   halves of the recipe are load-bearing. Quantization's own drift
   (0.949–0.966 vs FP32, identical on CPU) disclosed, not hidden.

## 6. Version bisect

OpenVINO 2025.4.0, same machine/driver: both regimes present with the
same signatures (FP32 b6 0.230; quant b1 0.162) — **no regression window;
the defects predate 2026.4.** Bonus finding, triple-verified with the CPU
reference proven bit-identical across versions: 2025.4 additionally
corrupts *sequential* batch-1 inference after the first request — a third
defect that 2026.4.1 has already fixed.

## 7. Collateral audit (what the corruption had touched)

- The wash application v1.1's 99 washed chunks were corrupt-space (mixed batches) —
  rewashed on the Mac's Neural Engine (707 chunks/s native Core ML) and
  swapped in behind a code-level gate: the v1.2 washer refuses to wash
  without a sealed probe receipt. A further 700 backlog chunks washed
  clean and staged.
- The Spark-era (2025) NPU work: SAFE (predates the affected stack).
- SourceToMe's 40,485 embeddings: proven CPU-clean (cos 1.0 spot-proof) —
  no rewash needed.
- The NPU itself was reassigned to the Drip refinery under the gate law
  (FP32 × batch-1), 135.65 chunks/s, scale-tested to 470 chunks.

## 8. The gate law (standing fleet rule, born here)

> **NPU embedding work = FP32 graph × batch exactly 1 (concurrency for
> throughput) × probe-gated (min cos ≥ 0.99 vs reference before any wash).
> Quantized graphs on this NPU stack: weights-only INT8 form only, same
> gate. Anything else is assumed corrupt until proven exact.**

## 9. Upstream

Filed as **openvinotoolkit/openvino#40411** (2026-11-27), with three
follow-ups posted (driver bisect, second model, five-model matrix) and a
fourth — covering §3's isolation, §4's culprit + workaround, and §6's
bisect — drafted and held for the maintainer-facing tap. A public probe
repo (minimal reproducers) is live; a 4-hourly watch monitors the issue.
Weights-only quantization itself is established practice (NNCF weight
compression); what we have not found published elsewhere is an exact
execution path for *this defect* — a demonstration that QDQ embedding
graphs silently mis-execute on this NPU stack, localized to the quantized
MatMuls, with weights-only form as the verified remedy.

## 10. What remains open

- Intel's response on #40411 (watch is live).
- Per-channel weights-only variant (quality upgrade for §4's workaround;
  execution path proven, drift improvement untested).
- Follow-up 4 posting (drafted; Kyle's tap).
- Whether other NPU generations/driver branches share the regimes
  (untested hardware).

---

*Receipts index: SECOND/THIRD/FOURTH/FIFTH-MODEL (matrix), BREAKTHROUGH-
HUNT-P6 + SIM-BREAKTHROUGH (regime 1), QUANT-HUNT-Q1/Q236/Q45 +
QUANT-PROOF-CONSOLIDATED (regime 2), BISECT-2025-RECEIPTS (§6),
BACKLOG-WASH-RECEIPTS (§7), pool/ raw JSON + tensors throughout.*
