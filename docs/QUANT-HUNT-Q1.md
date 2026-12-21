# Layer comparison for quantized MiniLM

27 November 2026. The first large discrepancy in encoder layer 0 appeared
at the attention-output dense matrix multiplication. Intermediate tensors
were exposed as extra outputs of the quantized graph (SHA-256 afdb6f1a…).
The comparison used CPU and NPU batch 1, the original fixture, fresh
OpenVINO caches and `NPU_BYPASS_UMD_CACHE=1`. Exposing intermediate outputs
can itself change graph compilation.

[Pass A](../results/vira-quant-q1-results.json) · [Pass B](../results/vira-quant-q1b-results.json)

## Pass A — stage boundaries (per-token cosine vs CPU, min over real tokens / mean)

| Stage boundary | Min | Mean | Reading |
|---|---|---|---|
| Embeddings output | **1.0** | **1.0** | exact — embeddings stage is innocent |
| Layer 0 output | 0.811 | 0.952 | **first divergence — inside layer 0** |
| Layer 1 output | 0.642 | 0.874 | compounding |
| Layer 2 output | 0.508 | 0.812 | compounding |
| Layer 3 output | 0.428 | 0.790 | compounding |
| Layer 4 output | 0.252 | 0.783 | compounding |
| Layer 5 output (final) | 0.074 | 0.533 | → pooled embeddings 0.32–0.39 |

Sanity (surgery innocence): multi-output graph on CPU is **identical** to the original graph on CPU (pooled cos 1.0 ×6); the same graph on NPU reproduces the known corruption (pooled 0.324–0.391 vs native-b1's known 0.319–0.417 band). The localization describes the real execution, not a surgery artifact.

## Pass B — layer-0 walk (62 intermediate tensors, flat cosine vs CPU, chunks 0 & 3)

Everything up to the attention output projection is near-exact:

| Tensor (producer op) | Cos (ch0 / ch3) | Note |
|---|---|---|
| Q/K/V combined-scale vectors (Mul) | 0.9997 | constants, abs diff ≤1e-4 |
| Q/K/V MatMul outputs, dequantized (Mul) | 1.0 / 1.0 (Q,K); 0.9997 (V) | V carries ≤1.0 abs error on a few elements |
| Attention scores MatMul / Softmax | 1.0 / 0.9999 | faithful |
| Context MatMul (probs×V) | 0.9976 / 0.9959 | inherits V's small error only |
| **Attn-output dense combined-scale vector (Mul, [384])** | **0.533 / 0.538** | per-channel scale vector disagrees in *direction* between devices (abs diff ≤1e-4 — the values are ~1e-4, so relative error is large) |
| **Attn-output dense MatMul output, dequantized (Mul)** | **0.148 / 0.203** | **FIRST CATASTROPHE — the signal collapses here** |
| Attn-output dense bias Add | −0.038 / −0.023 | inherits the collapse |
| Residual Add (attention output) | 0.966 / 0.969 | exact residual stream dilutes the damage |
| FFN intermediate dense MatMul out | 0.951 / 0.958 | ≈ input's error level — inheritance, no new catastrophe |
| FFN output dense MatMul out | 0.966 / 0.970 | no new catastrophe (its scale vector is exact: cos 1.0) |
| Layer-0 output (LayerNorm Add_1) | 0.964 / 0.965 | consistent with pass A (mean per-token 0.952) |

(One epilogue sanity cell in the pass-B script died on a mask-indexing bug in the *reporting* code after the walk was saved; pass A's sanity cells already establish representativeness for the same surgery pattern, and the pass-B endpoint agrees with pass A's layer-0 boundary. Recorded honestly; the walk data is unaffected.)

## Interpretation — what is named, and what is not

- **Named (op class):** the divergent operation is the **QDQ MatMul** — specifically the attention-output projection MatMul, the first MatMul in the layer whose input activation is itself the output of a prior MatMul chain (attention context) rather than a LayerNorm output. Its Q/K/V siblings, fed directly by the (exact) embeddings LayerNorm, execute near-exactly in the same layer on the same compile.
- **Two candidate sub-mechanisms, not yet separated:** (i) the per-channel combined-scale vector for this MatMul is materialized on the NPU with large *relative* error (cos 0.533 at ~1e-4 absolute magnitudes — consistent with scale precision loss in the compiler's QDQ folding); (ii) the integer accumulator for this MatMul diverges in absolute terms far beyond its siblings (cast-tensor max abs diff ~3,073–3,578 vs ~180 for Q/K/V). Either way the divergent *node* is the same QDQ MatMul; the receipts name the op and record both candidates rather than over-claiming one.
- **Why it compounds:** each of the 6 layers contains the same projection in the same position; pass A shows a fresh error injection at every layer boundary, exactly as a per-layer culprit predicts.
- **Scope guards:** embeddings (incl. its quantized LayerNorm path) are exact; Softmax is exact; LayerNorms inherit but do not originate; the FFN MatMuls in layer 0 show no catastrophic injection. This is a *position/pattern-specific* QDQ MatMul failure, not "all INT8 MatMuls fail" — Q/K/V prove the NPU can execute some QDQ MatMuls faithfully.

See the [follow-up comparisons](QUANT-PROOF-CONSOLIDATED.md) for the other graphs.
