# How to read the measurements

## Public six-sentence fixture

[The Windows rerun](rerun-2026-11-27.json) records the public fixture,
model hashes and nine cells under `raw_probe_output`. Each row contains
six cosines rounded to four places. A historical `MATCH` describes the
expected pattern, including failures. A historical `exact` or 1.0 can
mean agreement at displayed precision. Only explicit byte comparisons
establish bit identity. Both quantized CPU minima miss 0.99.

## Original six-input fixture

The four files below summarize runs from 27 November 2026 on the
[pinned Windows system](../VERSIONS.md). The original texts had token lengths
67/61/73/62/73/57 at sequence length 256. Original record names are included
for traceability. The source documents and tensors are outside this package.
The reference is CPU FP32, mean-pooled over the attention mask in float64
and L2-normalized. The similarity threshold is 0.99 per input.

| File in this folder | Probe | Source receipt document | Source raw output |
|---|---|---|---|
| `probe1-space-probe.json` | 1 — device × graph arms, hidden-state localization, suspect checks | `VIRA-SPACE-PROBE-RECEIPTS.md` | `vira-probe-results.json` |
| `probe2-compiler-type.json` | 2 — DRIVER vs PLUGIN compiler A/B, int32-input arm | `VIRA-COMPILER-PROBE-RECEIPTS.md` | `vira-compiler-probe-results.json`, `vira-compiler-probe-int32-results.json` |
| `probe3-batch-threshold-and-quant-toggles.json` | 3 — FP32 batch threshold 1–6; `compiler_dynamic_quantization` / `qdq_optimization` toggle cells | `VIRA-DEEPENING-RECEIPTS.md` | `vira-deepening-probe-results.json` |
| `probe4-driver-5540.json` | 4 — full re-probe after the driver update 32.0.100.4778 → 32.0.100.5540 | `DRIVER-BISECT-RECEIPTS.md` | `vira-driver-bisect-probe-results.json` |

Headline numbers and their sources:

| Number | Value | Source |
|---|---|---|
| NPU FP32 batch-1 cosine | 1.0 ×6 (rounded) | Original control measurements |
| NPU FP32 batch-2 min cosine | **0.1630** (per-input 0.2178, 0.3653, 0.1630, 0.3084, 0.3382, 0.2655) | Probe 3, `VIRA-DEEPENING-RECEIPTS.md` §2; reproduced bit-identically in probe 4 (`DRIVER-BISECT-RECEIPTS.md` §4) |
| NPU FP32 batch-6 min cosine | 0.2303 | Probe 1 (`VIRA-SPACE-PROBE-RECEIPTS.md` §2, arm 3b); replicated exactly in probes 2, 3, 4 |
| NPU quantized batch-1 min cosine | 0.3379 (driver 4778); 0.3193 (driver 5540) | Probe 3 §3 (4778); probe 4 §4 (5540) |
| NPU quantized batch-6 min cosine | 0.3728 DRIVER compiler / 0.3730 PLUGIN compiler (driver 4778); 0.3730 (driver 5540) | Probe 2 §3; probe 4 §4 |
| CPU quantized drift (control) | min 0.986 (batch 1), 0.989 (batch 6) | Probe 1 §2, arm 2 |
| Compiler A/B on FP32 batch-6 | PLUGIN output bit-identical to DRIVER output | Probe 2 §3–§4 |
| Quant toggle cells | All 8 toggle cells numerically identical to default | Probe 3 §3 |


## Follow-up material

The 23 additional files cover batch structure, graph variants, layer walks,
version comparison and weights-only measurements. Some use CPU execution of
the same graph as their reference. In those files `EXACT` is a historical
threshold label. Check each reference before comparing scores.

[proof_analyzer_output.json](proof_analyzer_output.json) preserves the original
**console transcript** despite its suffix. It contains two JSON objects separated
by `--- MINIMA ---` and a final status line. The [analyzer](../probes/proof_analyzer.py)
requires unbundled tensors. The other 27 files with a `.json` suffix are JSON
documents. Historical path strings in the original outputs describe the measuring
machine. They are unnecessary for the public probe.

See the [report](../docs/PROGRAM-FINAL-REPORT.md) for the model matrix and
[the upstream record](https://github.com/openvinotoolkit/openvino/issues/40411)
for external observations. The experiment logs are preserved byte for byte.
