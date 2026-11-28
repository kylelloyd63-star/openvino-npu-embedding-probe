# Provenance — where every number in this folder came from

All measurements were taken on 2026-11-27 by the measuring lab's NPU probe
lane (four probe runs, "probes 1–4") on the configuration pinned in
`../VERSIONS.md`, using a fixed 6-input probe set (token lengths
67/61/73/62/73/57 at sequence length 256). The files here are the numeric
results extracted from the lane's raw output files; each file below names its
source receipt document. Per-input cosines are against the FP32 CPU reference
(mean-pool over attention mask in float64, L2-normalized); gate ≥ 0.99.

| File in this folder | Probe | Source receipt document | Source raw output |
|---|---|---|---|
| `probe1-space-probe.json` | 1 — device × graph arms, hidden-state localization, suspect checks | `VIRA-SPACE-PROBE-RECEIPTS.md` | `vira-probe-results.json` |
| `probe2-compiler-type.json` | 2 — DRIVER vs PLUGIN compiler A/B, int32-input arm | `VIRA-COMPILER-PROBE-RECEIPTS.md` | `vira-compiler-probe-results.json`, `vira-compiler-probe-int32-results.json` |
| `probe3-batch-threshold-and-quant-toggles.json` | 3 — FP32 batch threshold 1–6; `compiler_dynamic_quantization` / `qdq_optimization` toggle cells | `VIRA-DEEPENING-RECEIPTS.md` | `vira-deepening-probe-results.json` |
| `probe4-driver-5540.json` | 4 — full re-probe after the driver update 32.0.100.4778 → 32.0.100.5540 | `DRIVER-BISECT-RECEIPTS.md` | `vira-driver-bisect-probe-results.json` |

Headline numbers and their sources:

| Number | Value | Source |
|---|---|---|
| NPU FP32 batch-1 cosine | 1.0 ×6 (exact) | All four probes (control cell in each) |
| NPU FP32 batch-2 min cosine | **0.1630** (per-input 0.2178, 0.3653, 0.1630, 0.3084, 0.3382, 0.2655) | Probe 3, `VIRA-DEEPENING-RECEIPTS.md` §2; reproduced bit-identically in probe 4 (`DRIVER-BISECT-RECEIPTS.md` §4) |
| NPU FP32 batch-6 min cosine | 0.2303 | Probe 1 (`VIRA-SPACE-PROBE-RECEIPTS.md` §2, arm 3b); replicated exactly in probes 2, 3, 4 |
| NPU quantized batch-1 min cosine | 0.3379 (driver 4778); 0.3193 (driver 5540) | Probe 3 §3 (4778); probe 4 §4 (5540) |
| NPU quantized batch-6 min cosine | 0.3728 DRIVER compiler / 0.3730 PLUGIN compiler (driver 4778); 0.3730 (driver 5540) | Probe 2 §3; probe 4 §4 |
| CPU quantized drift (control) | min 0.986 (batch 1), 0.989 (batch 6) | Probe 1 §2, arm 2 |
| Compiler A/B on FP32 batch-6 | PLUGIN output bit-identical to DRIVER output | Probe 2 §3–§4 |
| Quant toggle cells | All 8 toggle cells numerically identical to default | Probe 3 §3 |
| Model SHA-256 (FP32 / quantized / tokenizer) | see `../VERSIONS.md` | `NPU-WASH-RECEIPTS.md`; `MAC-NE-WASH-RECEIPTS.md` |

Cross-checks that make the four probes mutually comparable: each probe
computed its CPU FP32 reference fresh and verified it against the previous
probes' saved references at cosine 1.0 ×6, and each probe's default cells
replicated the earlier probes' published numbers exactly before any new
variable was introduced.
