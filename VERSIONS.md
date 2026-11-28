# Pinned configuration — the configuration the defect was reproduced on

All measurements in `results/` were taken on this exact stack (recorded by the
measuring lane at run time, 2026-11-27). The defect is claimed **only** for
this configuration; other stacks may behave differently.

## Hardware / OS

| Item | Value |
|---|---|
| CPU | Intel(R) Core(TM) Ultra 7 270K Plus |
| NPU | Intel(R) AI Boost, `PCI\VEN_8086&DEV_AD1D` (Arrow Lake NPU) |
| OS | Microsoft Windows 11 Pro 10.0.26300 |

## Software

| Item | Pinned value |
|---|---|
| OpenVINO | 2026.4.1-22982-e213a147257-releases/2026/4 |
| Python | 3.13.17 |
| tokenizers | 0.23.3 |
| numpy | 2.5.5 |

`requirements.txt` carries the pip-level pins for the probe script.

## NPU driver — both versions tested

| Driver | NPU_COMPILER_VERSION (readback) | Result |
|---|---|---|
| 32.0.100.4778 (2026-04-27, oem103.inf) | 524289 | Defect present (probes 1–3) |
| 32.0.100.5540 (oem15.inf) | 524291 | Defect unchanged (probe 4): FP32 batch>1 bit-identical wrong values; quantized arm still corrupt |

The 32.0.100.5540 release notes state: *"Fixed a compiler issue that could
cause incorrect results with grouped INT8 quantized weights."* That fix did
not change the outcome for this graph on either arm.

## Model

| File | Source | Size | SHA-256 |
|---|---|---|---|
| `model.onnx` (FP32) | `Xenova/all-MiniLM-L6-v2` ONNX export (same weights as `sentence-transformers/all-MiniLM-L6-v2`) | — | `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e` |
| `model_quantized.onnx` (dynamically quantized) | same export family | 22,972,370 B | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |
| `tokenizer.json` | same export family | 711,661 B | `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0` |

Model hashes recorded in the lane's receipts (`NPU-WASH-RECEIPTS.md`,
`MAC-NE-WASH-RECEIPTS.md`) and verified after transfer between machines
during the original measurement.

## Fixed probe parameters

- Sequence length 256, static shapes `[B, 256]` for `input_ids`,
  `attention_mask`, `token_type_ids`; right-padding, pad id 0.
- Pooling: mean over attention mask in float64, then L2 normalization.
- Gate: per-input cosine ≥ 0.99 vs the FP32 CPU reference.
- Every cell compiled with a fresh per-cell compile cache.
- The original measurement used a fixed 6-input probe set (token lengths
  67/61/73/62/73/57). The sanitized fixture in this repo
  (`synthetic_inputs.json`) uses six invented sentences instead; see the
  README's status note on the fixture rerun.
