# Tested configurations

The original Windows experiments ran on 27 November 2026. The table below
describes the main MiniLM runs. The [2025.4.0 comparison](docs/BISECT-2025-RECEIPTS.md)
used a different OpenVINO version. [Matthew Boyle's independent run](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7892080797)
used Ubuntu 26.04.1, Intel Core Ultra 5 235T, NPU 3720 (8086:ad1d),
OpenVINO 2026.4.1 and NPU compiler 524293. Hardware and drivers matter.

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

The [synthetic rerun](results/rerun-2026-11-27.json) records these file hashes.

## Fixed probe parameters

- Sequence length 256, static shapes `[B, 256]` for `input_ids`,
  `attention_mask`, `token_type_ids`; right padding, pad id 0.
- Pooling: mean over attention mask in float64, then L2 normalization.
- Gate: per-input cosine ≥ 0.99 vs the FP32 CPU reference.
- Each new run assigns a unique OpenVINO cache directory per cell.
- The original measurement used a fixed 6-input probe set (token lengths
  67/61/73/62/73/57). The sanitized fixture in this repo
  (`synthetic_inputs.json`) uses six invented sentences instead; see the
  [rerun scores](README.md).

## Additional graphs and inputs

Check each Hugging Face export by SHA-256 after download. (Layout follows the pattern documented in the probe receipts:
graphs under `onnx/`, `tokenizer.json` + `config.json` at the repo root.)

**e5-small** — https://huggingface.co/Xenova/e5-small/resolve/main/onnx/model.onnx
(+ `model_quantized.onnx` alongside it; `tokenizer.json`, `config.json` at
the repo root)

| File | SHA-256 |
|---|---|
| `model.onnx` (FP32) | `9AAE515EB1353C5C39F1E724D2E06E7AFB7CD4C7CECE01FFDD19F15771556F16` |
| `model_quantized.onnx` | `B1C0548B4E4237AA5971D9F50FB0BBEBF3C90FE0A39DD17E25A54F08423F2204` |
| `tokenizer.json` | `D241A60D5E8F04CC1B2B3E9EF7A4921B27BF526D9F6050AB90F9267A1F9E5C66` |

**modernbert-embed-base** — https://huggingface.co/nomic-ai/modernbert-embed-base/resolve/main/onnx/model.onnx
(+ `model_quantized.onnx` alongside it; `tokenizer.json`, `config.json` at
the repo root)

| File | SHA-256 |
|---|---|
| `model.onnx` (FP32) | `3B9DBE455B29FA24F50E7AA7C3AE923B0AD08EA87530CF2FE8E28EBC57A6DDC7` |
| `model_quantized.onnx` | `11B1BD3398254D66A4539883965EA81EAFE76E14A66D734421F63CB9211F890A` |
| `tokenizer.json` | `6C8AAA9A542084F2457EAB775D4EEB51F92A70C0FD9DE28D5EDB0DDEC3C08D30` |

**Derived graph (ours):** the stripped weights-only MiniLM graph is built
locally by [the conversion script](probes/quant_surgery2_vira.py) from the stock quantized graph
above. The measured instance's SHA-256 is
`224ea05410076bf08fec166bd4f8a57f7e50cb4e9c1e1cffbf12721f8c17dec9`
(docs/QUANT-PROOF-CONSOLIDATED.md).

**Fixture:** the canonical 6-chunk `chunks.json` (SHA-256
`fd1e7ca35dde61123fe1d2dc0f80104ba1f60492c8e2d590501bc604476f53d9`) is the
project's own text fixture, not a public download. The 60 additional texts also remain private.
