# OpenVINO NPU embedding-integrity probe

A BERT-family sentence-embedding model (`all-MiniLM-L6-v2`, ONNX export)
produces **numerically corrupted embeddings on the Intel AI Boost NPU**
(Arrow Lake) under OpenVINO 2026.4.1 in every configuration tested except
one — reproduced on this configuration:

- **FP32 graph, batch 1: exact** — cosine 1.0 vs the CPU FP32 reference on
  every input, under both NPU drivers tested and both compilers.
- **FP32 graph, batch ≥ 2: corrupted** — per-input cosine as low as **0.163**
  (batch 2) and 0.230 (batch 6). Corruption is already total at batch 2; it
  is a cliff, not a gradual degradation.
- **Dynamically-quantized graph, any batch: corrupted** — per-input cosine
  0.319–0.469 depending on batch and driver.

The same graphs on CPU are correct (FP32 exact; quantized shows only normal
quantization drift, min ≈ 0.986). The corruption is present in the raw
`last_hidden_state` output, is deterministic across fresh processes and fresh
compiles, and is **batch-dependent**: the quantized graph's batch-6 outputs
agree with its own batch-1 outputs only at cosine 0.886–0.989, so embeddings
produced at different batch sizes are not wrong in a consistent way and
cannot be repaired post-hoc.

Upstream report: [openvinotoolkit/openvino#40411](https://github.com/openvinotoolkit/openvino/issues/40411)

## Configuration (pinned — see VERSIONS.md for the full record)

| Item | Value |
|---|---|
| NPU | Intel(R) AI Boost, Arrow Lake (`PCI\VEN_8086&DEV_AD1D`) |
| CPU | Intel Core Ultra 7 270K Plus |
| OS | Windows 11 Pro 10.0.26300 |
| OpenVINO | 2026.4.1-22982 |
| NPU drivers tested | **32.0.100.4778** and **32.0.100.5540** |
| Model | all-MiniLM-L6-v2 ONNX FP32 export + dynamically-quantized counterpart (SHA-256 in VERSIONS.md) |
| Inputs | Static shapes `[B, 256]`, sequence length 256 |

## What was ruled out

- **Driver update:** updating the NPU driver 32.0.100.4778 → 32.0.100.5540
  did **not** fix either arm. FP32 batch 2 and batch 6 reproduce the old
  values bit-for-bit; the quantized arm's outputs changed but remain corrupt
  (batch-6 min 0.373, batch-1 min 0.319). The 5540 release notes' fix for
  "incorrect results with grouped INT8 quantized weights" does not rescue
  this graph.
- **Compiler type:** with `compiler_type=PLUGIN`, the FP32 batch-6 output is
  **bit-identical** to the DRIVER compiler's output (the same wrong values);
  the quantized batch-6 output differs but is equally wrong. For FP32,
  compiler choice made no difference — the defect sits in a path both
  compilers share. (With no explicit setting, compiles on this machine
  resolve to the DRIVER compiler.)
- **Input element type:** feeding int32 instead of int64 inputs changes
  nothing (≤ 0.0002 on one input, identical elsewhere).
- **Quantization toggles:** `compiler_dynamic_quantization` and
  `qdq_optimization` exist in 2026.4.1 and accept values, but all toggle
  cells are numerically identical to the default cell at batch 1 and 6.
- **Feeding / pooling / padding:** inputs fed by name (order verified);
  `token_type_ids` all zero; attention-mask sums equal the true token
  lengths; CLS-pooling and all-position-pooling variants do not reproduce
  the NPU results; float32 vs float64 pooling is identical; the graph has a
  single output (`last_hidden_state`), so there is no output-selection
  ambiguity. The identical code path is exact on CPU.

## Results

Per-input cosines vs the FP32 CPU reference (gate ≥ 0.99). Full raw results,
with the source receipt for every number, are in [`results/`](results/)
(see `results/PROVENANCE.md`).

| Configuration | Min cosine | Verdict |
|---|---|---|
| CPU, FP32, batch 1 / 6 | 1.0 | ✅ exact (reference) |
| CPU, quantized, batch 1 / 6 | 0.986 / 0.989 | ✅ normal quant drift |
| NPU, FP32, batch 1 | 1.0 | ✅ exact — the only safe NPU cell |
| NPU, FP32, batch 2 | **0.163** | ❌ corrupt |
| NPU, FP32, batch 6 | 0.230 | ❌ corrupt |
| NPU, quantized, batch 1 | 0.338 (driver 4778) / 0.319 (driver 5540) | ❌ corrupt |
| NPU, quantized, batch 6 | 0.373 | ❌ corrupt |

## Reproducing

`probe.py` is a sanitized, self-contained version of the measuring fixture:
it embeds six **invented** sentences (`synthetic_inputs.json` — no user data,
no real corpus text) and runs the CPU controls and the NPU cells above,
verifying the model files' SHA-256 against the pinned values first.

```
pip install -r requirements.txt
# place model.onnx, model_quantized.onnx, tokenizer.json in model/ (see model/README.md)
python probe.py
```

**Status: fixture rerun completed 2026-11-27 — defect reproduced on this
configuration.** The sanitized fixture in this repo was re-run on the
pinned configuration (OpenVINO 2026.4.1-22982, NPU driver 32.0.100.5540,
model files SHA-256-verified against the pinned hashes before the run).
The pattern matched the original measurements in every cell: NPU FP32
batch-1 exact (cosine 1.0 ×6); NPU FP32 batch-2 min 0.3205 and batch-6
min 0.3475; NPU quantized batch-1 min 0.2385 and batch-6 min 0.2446 — all
far below the 0.99 gate — while the CPU controls behaved normally (FP32
1.0 ×6; quantized drift min 0.9877/0.9866). Per-input values differ from
the original measurements because the sanitized fixture uses different
sentences; the comparison is on the pattern and band per cell. Raw rerun
receipt: `results/rerun-2026-11-27.json`. The numbers in `results/` from
the original measurements remain the primary evidence; the rerun confirms
the sanitized fixture reproduces them.

## Round 2 (2026-11-27): root causes, workarounds, bisect

- **FP32 regime — root cause isolated:** the defect lives in the
  compiler's native batching path. Concurrent batch-1 async requests
  are exact (0.999997) at throughput parity; the odd(b) variant law
  (distinct outputs = the odd part of the batch size) fingerprints
  the batched lowering.
- **Quantized regime — culprit + workaround:** the first catastrophic
  divergence is at a quantized MatMul, its combined quant-scales path
  implicated across three models and two quantization dialects. A
  weights-only INT8 graph (activations never quantized) at batch 1 is
  exact (0.9996) — proven five ways: fresh-process repetition,
  independent recomputation from saved tensors, an ONNX Runtime
  cross-check, cross-model + 60-chunk generalization, and an
  adversarial audit. Full write-up: docs/PROGRAM-FINAL-REPORT.md.
- **Version bisect:** OpenVINO 2025.4.0 corrupts identically — both
  regimes predate 2026.4; there is no regression window.

### Round-2 model sources

Stock graphs are public Hugging Face exports; verify by SHA-256 after
download. (Layout follows the pattern documented in the probe receipts:
graphs under `onnx/`, `tokenizer.json` + `config.json` at the repo root.)

**all-MiniLM-L6-v2 (canonical probe model)** — repo:
https://huggingface.co/Xenova/all-MiniLM-L6-v2

| File | SHA-256 |
|---|---|
| `onnx/model.onnx` (FP32) | `759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e` |
| `onnx/model_quantized.onnx` | `AFDB6F1A0E45B715D0BB9B11772F032C399BABD23BFC31FED1C170AFC848BDB1` |
| `tokenizer.json` | `DA0E79933B9ED51798A3AE27893D3C5FA4A201126CEF75586296DF9B4D2C62A0` |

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
locally by probes/quant_surgery2_vira.py from the stock quantized graph
above; the proven instance's SHA-256 is
`224ea05410076bf08fec166bd4f8a57f7e50cb4e9c1e1cffbf12721f8c17dec9`
(docs/QUANT-PROOF-CONSOLIDATED.md).

**Fixture:** the canonical 6-chunk `chunks.json` (SHA-256
`fd1e7ca35dde61123fe1d2dc0f80104ba1f60492c8e2d590501bc604476f53d9`) is the
project's own text fixture, not a public download; the 60 generalization
chunks are backlog ids 99–158 of the same local corpus.

## Scope of the claim

The defect is established for the pinned configuration above and for this
model graph. Whether it is specific to this graph or general across
BERT-family embedders on this NPU/driver combination is **untested** — no
second embedding model was available locally during the measurement, and
nothing here claims otherwise.

## License

Copyright © 2026 Dripstatic Studios. All rights reserved.

This repository is published as a reproduction and verification artifact for
the upstream report linked above: the probe, its inputs, and its measured
results may be read, run, and cited for the purpose of reproducing or
verifying the reported defect. No other rights are granted.
