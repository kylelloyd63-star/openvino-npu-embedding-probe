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
