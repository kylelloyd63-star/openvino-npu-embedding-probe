# OpenVINO NPU embedding-integrity probe

Does changing the batch size change the meaning of an embedding? On the tested
Intel Arrow Lake NPUs with OpenVINO 2026.4.1, the same six sentences produced
very different MiniLM embeddings when submitted as a batch. A second failure
appeared with the stock dynamically quantized graph, even at batch 1.

[Upstream issue #40411](https://github.com/openvinotoolkit/openvino/issues/40411) ·
[Windows measurements](results/rerun-2026-11-27.json) ·
[Independent Linux reproduction by Matthew Boyle](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7892080797)

## Check the published evidence

From a Git checkout, run `python verify.py` with Python 3.10 or later. This
checks the tracked files against [SHA256SUMS.txt](SHA256SUMS.txt) and
recomputes the minima and verdicts from the nine saved cells. It needs no
model files, third-party Python packages or accelerator. It cannot establish
that a device executed the graph. See [the manifest](MANIFEST.md) for scope.

## Reproduce on your machine

1. Use an Intel NPU visible to OpenVINO for the device comparison. Record your
   OS, processor, driver and compiler versions. See [tested versions](VERSIONS.md).
2. In a fresh Python 3.13 environment, run `python -m pip install -r requirements.txt`.
3. [Download the three model files](model/README.md) into `model/`.
   The probe checks all three SHA-256 values before inference.
4. Run `python probe.py --require-npu`. For CPU controls alone, omit
   `--require-npu` on a CPU-only host. For a compiler comparison, use
   `--compiler driver` or `--compiler plugin` where supported and a different
   `--out` file for each run.

The probe uses six [invented sentences](synthetic_inputs.json), static
`[batch, 256]` inputs and right padding. It mean-pools the last hidden state
over the attention mask in float64, then normalizes each row. It creates new
per-cell OpenVINO cache directories on each run. Inspect `probe-run-results.json`
for device names, actual hashes, token lengths, individual scores and verdicts.
Review errors for local paths before sharing. An execution error is
inconclusive. A completed measurement can contain numerical failures.

## How to interpret the numbers

Each score is the cosine of one embedding against **CPU FP32 at batch 1**
for the same input. A cell passes when **all six scores are at least 0.99**.
A high average cannot compensate for a low individual score. The script uses
unrounded scores for new verdicts. Historical Windows scores below were
recorded to four decimals. A displayed 1.0000 does not establish bit equality.

| Graph and device | Batch | Windows minimum | Linux minimum | Windows verdict |
|---|---:|---:|---:|---|
| CPU FP32 | 1 | 1.0000 | reference | Reference |
| CPU FP32 | 6 | 1.0000 | 1.000000 | Pass |
| CPU quantized | 1 | 0.9877 | 0.987687 | Fail |
| CPU quantized | 6 | 0.9866 | 0.986596 | Fail |
| NPU FP32 | 1 | 1.0000 | 0.999996 | Pass |
| NPU FP32 | 2 | 0.3205 | 0.320548 | Fail |
| NPU FP32 | 6 | 0.3475 | 0.347523 | Fail |
| NPU quantized | 1 | 0.2385 | 0.238512 | Fail |
| NPU quantized | 6 | 0.2446 | [reported as a range](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7892080797) | Fail |

Windows used driver 32.0.100.5540. Boyle reports matching fixture hashes,
OpenVINO 2026.4.1 and compiler 524293 on Ubuntu. The Linux batch 2 and 6
FP32 and batch 1 quantized values above come from his explicit DRIVER run,
which he reports matched the default. His three quantized NPU minima for
batches 1, 2 and 6 span 0.238407–0.244643. He also measured FP32 batch 1
with sequential request reuse and four concurrent requests. Both passed.

**To compare a new run**, first check the file hashes, sequence length and
token lengths (46, 62, 55, 58, 54, 55). CPU FP32 batch 6 and NPU FP32
batch 1 should pass in the reported pattern. NPU FP32 batches 2 and 6
and NPU quantized batches 1 and 6 fell far below the gate. Report the
actual scores, including the quantized CPU controls. Those controls also
miss 0.99, so crossing that threshold alone cannot identify an NPU defect.
Compare the same quantized graph on both devices to separate model changes
from execution differences. A CPU-only run cannot reproduce either NPU result.

## Scope and reuse

The [original measurements](results/PROVENANCE.md) used different texts.
The 0.1630 minimum often quoted for FP32 batch 2 belongs to those inputs.
Only the synthetic MiniLM fixture is self-contained apart from the model and
runtime. [Follow-up experiments](docs/PROGRAM-FINAL-REPORT.md) tested e5-small,
MPNet, ModernBERT and CLIP. Their results vary by graph. The investigation
narrows the failure conditions and does not establish a universal hardware
fault or a guaranteed workaround.

© 2026 Dripstatic Studios. All rights reserved. The [license](LICENSE) allows
reading, running and citing the probe, synthetic inputs and results for
reproduction or verification of this report. This is a public research
artifact. Model files are distributed separately by their publishers.
