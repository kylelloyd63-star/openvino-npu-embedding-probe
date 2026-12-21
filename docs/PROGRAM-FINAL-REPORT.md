# OpenVINO NPU embedding investigation

The Windows experiments began on 27 November 2026. They tested two changes
that can affect an embedding without causing an inference exception. The
first changes the static batch shape. The second changes the graph through
quantization. [The runnable experiment](../README.md) isolates these
conditions using six synthetic sentences and fixed MiniLM model hashes.

## Evidence by graph

The [five-model follow-up](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7231192344)
reported the following minimum cosines against CPU FP32 on the **original
six inputs**. The Windows system used Intel AI Boost, driver 32.0.100.5540
and OpenVINO 2026.4.1. CLIP used its own pooling and sequence length 77.
The other graphs used length 256. Values below reproduce the upstream
summary, including its rounding. Full input texts and individual outputs
for all five models are unavailable here.

| Model | FP32 batch 1 | FP32 batch 2 | FP32 batch 6 | Quantized batch 1 | Quantized batch 6 |
|---|---:|---:|---:|---:|---:|
| MiniLM-L6 | 1.0 | 0.163 | 0.230 | 0.338 | 0.373 |
| e5-small | 1.0 | 0.650 | 0.627 | 0.696 | 0.691 |
| MPNet | 1.0 | 0.027 | 0.030 | 0.076 | 0.085 |
| ModernBERT | 1.0 | 1.0 | 1.0 | 0.677 | 0.764 |
| CLIP text | 1.0 | 1.0 | 1.0 | 0.587 | 0.586 |

The matrix combines earlier MiniLM measurements and follow-up tests.
For the driver-specific MiniLM quantized batch 1 result, [probe 4](../results/probe4-driver-5540.json)
reports **0.3193** on 5540. The earlier **0.3379** used 4778. Neither
value is the synthetic rerun's **0.2385**. Quantization itself can lower
similarity on CPU, so the matrix alone cannot identify the cause.

## Static batching

With identical MiniLM inputs repeated across rows, the number of distinct
embeddings for batch sizes 2 through 8 was 1, 3, 1, 5, 3, 7, 1. This equals
the odd factor left after dividing each tested size by powers of two.
[Row groups](../results/vira-hunt-p5-results.json) show a pattern consistent
with a batch-dependent implementation effect. The specific compiler
operation responsible is unresolved.

[Separate batch-1 requests](BREAKTHROUGH-HUNT-P6.md) reached a minimum of
0.999997, including concurrent execution. The [timing record](../results/vira-hunt-p6-results.json)
shows 124.70 chunks/s for concurrent requests and 132.05 for native batch 6
in the 60-chunk trial. These are warm measurements from one machine.
Use a local control before choosing throughput or accuracy settings.

## Quantized graphs

A [MiniLM layer comparison](QUANT-HUNT-Q1.md) found a large divergence at
the first attention-output dense matrix multiplication. Related comparisons
on [e5-small](../results/vira-results_walk2_e5.json) and
[ModernBERT](../results/vira-results_walk2_mb.json) implicated scale
calculations. Intermediate outputs can affect compilation. Determining
which compiler transformation causes the difference needs further work.

A derived weights-only INT8 graph at batch 1 reached **0.9996 against
CPU execution of that same graph** in [three repeated trials](QUANT-PROOF-CONSOLIDATED.md).
Its reported similarity to CPU FP32 was only 0.949–0.966. Matching the CPU
implementation of a changed graph does not guarantee the original embedding
quality. The [further-input results](../results/vira-results_generalize.json)
use 60 additional texts, 26 previously used for calibration of another
variant. The texts, raw tensors and derived weights are outside this package.

## Independent reproduction and limits

[Matthew Boyle's Linux report](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7892080797)
describes both MiniLM patterns on a Core Ultra 5 235T with compiler 524293,
including the repeated-row pattern through batch 6. He reports a minimum
of 0.999996 for FP32 batch 1, including reused and concurrent requests.
He did not report a standalone weights-only CPU/NPU comparison. His
separate iGPU observation remains outside this NPU finding.

A [comparison with 2025.4.0](BISECT-2025-RECEIPTS.md) also found low scores
in both regimes and observed an additional sequential-request problem.
Two versions cannot date the introduction of the issue. The
[upstream discussion](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7254229887)
records the follow-up and open questions. Validate each device, graph,
driver and workload independently.
