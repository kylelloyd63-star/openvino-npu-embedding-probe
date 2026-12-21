# Concurrent inference and GPU controls

27 November 2026. Each trial compared a device with CPU execution of
the same quantized graph using six original inputs at length 256.
The minimum per-input threshold was 0.99. OpenVINO 2026.4.1-22982,
NPU driver 1005540. [Measurements](../results/vira-quant-q45-results.json)

## Concurrent batch-1 requests
Quantized MiniLM driven the P6 way (b1-compiled graph, 6 concurrent async requests):

| Arm | Min cos vs CPU-quant | Mean | Verdict |
|---|---|---|---|
| NPU quant native b1 (control) | 0.3189 | 0.3723 | corrupt, as known |
| NPU quant native b6 (control) | 0.3772 | 0.4316 | corrupt, as known |
| **NPU quant concurrent b1 ×6** | **0.3189** | **0.3723** | **corrupt — identical to native b1** |

The concurrent batch-1 scores matched the native batch-1 scores. Changing the request pattern did not restore similarity for this graph.

## GPU controls

CPU quantized similarity to FP32 for these inputs was 0.988–0.991.

| Arm | Min cos vs CPU-quant | Mean | Verdict |
|---|---|---|---|
| GPU.1 quant b6 | **0.9962** | 0.9974 | Pass |
| GPU.1 quant b1 | 0.9871 | 0.9918 | Below 0.99 |
| GPU.0 quant b1 / b6 | NaN | NaN | device anomaly (see note) |


GPU.1 passed at batch 6. Batch 1 scored 0.987–0.993 and missed the threshold.
GPU.0 returned NaN embeddings for the quantized graph at both batches,
despite completing the FP32 batch-1 control. These device-specific results
cannot establish that all GPU execution is unaffected. The
[independent Linux report](https://github.com/openvinotoolkit/openvino/issues/40411#issuecomment-7892080797)
describes a separate iGPU observation that depended on the precision hint.
