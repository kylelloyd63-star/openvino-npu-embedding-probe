# Manifest

Contents of this repository — reproduction package for
`openvinotoolkit/openvino#40411` (NPU embedding corruption on
`all-MiniLM-L6-v2`):

- **results/** (23 JSONs) — raw outputs: FP32 native-batching root
  cause, quantized-MatMul scale-path culprit, five-route proof,
  cross-model walks (e5, ModernBERT), OpenVINO 2025.4 bisect.
- **probes/** (7 scripts) — the probe/surgery/analyzer sources.
  Paths are parameterized via environment variables
  (`NPU_PROBE_BASE` and related) — see each script's header.
- **docs/** (7 files) — write-ups; start with
  `docs/PROGRAM-FINAL-REPORT.md`.

Round 2 was published 2026-11-29 (commit `7faf16a`) and follow-up 4
was posted to `openvinotoolkit/openvino#40411` the same day.
Model sources and SHA-256 hashes for reproduction are in the
README's "Reproducing" section.
