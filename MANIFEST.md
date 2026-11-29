# REPO UPDATE PACKAGE — STAGED, NOT PUSHED (publishing is Kyle's tap)

Target repo: github.com/kylelloyd63-star/openvino-npu-embedding-probe
(public, commit 22cea8cd at staging time). Prepared 2026-11-27 by the
quant-hunt lane after the hunt + proof package + version bisect completed.
Nothing here has been pushed, and follow-up 4 for issue #40411 has NOT been
posted (its draft is held in pool/ and is deliberately NOT part of this
package).

Publisher pass (2026-11-27, per the SIM-PUBLISH-DECISION red-team):
E12/E13 applied to docs/PROGRAM-FINAL-REPORT.md §9; E14 applied to this
package (comment draft excluded, probe paths parameterized, model sources
added below). Still nothing pushed.

F1/F2 closeout (2026-11-27): the generalization fixture's description was
rescoped and disclosed — mirroring edit E9 — in
docs/QUANT-PROOF-CONSOLIDATED.md, docs/PROGRAM-FINAL-REPORT.md,
probes/quant_generalize_vira.py (header + comments),
probes/proof_analyzer.py (comments) and this manifest: 26 of the 60
chunks (ids 99–124) had served earlier as NNCF calibration texts, and the
reported min 0.9996 is over the 34 chunks untouched by any hunt step. No
unscoped version of that claim remains anywhere in the package (raw
result JSON keys and tensor filenames are unchanged — they are the
evidence record). The comment draft's internal "B7" label was reworded
in pool/ (the draft is not part of this package). SHA256SUMS.txt
regenerated.

## Contents (38 files + this manifest, hashes in SHA256SUMS.txt)

- **results/** (23 JSONs) — raw outputs for: the P6 FP32 breakthrough
  (natively-batched vs concurrent batch-1, three fresh-process checks, P1
  contamination, P5 odd(b) law); the quant hunt (Q1 layer walk ×2 passes,
  scheme variants, Q2e weights-only, Q4/Q5 execution modes + iGPU,
  surgery generation log + per-model surgery audits); the five-route proof
  package (proof reps 1–3, generalization incl. the 60-chunk fixture
  (ids 99–158; 26 of them served earlier as NNCF calibration texts, min
  0.9996 over the 34 untouched by any hunt step), independent analyzer
  output); the cross-model culprit walks (e5, ModernBERT); the
  OpenVINO 2025.4 bisect.
- **probes/** (7 scripts) — the decisive probe/surgery/analyzer sources:
  weights-only check ×3-rep runner, generalization probe, generalized
  surgery (generate+strip+audit), ONNX-Runtime reference runner, generic
  layer walk, independent analyzer, 2025 bisect probe. Paths are
  parameterized (publisher pass, 2026-11-27): each script reads its base
  folder from an environment variable (NPU_PROBE_BASE, plus NPU_BISECT_OUT
  / NPU_E5_DIR / NPU_MB_DIR / PROOF_TENSORS_DIR where relevant) via a
  clearly marked config block at its head; the original lab paths are
  recorded in those comments for provenance. quant_surgery2_vira.py is
  argv-driven and needed no change.
- **docs/** (7 files) — BREAKTHROUGH-HUNT-P6, QUANT-HUNT-Q1 / Q236 / Q45,
  QUANT-PROOF-CONSOLIDATED, BISECT-2025-RECEIPTS, PROGRAM-FINAL-REPORT.
  (The follow-up-4 comment draft is NOT included: it is for the issue, not
  the repo, and pushing a file headed "DRAFT — DO NOT POST" would
  pre-publish the comment in draft form. It lives in
  pool/followup4-comment-body-DRAFT.md.)

## Suggested repo changes when Kyle approves

1. Add results/ + probes/ + docs/ as new top-level folders (existing repo
   files untouched).
2. README: add a "Round 2" section — FP32 root cause + workaround,
   quant culprit + weights-only workaround (five-route proof), 2025.4
   bisect verdict — linking docs/PROGRAM-FINAL-REPORT.md as the overview.
   Drafted text, ready to paste:

   > ## Round 2 (2026-11-27): root causes, workarounds, bisect
   >
   > - **FP32 regime — root cause isolated:** the defect lives in the
   >   compiler's native batching path. Concurrent batch-1 async requests
   >   are exact (0.999997) at throughput parity; the odd(b) variant law
   >   (distinct outputs = the odd part of the batch size) fingerprints
   >   the batched lowering.
   > - **Quantized regime — culprit + workaround:** the first catastrophic
   >   divergence is at a quantized MatMul, its combined quant-scales path
   >   implicated across three models and two quantization dialects. A
   >   weights-only INT8 graph (activations never quantized) at batch 1 is
   >   exact (0.9996) — proven five ways: fresh-process repetition,
   >   independent recomputation from saved tensors, an ONNX Runtime
   >   cross-check, cross-model + 60-chunk generalization, and an
   >   adversarial audit. Full write-up: docs/PROGRAM-FINAL-REPORT.md.
   > - **Version bisect:** OpenVINO 2025.4.0 corrupts identically — both
   >   regimes predate 2026.4; there is no regression window.

3. Do NOT include: the .npy/.npz tensor archives (proof-tensors/, ~100 MB —
   offer on request), the wash application's operational receipts, or anything from
   the internal archive.
4. README: add a "Reproducing" section from the model-source table below,
   so the stock graphs are fetchable and hash-verifiable.

## Honesty notes

- results_ort_ref.json does not exist and is not staged: the ORT reference
  run saved tensors only; every route-3 number is derived from those
  tensors by the independent analyzer (proof_analyzer_output.json).
- The bisect's first run disagreed with its three successors on one cell
  (quant b1); the settled value is staged, the discrepancy is documented
  in docs/BISECT-2025-RECEIPTS.md.

## Model sources (for the README "Reproducing" section)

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
