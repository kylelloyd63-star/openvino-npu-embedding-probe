# Model files go here (not bundled with this repo)

Download the ONNX export of all-MiniLM-L6-v2 — the `onnx` folder of the
Hugging Face repo `Xenova/all-MiniLM-L6-v2` — and place these three files in
this directory:

- `model.onnx`
- `model_quantized.onnx`
- `tokenizer.json`

`probe.py` verifies each file's SHA-256 against the values the defect was
reproduced with (see `../VERSIONS.md`) before running, and aborts on a
mismatch. If your export's hash differs (a re-export can legitimately differ
byte-for-byte), pass `--allow-hash-mismatch` — but note that a different file
is a different fixture, and results should be reported as such.
