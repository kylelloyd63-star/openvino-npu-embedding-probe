# Reproduction package

| Material | What can be checked |
|---|---|
| [probe.py](probe.py), [inputs](synthetic_inputs.json), [requirements](requirements.txt) | Run the six-sentence MiniLM experiment with [external models](model/README.md) and the appropriate device. |
| [Results](results/) | Four original summaries, a synthetic rerun and 23 follow-up files. [Provenance](results/PROVENANCE.md) describes coverage and limitations. |
| [Report](docs/PROGRAM-FINAL-REPORT.md) and six technical notes | Compare configurations, metrics and unresolved questions. Historical filenames are retained for citation. |
| [Seven follow-up scripts](probes/) | Inspect the methods. Some require external graphs, private inputs, additional libraries or unbundled tensors. |
| [Verifier](verify.py) and tests | Check file integrity and the saved synthetic-run table without an accelerator. |

## Verification

Run `python verify.py` in a Git checkout. It recomputes one SHA-256 for each
tracked file except the checksum list itself. Untracked model files and local
outputs are excluded. Raw result bytes retain their original line endings.
A source archive without Git can use `sha256sum -c SHA256SUMS.txt` to verify
listed files. Checksums detect differences relative to the list. Authenticity
depends on trusting the source revision.

After installing the prerequisites, run `python -m unittest -v` for CPU-only
tests. To maintain the list, review and stage the intended changes, then run
`python verify.py --write`, inspect the difference, and run `python verify.py`.
Regenerating a list from untrusted files would accept those changes.
