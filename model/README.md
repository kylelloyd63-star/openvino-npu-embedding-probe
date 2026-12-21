# MiniLM model files

Use the [Xenova/all-MiniLM-L6-v2 export](https://huggingface.co/Xenova/all-MiniLM-L6-v2).
Review the model publisher's terms. The repository does not include weights.

| Download from the model repository | Save here |
|---|---|
| [onnx/model.onnx](https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model.onnx) | `model/model.onnx` |
| [onnx/model_quantized.onnx](https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx) | `model/model_quantized.onnx` |
| [tokenizer.json](https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json) | `model/tokenizer.json` |

The tokenizer lives at the export root. Download the actual files and check for
accidentally saved web pages or Git LFS pointers. The links track a mutable branch. Check the
[pinned SHA-256 values](../VERSIONS.md) before interpreting a result.

`probe.py` stops on a missing or mismatched file by default. Only use
`--allow-hash-mismatch` to investigate a different export you trust.
The output records the actual hashes and whether all three match.
