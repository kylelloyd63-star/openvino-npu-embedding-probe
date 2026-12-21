"""OpenVINO NPU embedding-integrity probe (sanitized reproduction fixture).

Embeds a fixed set of SYNTHETIC sentences (synthetic_inputs.json — invented
text, no user data) with all-MiniLM-L6-v2 on CPU and on an Intel AI Boost NPU,
and compares per-input cosine similarity of the pooled embeddings against the
FP32 CPU reference.

Configurations exercised:
  CPU  FP32       batch 1, 6   (reference + control)
  CPU  quantized  batch 1, 6   (control vs CPU FP32)
  NPU  FP32       batch 1, 2, 6
  NPU  quantized  batch 1, 6

Recipe (identical to the original measurement): static sequence length 256,
right-padding with pad id 0, token_type_ids from the tokenizer, mean-pooling
over the attention mask in float64, L2 normalization, cosine vs the FP32 CPU
reference, pass gate >= 0.99 per input. Each run uses a new temporary
OpenVINO CACHE_DIR per cell. Driver-internal caches are outside this check.

Model files are NOT bundled. Place them in ./model/ (see model/README.md):
  model.onnx            FP32 export,      SHA-256 pinned below
  model_quantized.onnx  dynamic-quantized counterpart, SHA-256 pinned below
  tokenizer.json
The script verifies the hashes before running and aborts on mismatch
(pass --allow-hash-mismatch to run anyway; the mismatch is recorded).

Usage:
  python probe.py [--require-npu] [--compiler default|driver|plugin] [--out FILE]

NPU cells require an Intel NPU visible to OpenVINO. CPU-only runs cannot
confirm the reported NPU behavior. See VERSIONS.md for tested stacks.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time

import numpy as np

SEQ = 256
GATE = 0.99
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

PINNED_SHA256 = {
    "model.onnx": "759c3cd2b7fe7e93933ad23c4c9181b7396442a2ed746ec7c1d46192c469c46e",
    "model_quantized.onnx": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
    "tokenizer.json": "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0",
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs():
    from tokenizers import Tokenizer

    with open(os.path.join(HERE, "synthetic_inputs.json"), encoding="utf-8") as f:
        texts = json.load(f)["sentences"]
    if len(texts) != 6 or not all(isinstance(t, str) and t.strip() for t in texts):
        raise ValueError("expected six nonempty sentences")
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=0, pad_token="[PAD]")
    encs = tok.encode_batch(texts)
    lens = [int(sum(e.attention_mask)) for e in encs]
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt = np.array([e.type_ids for e in encs], dtype=np.int64)
    return ids, mask, tt, lens


def pool(hidden, mask):
    if hidden.ndim != 3 or hidden.shape[:2] != mask.shape or not np.isfinite(hidden).all():
        raise ValueError("invalid hidden state shape or non-finite output")
    m = mask.astype(np.float64)
    pooled = (hidden.astype(np.float64) * m[:, :, None]).sum(axis=1) / np.clip(
        m.sum(axis=1, keepdims=True), 1e-9, None
    )
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-12):
        raise ValueError("cannot normalize zero or non-finite embeddings")
    return pooled / lengths


def cos_rows(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("embedding shape differs from reference")
    scores = np.sum(a * b, axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite cosine")
    return scores.tolist()


def run_batched(compiled, names, ids, mask, tt, batch):
    arrays = {"input_ids": ids, "attention_mask": mask, "token_type_ids": tt}

    def feed(idx):
        return {n: arrays[n][idx] for n in names}

    n = len(ids)
    rows = []
    for start in range(0, n, batch):
        real = list(range(start, min(start + batch, n)))
        idx = real + [0] * (batch - len(real))  # pad final group by repeating input 0
        out = compiled(feed(idx))
        hidden = np.asarray(list(out.values())[0])
        rows.append(hidden[: len(real)].copy())
    return np.concatenate(rows, axis=0)


def run_cell(core, model_path, device, batch, ids, mask, tt, ref_emb, extra_cfg, tag, cache_root):
    cell = {"tag": tag, "model": os.path.basename(model_path), "device": device, "batch": batch}
    cache_dir = os.path.join(cache_root, tag)
    os.makedirs(cache_dir, exist_ok=True)
    try:
        model = core.read_model(model_path)
        names = [i.get_any_name() for i in model.inputs]
        model.reshape({n: [batch, SEQ] for n in names})
        cfg = {"CACHE_DIR": cache_dir}
        cfg.update(extra_cfg)
        t0 = time.perf_counter()
        compiled = core.compile_model(model, device, cfg)
        cell["compile_s"] = round(time.perf_counter() - t0, 2)
        hidden = run_batched(compiled, names, ids, mask, tt, batch)
        emb = pool(hidden, mask)
        cs = cos_rows(emb, ref_emb)
        cell["cos_vs_ref"] = cs
        cell["cos_min"] = min(cs)
        cell["cos_mean"] = float(np.mean(cs))
        cell["verdict"] = "PASS" if min(cs) >= GATE else "FAIL"
        del compiled
    except Exception as e:  # record, don't crash the whole table
        cell["error"] = f"{type(e).__name__}: {e}"
        cell["verdict"] = "ERROR"
    print(
        f"{tag:28s} min={cell.get('cos_min', float('nan'))!s:>7}  "
        f"mean={cell.get('cos_mean', float('nan'))!s:>7}  {cell['verdict']}"
    )
    return cell


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compiler", choices=["default", "driver", "plugin"], default="default",
                    help="NPU compiler type for the NPU cells (default: no explicit setting)")
    ap.add_argument("--allow-hash-mismatch", action="store_true",
                    help="run even if a model file's SHA-256 differs from the pinned value")
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--require-npu", action="store_true",
                    help="stop if OpenVINO does not list an NPU")
    args = ap.parse_args()
    hashes = {}

    for name, pinned in PINNED_SHA256.items():
        path = os.path.join(MODEL_DIR, name)
        if not os.path.exists(path):
            sys.exit(f"missing model file: {path} (see model/README.md)")
        actual = sha256_of(path)
        hashes[name] = actual
        if actual != pinned:
            msg = f"SHA-256 mismatch for {name}:\n  pinned {pinned}\n  actual {actual}"
            if not args.allow_hash_mismatch:
                sys.exit(msg + "\nAborting (pass --allow-hash-mismatch to run anyway).")
            print("WARNING: " + msg)

    import openvino as ov

    print(f"OpenVINO {ov.__version__}")
    core = ov.Core()
    print("devices:", core.available_devices)
    if args.require_npu and "NPU" not in core.available_devices:
        sys.exit("NPU required but not visible to OpenVINO")
    with tempfile.TemporaryDirectory(prefix="embedding-probe-") as cache_root:
        measure(args, hashes, ov, core, cache_root)


def measure(args, hashes, ov, core, cache_root):
    ids, mask, tt, lens = load_inputs()
    print("token lengths:", lens)

    fp32 = os.path.join(MODEL_DIR, "model.onnx")
    quant = os.path.join(MODEL_DIR, "model_quantized.onnx")
    cells = []

    # Reference: CPU FP32, batch 1, computed directly; every other cell is
    # scored against these embeddings.
    model = core.read_model(fp32)
    names = [i.get_any_name() for i in model.inputs]
    model.reshape({n: [1, SEQ] for n in names})
    compiled = core.compile_model(model, "CPU", {"CACHE_DIR": os.path.join(cache_root, "ref")})
    ref_emb = pool(run_batched(compiled, names, ids, mask, tt, 1), mask)
    del compiled
    cells.append({
        "tag": "cpu_fp32_b1_ref", "model": "model.onnx", "device": "CPU", "batch": 1,
        "cos_vs_ref": [1.0] * len(ids), "cos_min": 1.0, "cos_mean": 1.0,
        "verdict": "REFERENCE",
    })
    print(f"{'cpu_fp32_b1_ref':28s} min=    1.0  mean=    1.0  REFERENCE")

    cells.append(run_cell(core, fp32, "CPU", 6, ids, mask, tt, ref_emb, {}, "cpu_fp32_b6", cache_root))
    cells.append(run_cell(core, quant, "CPU", 1, ids, mask, tt, ref_emb, {}, "cpu_quant_b1", cache_root))
    cells.append(run_cell(core, quant, "CPU", 6, ids, mask, tt, ref_emb, {}, "cpu_quant_b6", cache_root))

    npu_cfg = {}
    if args.compiler != "default":
        from openvino.properties import intel_npu
        from openvino.properties.intel_npu import CompilerType

        npu_cfg[intel_npu.compiler_type] = (
            CompilerType.DRIVER if args.compiler == "driver" else CompilerType.PLUGIN
        )
    if "NPU" in core.available_devices:
        for batch in (1, 2, 6):
            cells.append(run_cell(core, fp32, "NPU", batch, ids, mask, tt, ref_emb,
                                  npu_cfg, f"npu_fp32_b{batch}", cache_root))
        for batch in (1, 6):
            cells.append(run_cell(core, quant, "NPU", batch, ids, mask, tt, ref_emb,
                                  npu_cfg, f"npu_quant_b{batch}", cache_root))
    else:
        print("No NPU device visible to OpenVINO — NPU cells skipped.")

    result = {
        "probe": "openvino-npu-embedding-probe (sanitized fixture)",
        "openvino_version": ov.__version__,
        "devices": core.available_devices,
        "token_lengths": lens,
        "compiler": args.compiler,
        "gate": GATE,
        "model_sha256": hashes,
        "model_hashes_match": hashes == PINNED_SHA256,
        "input_sha256": sha256_of(os.path.join(HERE, "synthetic_inputs.json")),
        "sequence_length": SEQ,
        "cells": cells,
    }
    out_path = args.out or os.path.join(HERE, "probe-run-results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print("wrote", out_path)
    if any(c["verdict"] == "ERROR" for c in cells):
        sys.exit("One or more cells could not be scored")


if __name__ == "__main__":
    main()
