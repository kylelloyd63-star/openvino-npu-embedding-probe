"""Proof route 3 — independent reference validation with ONNX Runtime CPU.
Runs in the CLONED hunt venv (onnxruntime 1.32). Executes, on CPU:
  (a) the STRIPPED weights-only graph (the workaround graph), and
  (b) the STOCK Xenova quantized graph (the corrupt graph),
on the canonical fixture, and saves the raw hidden states + pooled
embeddings. The VM-side independent analyzer then checks:
  ORT-CPU vs OV-CPU agreement on both graphs (reference unimpeachable),
  and NPU vs ORT-CPU on the weights-only graph (second-framework gate).
Pooling here is deliberately written differently from the probes
(einsum-based) so the comparison is not one code path grading itself."""
import os, json
import numpy as np
import onnxruntime as ort

# --- configuration -------------------------------------------------------
# Lab paths are configurable via environment variables. On the originating
# machine BASE was D:\npu-quant-hunt; it must contain chunks.json,
# tokenizer.json and the model graphs.
BASE = os.environ.get("NPU_PROBE_BASE", "npu-quant-hunt")
# -------------------------------------------------------------------------
SEQ = 256

def load_inputs():
    from tokenizers import Tokenizer
    with open(os.path.join(BASE, "chunks.json"), encoding="utf-8") as f:
        data = json.load(f)
    texts = [c["text"] for c in data["chunks"]]
    tok = Tokenizer.from_file(os.path.join(BASE, "tokenizer.json"))
    pad_id = tok.token_to_id("[PAD]")
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=int(pad_id), pad_token="[PAD]")
    encs = tok.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt = np.array([e.type_ids for e in encs], dtype=np.int64)
    return ids, mask, tt

def pool_einsum(hidden, mask):
    m = mask.astype(np.float64)
    summed = np.einsum("bsh,bs->bh", hidden.astype(np.float64), m)
    counts = np.maximum(m.sum(axis=1), 1e-9)
    pooled = summed / counts[:, None]
    norms = np.sqrt(np.einsum("bh,bh->b", pooled, pooled))
    return pooled / np.maximum(norms, 1e-12)[:, None]

def run_graph(path, tag, ids, mask, tt):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    inames = [i.name for i in sess.get_inputs()]
    feed = {}
    for n in inames:
        if n == "input_ids": feed[n] = ids
        elif n == "attention_mask": feed[n] = mask
        elif n == "token_type_ids": feed[n] = tt
    out = sess.run(None, feed)[0]
    hidden = np.asarray(out)
    np.save(os.path.join(BASE, f"hidden_ort_{tag}.npy"), hidden)
    emb = pool_einsum(hidden, mask)
    np.save(os.path.join(BASE, f"emb_ort_{tag}.npy"), emb)
    print(tag, "hidden", hidden.shape, flush=True)
    return emb

def main():
    ids, mask, tt = load_inputs()
    run_graph(os.path.join(BASE, "model", "variants", "surgery_weightsonly_stripped.onnx"),
              "wo_cpu", ids, mask, tt)
    run_graph(os.path.join(BASE, "model", "minilm_quant.onnx"),
              "stock_cpu", ids, mask, tt)
    print("ORT REF DONE", flush=True)

if __name__ == "__main__":
    main()
