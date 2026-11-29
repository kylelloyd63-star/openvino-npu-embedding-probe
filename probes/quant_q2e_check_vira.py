"""Proof route 1 — fresh-process repetition of the Q2e exact cell.
Usage: quant_q2e_check.py <rep>   (each launch is a separate process)
Stripped weights-only graph; fresh CACHE_DIRs; in-process CPU reference;
cells: NPU sequential b1 AND NPU concurrent b1 (the P6 driving pattern —
the full practice recipe). All tensors saved with the rep tag."""
import sys, os, json, traceback
os.environ.setdefault("NPU_BYPASS_UMD_CACHE", "1")
import numpy as np

REP = sys.argv[1] if len(sys.argv) > 1 else "x"
# --- configuration -------------------------------------------------------
# Lab paths are configurable via environment variables. On the originating
# machine BASE was D:\npu-quant-hunt; it must contain chunks.json,
# tokenizer.json and the model graphs.
BASE = os.environ.get("NPU_PROBE_BASE", "npu-quant-hunt")
# -------------------------------------------------------------------------
CHUNKS = os.path.join(BASE, "chunks.json")
TOKENIZER = os.path.join(BASE, "tokenizer.json")
WO = os.path.join(BASE, "model", "variants", "surgery_weightsonly_stripped.onnx")
SEQ = 256
GATE = 0.99

def load_inputs():
    from tokenizers import Tokenizer
    with open(CHUNKS, encoding="utf-8") as f:
        data = json.load(f)
    texts = [c["text"] for c in data["chunks"]]
    tok = Tokenizer.from_file(TOKENIZER)
    pad_id = tok.token_to_id("[PAD]")
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=int(pad_id), pad_token="[PAD]")
    encs = tok.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt = np.array([e.type_ids for e in encs], dtype=np.int64)
    return ids, mask, tt

def pool(hidden, mask):
    m64 = mask.astype(np.float64)
    pooled = (hidden.astype(np.float64) * m64[:, :, None]).sum(axis=1) / np.clip(m64.sum(axis=1, keepdims=True), 1e-9, None)
    return pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)

def cos_rows(a, b):
    return [round(float(x), 4) for x in np.sum(a * b, axis=1)]

def make_feed(names, ids, mask, tt):
    def feed_idx(idx):
        d = {}
        for n in names:
            if n == "input_ids": d[n] = ids[idx]
            elif n == "attention_mask": d[n] = mask[idx]
            elif n == "token_type_ids": d[n] = tt[idx]
        return d
    return feed_idx

def compile_m(core, device, batch, tag):
    model = core.read_model(WO)
    names = [i.get_any_name() for i in model.inputs]
    model.reshape({n: [batch, SEQ] for n in names})
    cfg = {}
    if device == "NPU":
        cd = os.path.join(BASE, "cache", tag); os.makedirs(cd, exist_ok=True)
        cfg = {"CACHE_DIR": cd}
    return core.compile_model(model, device, cfg), names

def main():
    import openvino as ov
    results = {"probe": f"quant-proof-q2e-rep{REP}", "openvino_version": ov.__version__}
    core = ov.Core()
    for key in ("NPU_DRIVER_VERSION", "NPU_COMPILER_VERSION"):
        try: results[f"NPU.{key}"] = str(core.get_property("NPU", key))
        except Exception as e: results[f"NPU.{key}"] = f"ERR {e}"
    ids, mask, tt = load_inputs()
    def save():
        with open(os.path.join(BASE, f"results_proof_rep{REP}.json"), "w") as f:
            json.dump(results, f, indent=1)
    comp, names = compile_m(core, "CPU", 6, f"wo_cpu_rep{REP}")
    feed_idx = make_feed(names, ids, mask, tt)
    hidden_ref = np.asarray(list(comp(feed_idx([0, 1, 2, 3, 4, 5])).values())[0])
    del comp
    ref_emb = pool(hidden_ref, mask)
    np.save(os.path.join(BASE, f"hidden_wo_cpu_ref_rep{REP}.npy"), hidden_ref)
    np.save(os.path.join(BASE, f"emb_wo_cpu_ref_rep{REP}.npy"), ref_emb)

    # sequential b1
    comp, names = compile_m(core, "NPU", 1, f"wo_npu_b1_rep{REP}")
    feed_idx = make_feed(names, ids, mask, tt)
    hs = [np.asarray(list(comp(feed_idx([i])).values())[0]) for i in range(6)]
    hidden_seq = np.concatenate(hs, axis=0)
    del comp
    np.save(os.path.join(BASE, f"hidden_wo_npu_b1_rep{REP}.npy"), hidden_seq)
    emb_seq = pool(hidden_seq, mask)
    np.save(os.path.join(BASE, f"emb_wo_npu_b1_rep{REP}.npy"), emb_seq)
    cs = cos_rows(emb_seq, ref_emb)
    results["seq_b1"] = {"cos": cs, "cos_min": min(cs),
                         "verdict": "EXACT" if min(cs) >= GATE else "FAIL"}
    # concurrent b1 (P6 pattern)
    comp, names = compile_m(core, "NPU", 1, f"wo_npu_conc_rep{REP}")
    feed_idx = make_feed(names, ids, mask, tt)
    reqs = [comp.create_infer_request() for _ in range(6)]
    for i, r in enumerate(reqs):
        r.start_async(feed_idx([i]))
    hs = []
    for r in reqs:
        r.wait()
        hs.append(np.asarray(list(r.results.values())[0]))
    hidden_conc = np.concatenate(hs, axis=0)
    del comp
    np.save(os.path.join(BASE, f"hidden_wo_npu_conc_rep{REP}.npy"), hidden_conc)
    emb_conc = pool(hidden_conc, mask)
    np.save(os.path.join(BASE, f"emb_wo_npu_conc_rep{REP}.npy"), emb_conc)
    cs = cos_rows(emb_conc, ref_emb)
    results["conc_b1"] = {"cos": cs, "cos_min": min(cs),
                          "verdict": "EXACT" if min(cs) >= GATE else "FAIL"}
    save()
    print(f"REP{REP} seq", results["seq_b1"]["cos_min"], "conc", results["conc_b1"]["cos_min"], flush=True)
    print(f"PROOF REP{REP} DONE", flush=True)

if __name__ == "__main__":
    main()
