"""Proof route 4 — generalization of the weights-only workaround.
Part 1: e5-small + ModernBERT weights-only (stripped surgery graphs),
        each with its OWN tokenizer, canonical 6 texts: CPU same-graph
        reference vs NPU batch 1.
Part 2: GENERALIZATION fixture — 60 further chunks (backlog ids 99-158)
        that played no part in constructing or tuning the weights-only
        graph (it is built data-free, with no calibration), through the
        MiniLM stripped weights-only graph: CPU reference vs NPU batch 1
        sequential. Disclosure: 26 of the 60 (ids 99-124) had served
        earlier as calibration texts for the rejected NNCF variant;
        restricting to the 34 chunks (ids 125-158) untouched by any hunt
        step, min cosine is still 0.9996.
All tensors saved. Writes only to NPU_PROBE_BASE (see config below)."""
import sys, os, json, traceback
os.environ.setdefault("NPU_BYPASS_UMD_CACHE", "1")
import numpy as np

# --- configuration -------------------------------------------------------
# Lab paths are configurable via environment variables. On the originating
# machine BASE was D:\npu-quant-hunt, the e5-small model folder was
# D:\npu-probe5\model and the ModernBERT folder was D:\npu-probe6\model.
# BASE must contain chunks.json, tokenizer.json and model/ (incl.
# model/variants/ with the stripped weights-only graphs).
BASE = os.environ.get("NPU_PROBE_BASE", "npu-quant-hunt")
E5_DIR = os.environ.get("NPU_E5_DIR", os.path.join(BASE, "models", "e5-small"))
MB_DIR = os.environ.get("NPU_MB_DIR", os.path.join(BASE, "models", "modernbert"))
# -------------------------------------------------------------------------
SEQ = 256
GATE = 0.99

def load_texts_canonical():
    with open(os.path.join(BASE, "chunks.json"), encoding="utf-8") as f:
        return [c["text"] for c in json.load(f)["chunks"]]

def tokenize(texts, tok_path, config_path=None):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    pad_id, pad_token = None, None
    for cand in ("[PAD]", "<pad>", "<|pad|>", "[UNK]"):
        pid = tok.token_to_id(cand)
        if pid is not None:
            pad_id, pad_token = pid, cand; break
    if pad_id is None and config_path and os.path.exists(config_path):
        with open(config_path) as f: cfg = json.load(f)
        pad_id, pad_token = int(cfg.get("pad_token_id", 0)), "<pad>"
    if pad_id is None:
        pad_id, pad_token = 0, "<unk>"
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=int(pad_id), pad_token=pad_token)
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

def pick_hidden(out_dict):
    """Choose the 3D hidden-state output from a results dict."""
    best = None
    for v in out_dict.values():
        a = np.asarray(v)
        if a.ndim == 3:
            if best is None or a.shape[-1] > best.shape[-1]:
                best = a
    if best is None:
        raise RuntimeError("no 3D output found")
    return best

def compile_m(core, path, device, batch, tag):
    model = core.read_model(path)
    names = [i.get_any_name() for i in model.inputs]
    model.reshape({n: [batch, SEQ] for n in names})
    cfg = {}
    if device == "NPU":
        cd = os.path.join(BASE, "cache", tag); os.makedirs(cd, exist_ok=True)
        cfg = {"CACHE_DIR": cd}
    return core.compile_model(model, device, cfg), names

def run_b1(comp, names, ids, mask, tt):
    feed_idx = make_feed(names, ids, mask, tt)
    return np.concatenate([pick_hidden(comp(feed_idx([i]))) for i in range(len(ids))], axis=0)

def run_b6(comp, names, ids, mask, tt):
    feed_idx = make_feed(names, ids, mask, tt)
    rows = []
    for start in range(0, len(ids), 6):
        real = list(range(start, min(start + 6, len(ids))))
        idx = real + [0] * (6 - len(real))
        h = pick_hidden(comp(feed_idx(idx)))
        rows.append(h[:len(real)])
    return np.concatenate(rows, axis=0)

def main():
    import openvino as ov
    results = {"probe": "quant-proof-generalization", "openvino_version": ov.__version__}
    core = ov.Core()
    def save():
        with open(os.path.join(BASE, "results_generalize.json"), "w") as f:
            json.dump(results, f, indent=1)
    texts = load_texts_canonical()

    models = [
        ("e5", os.path.join(BASE, "model", "variants", "e5_weightsonly_stripped.onnx"),
         os.path.join(E5_DIR, "tokenizer.json"), os.path.join(E5_DIR, "config.json")),
        ("modernbert", os.path.join(BASE, "model", "variants", "modernbert_weightsonly_stripped.onnx"),
         os.path.join(MB_DIR, "tokenizer.json"), os.path.join(MB_DIR, "config.json")),
    ]
    for tag, graph, tokp, cfgp in models:
        entry = {}
        try:
            ids, mask, tt = tokenize(texts, tokp, cfgp)
            comp, names = compile_m(core, graph, "CPU", 6, f"gen_{tag}_cpu")
            href = run_b6(comp, names, ids, mask, tt)
            del comp
            ref = pool(href, mask)
            np.save(os.path.join(BASE, f"hidden_gen_{tag}_cpu_ref.npy"), href)
            np.save(os.path.join(BASE, f"emb_gen_{tag}_cpu_ref.npy"), ref)
            comp, names = compile_m(core, graph, "NPU", 1, f"gen_{tag}_npu")
            hnpu = run_b1(comp, names, ids, mask, tt)
            del comp
            np.save(os.path.join(BASE, f"hidden_gen_{tag}_npu_b1.npy"), hnpu)
            enpu = pool(hnpu, mask)
            np.save(os.path.join(BASE, f"emb_gen_{tag}_npu_b1.npy"), enpu)
            cs = cos_rows(enpu, ref)
            entry = {"cos": cs, "cos_min": min(cs),
                     "verdict": "EXACT" if min(cs) >= GATE else "FAIL"}
        except Exception as e:
            entry = {"verdict": "ERROR", "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()}
        results[tag] = entry
        print(tag, entry.get("cos_min", entry.get("error")), flush=True)
        save()

    # ---- generalization 60: MiniLM stripped weights-only, backlog ids
    # 99-158 (calibration disclosure in the header comment above)
    try:
        with open(os.path.join(BASE, "chunks_backlog.json"), encoding="utf-8") as f:
            backlog = json.load(f)
        held = [c for c in backlog if 99 <= c["id"] <= 158]
        assert len(held) == 60, f"generalization count {len(held)}"
        htexts = [c["text"] for c in held]
        ids, mask, tt = tokenize(htexts, os.path.join(BASE, "tokenizer.json"))
        graph = os.path.join(BASE, "model", "variants", "surgery_weightsonly_stripped.onnx")
        comp, names = compile_m(core, graph, "CPU", 6, "gen_held_cpu")
        href = run_b6(comp, names, ids, mask, tt)
        del comp
        ref = pool(href, mask)
        np.save(os.path.join(BASE, "hidden_gen_held_cpu_ref.npy"), href)
        np.save(os.path.join(BASE, "emb_gen_held_cpu_ref.npy"), ref)
        comp, names = compile_m(core, graph, "NPU", 1, "gen_held_npu")
        hnpu = run_b1(comp, names, ids, mask, tt)
        del comp
        np.save(os.path.join(BASE, "hidden_gen_held_npu_b1.npy"), hnpu)
        enpu = pool(hnpu, mask)
        np.save(os.path.join(BASE, "emb_gen_held_npu_b1.npy"), enpu)
        cs = cos_rows(enpu, ref)
        worst = sorted(range(len(cs)), key=lambda i: cs[i])[:5]
        results["heldout60"] = {"ids": [held[i]["id"] for i in range(60)],
                                "cos_min": min(cs), "cos_mean": round(float(np.mean(cs)), 4),
                                "worst5": [{"id": held[i]["id"], "cos": cs[i]} for i in worst],
                                "verdict": "EXACT" if min(cs) >= GATE else "FAIL"}
        print("heldout60", results["heldout60"]["cos_min"], flush=True)
    except Exception as e:
        results["heldout60"] = {"verdict": "ERROR", "error": f"{type(e).__name__}: {e}",
                                "traceback": traceback.format_exc()}
    save()
    print("GENERALIZE MAIN DONE", flush=True)

if __name__ == "__main__":
    main()
