"""Generic layer walk: run a multiout graph on CPU + NPU for chunk 0,
compare every exposed tensor (real-token mean cos), find the first
divergent tensor and its producer op; save all tensors (.npz per device).
Usage: quant_walk2.py <tag> <multiout.onnx> <list.json> <tokenizer> [config]
Runs under the lab venv."""
import sys, os, json, traceback
os.environ.setdefault("NPU_BYPASS_UMD_CACHE", "1")
import numpy as np

# --- configuration -------------------------------------------------------
# Lab paths are configurable via environment variables. On the originating
# machine BASE was D:\npu-quant-hunt; it must contain chunks.json,
# tokenizer.json and the model graphs.
BASE = os.environ.get("NPU_PROBE_BASE", "npu-quant-hunt")
# -------------------------------------------------------------------------
SEQ = 256
TAG, MODEL, LISTF, TOKP = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
CFGP = sys.argv[5] if len(sys.argv) > 5 else None

def main():
    import openvino as ov
    from tokenizers import Tokenizer
    with open(os.path.join(BASE, "chunks.json"), encoding="utf-8") as f:
        texts = [c["text"] for c in json.load(f)["chunks"]]
    tok = Tokenizer.from_file(TOKP)
    pad_id = None
    for cand in ("[PAD]", "<pad>", "<|pad|>", "[UNK]"):
        pid = tok.token_to_id(cand)
        if pid is not None:
            pad_id = pid; break
    if pad_id is None and CFGP and os.path.exists(CFGP):
        with open(CFGP) as f: pad_id = int(json.load(f).get("pad_token_id", 0))
    if pad_id is None: pad_id = 0
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=int(pad_id), pad_token="[PAD]")
    enc = tok.encode(texts[0])
    ids = np.array([enc.ids], dtype=np.int64)
    mask = np.array([enc.attention_mask], dtype=np.int64)
    tt = np.array([enc.type_ids], dtype=np.int64)
    ntok = int(mask.sum())

    with open(LISTF) as f:
        lj = json.load(f)
    names = lj["tensors"]
    prod = {k: tuple(v) for k, v in lj["producers"].items()}

    core = ov.Core()
    outs = {}
    for device in ("CPU", "NPU"):
        model = core.read_model(MODEL)
        innames = [i.get_any_name() for i in model.inputs]
        model.reshape({n: [1, SEQ] for n in innames})
        cfg = {}
        if device == "NPU":
            cd = os.path.join(BASE, "cache", f"walk2_{TAG}"); os.makedirs(cd, exist_ok=True)
            cfg = {"CACHE_DIR": cd}
        comp = core.compile_model(model, device, cfg)
        feed = {}
        for n in innames:
            if n == "input_ids": feed[n] = ids
            elif n == "attention_mask": feed[n] = mask
            elif n == "token_type_ids": feed[n] = tt
        res = comp(feed)
        d = {}
        for k, v in res.items():
            nm = k.get_any_name() if hasattr(k, "get_any_name") else str(k)
            d[nm] = np.asarray(v)
        outs[device] = d
        np.savez_compressed(os.path.join(BASE, f"walk2_{TAG}_{device.lower()}.npz"), **d)
        del comp

    def tcos(a, b):
        if a.shape != b.shape or a.size == 0: return None
        if a.ndim >= 2 and a.shape[-2] == SEQ:
            af = a.reshape(-1, a.shape[-2], a.shape[-1])[:, :ntok].reshape(-1, a.shape[-1]).astype(np.float64)
            bf = b.reshape(-1, b.shape[-2], b.shape[-1])[:, :ntok].reshape(-1, b.shape[-1]).astype(np.float64)
            num = (af * bf).sum(-1)
            den = np.linalg.norm(af, axis=-1) * np.linalg.norm(bf, axis=-1)
            return float(np.mean(num / np.clip(den, 1e-12, None)))
        af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
        return float(np.dot(af, bf) / max(np.linalg.norm(af) * np.linalg.norm(bf), 1e-12))

    rows, first_bad = [], None
    for nm in names:
        a, b = outs["CPU"].get(nm), outs["NPU"].get(nm)
        if a is None or b is None: continue
        c = tcos(a, b)
        if c is None: continue
        rows.append({"tensor": nm, "producer": prod.get(nm, ("?", "?"))[0],
                     "node": prod.get(nm, ("?", "?"))[1], "cos": round(c, 4)})
        if c < 0.99 and first_bad is None:
            first_bad = rows[-1]
    result = {"tag": TAG, "walked": len(rows), "first_divergent": first_bad,
              "worst5": sorted(rows, key=lambda r: r["cos"])[:5],
              "rows": rows}
    with open(os.path.join(BASE, f"results_walk2_{TAG}.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(TAG, "walked", len(rows), "first_divergent:", first_bad)
    print("WALK2 DONE", flush=True)

if __name__ == "__main__":
    main()
