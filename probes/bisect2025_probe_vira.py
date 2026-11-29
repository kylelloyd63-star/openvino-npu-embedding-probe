"""Branch 2 probe — OpenVINO 2025.x version bisect.
Canonical MiniLM: FP32 b1/b2/b6 + quantized b1, NPU vs CPU of the same
graph, all under the 2025.x runtime in this venv. Writes results_bisect2025.json."""
import os, json
os.environ.setdefault("NPU_BYPASS_UMD_CACHE", "1")
import numpy as np

# --- configuration -------------------------------------------------------
# Lab paths are configurable via environment variables. On the originating
# machine BASE was D:\npu-quant-hunt and OUT was D:\npu-bisect-2025.
# BASE must contain chunks.json, tokenizer.json and the model graphs.
BASE = os.environ.get("NPU_PROBE_BASE", "npu-quant-hunt")
OUT = os.environ.get("NPU_BISECT_OUT", "npu-bisect-2025")
# -------------------------------------------------------------------------
SEQ = 256

def pool(hidden, mask):
    m64 = mask.astype(np.float64)
    p = (hidden.astype(np.float64) * m64[:, :, None]).sum(axis=1) / np.clip(m64.sum(axis=1, keepdims=True), 1e-9, None)
    return p / np.clip(np.linalg.norm(p, axis=1, keepdims=True), 1e-12, None)

def cos_rows(a, b):
    return [round(float(x), 4) for x in np.sum(a * b, axis=1)]

def main():
    import openvino as ov
    from tokenizers import Tokenizer
    res = {"probe": "version-bisect-2025", "openvino_version": ov.__version__}
    with open(os.path.join(BASE, "chunks.json"), encoding="utf-8") as f:
        texts = [c["text"] for c in json.load(f)["chunks"]]
    tok = Tokenizer.from_file(os.path.join(BASE, "tokenizer.json"))
    tok.enable_truncation(max_length=SEQ)
    tok.enable_padding(length=SEQ, pad_id=0, pad_token="[PAD]")
    encs = tok.encode_batch(texts)
    ids = np.array([e.ids for e in encs], dtype=np.int64)
    mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
    tt = np.array([e.type_ids for e in encs], dtype=np.int64)
    core = ov.Core()
    res["devices"] = core.available_devices

    def compile_m(path, device, batch, tag):
        model = core.read_model(path)
        names = [i.get_any_name() for i in model.inputs]
        model.reshape({n: [batch, SEQ] for n in names})
        cfg = {}
        if device == "NPU":
            cd = os.path.join(OUT, "cache", tag); os.makedirs(cd, exist_ok=True)
            cfg = {"CACHE_DIR": cd}
        return core.compile_model(model, device, cfg), names

    def feed(names, idx):
        d = {}
        for n in names:
            if n == "input_ids": d[n] = ids[idx]
            elif n == "attention_mask": d[n] = mask[idx]
            elif n == "token_type_ids": d[n] = tt[idx]
        return d

    def run(comp, names, batch):
        if batch == 1:
            return np.concatenate([comp(feed(names, [i]))["last_hidden_state"] for i in range(6)], axis=0)
        return comp(feed(names, list(range(batch))))["last_hidden_state"]

    fp32 = os.path.join(BASE, "model", "minilm_fp32.onnx")
    quant = os.path.join(BASE, "model", "minilm_quant.onnx")
    comp, names = compile_m(fp32, "CPU", 6, "b25_fp32_cpu")
    ref = pool(run(comp, names, 6), mask); del comp
    comp, names = compile_m(quant, "CPU", 6, "b25_q_cpu")
    qref = pool(run(comp, names, 6), mask); del comp
    for tag, path, r, batches in (("fp32", fp32, ref, (1, 2, 6)), ("quant", quant, qref, (1,))):
        for b in batches:
            try:
                comp, names = compile_m(path, "NPU", b, f"b25_{tag}{b}")
                e = pool(run(comp, names, b), mask[:b]); del comp
                cs = cos_rows(e, r[:b])
                res[f"{tag}_npu_b{b}"] = {"cos": cs, "cos_min": min(cs)}
            except Exception as ex:
                res[f"{tag}_npu_b{b}"] = {"error": f"{type(ex).__name__}: {ex}"}
            print(tag, b, res[f"{tag}_npu_b{b}"].get("cos_min", res[f"{tag}_npu_b{b}"].get("error")), flush=True)
    with open(os.path.join(OUT, "results_bisect2025.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("BISECT2025 DONE", flush=True)

if __name__ == "__main__":
    main()
