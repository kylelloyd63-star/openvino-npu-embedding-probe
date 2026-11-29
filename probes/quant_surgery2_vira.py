"""Generalized weights-only surgery + strip + audit.
Usage: quant_surgery2.py <src.onnx> <dst.onnx> <report.json>
Per-tensor symmetric INT8 for every MatMul weight resolving to an
initializer (through Transpose chains); DequantizeLinear refeed;
activations untouched. Then strips dead initializers and audits that
zero MatMul weights resolve to FP32 initializers."""
import sys, os, json, hashlib
import numpy as np
import onnx
from onnx import helper, numpy_helper

SRC, DST, REPORT = sys.argv[1], sys.argv[2], sys.argv[3]
m = onnx.load(SRC)
g = m.graph
inits = {i.name: i for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output: prod[o] = n

def resolve_weight(tname, depth=0):
    if tname in inits: return tname, []
    n = prod.get(tname)
    if n is not None and n.op_type == "Transpose" and depth < 3:
        r = resolve_weight(n.input[0], depth + 1)
        if r: return r[0], r[1] + [n]
    return None

new_nodes, report, processed = [], [], {}
existing = set(inits)
for n in g.node:
    if n.op_type != "MatMul" or len(n.input) < 2:
        new_nodes.append(n); continue
    r = resolve_weight(n.input[1])
    if not r:
        new_nodes.append(n); continue
    wname, transposes = r
    if wname in processed:
        if not transposes: n.input[1] = processed[wname]
        new_nodes.append(n); continue
    W = numpy_helper.to_array(inits[wname]).astype(np.float32)
    if W.ndim != 2:
        new_nodes.append(n); continue
    scale = float(np.abs(W).max() / 127.0) or 1.0
    Wq = np.round(W / scale).clip(-127, 127).astype(np.int8)
    qname, sname = wname + "__wo_int8", wname + "__wo_scale"
    if qname not in existing:
        g.initializer.append(numpy_helper.from_array(Wq, name=qname))
        g.initializer.append(numpy_helper.from_array(np.array(scale, dtype=np.float32), name=sname))
        existing.add(qname)
    dq_out = wname + "__wo_deq"
    processed[wname] = dq_out
    dq = helper.make_node("DequantizeLinear", [qname, sname], [dq_out], name=wname + "__wo_dq")
    if transposes: transposes[0].input[0] = dq_out
    else: n.input[1] = dq_out
    new_nodes.append(dq); new_nodes.append(n)
    report.append({"matmul": n.name, "weight": wname, "shape": list(W.shape)})
del g.node[:]; g.node.extend(new_nodes)

# strip dead initializers
used = set()
for n in g.node:
    for i in n.input: used.add(i)
kept = [i for i in g.initializer if i.name in used]
dropped = len(g.initializer) - len(kept)
del g.initializer[:]; g.initializer.extend(kept)
onnx.save(m, DST)

# audit
m2 = onnx.load(DST); g2 = m2.graph
inits2 = {i.name: i for i in g2.initializer}
prod2 = {}
for n in g2.node:
    for o in n.output: prod2[o] = n
def resolve2(tname, depth=0):
    if tname in inits2: return tname
    n = prod2.get(tname)
    if n is not None and n.op_type in ("Transpose", "DequantizeLinear") and depth < 4:
        return resolve2(n.input[0], depth + 1)
    return None
audit = {"int8": 0, "fp32": 0, "other": 0}
for n in g2.node:
    if n.op_type == "MatMul" and len(n.input) >= 2:
        w = resolve2(n.input[1])
        if w is None: audit["other"] += 1
        elif inits2[w].data_type == onnx.TensorProto.INT8: audit["int8"] += 1
        else: audit["fp32"] += 1
h = hashlib.sha256()
with open(DST, "rb") as f:
    for blk in iter(lambda: f.read(1 << 20), b""): h.update(blk)
info = {"src": SRC, "dst": DST, "bytes": os.path.getsize(DST), "sha256": h.hexdigest(),
        "matmuls_quantized": len(report), "dead_dropped": dropped, "matmul_audit": audit}
with open(REPORT, "w") as f: json.dump(info, f, indent=1)
print(json.dumps(info))
print("SURGERY2 DONE")
