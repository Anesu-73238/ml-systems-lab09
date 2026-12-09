import json, sys, time
from pathlib import Path

import numpy as np
import torch

from common import BaselineCNN, set_seed

WARMUP, REPS = 10, 100
ONNX = "models/baseline.onnx"


def load():
    set_seed()
    m = BaselineCNN()
    m.load_state_dict(torch.load("models/baseline.pt"))
    return m.eval()


def export():
    m = load()
    x = torch.randn(1, 1, 28, 28)
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    try:
        torch.onnx.export(m, x, ONNX, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, x, ONNX, **kw)
    import onnxruntime as ort
    s = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = m(x).numpy()
    out = s.run(None, {"input": x.numpy()})[0]
    print("max abs diff vs PyTorch:", float(np.abs(ref - out).max()), "(lab limit 1e-4)")


def run(rt, rep):
    x = torch.randn(1, 1, 28, 28)
    threads = torch.get_num_threads()
    if rt == "torch":
        m = load()
        def f():
            with torch.no_grad():
                m(x)
    else:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        s = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
        xn = x.numpy()
        def f():
            s.run(None, {"input": xn})
    first = None
    for i in range(WARMUP):
        t0 = time.perf_counter()
        f()
        if i == 0:
            first = (time.perf_counter() - t0) * 1000
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        f()
        ts.append((time.perf_counter() - t0) * 1000)
    p50, p95, p99 = np.percentile(ts, [50, 95, 99])
    r = {"rt": rt, "run": rep, "threads": threads, "p50": p50, "p95": p95, "p99": p99, "first": first}
    Path("results").mkdir(exist_ok=True)
    Path(f"results/step7_{rt}_r{rep}.json").write_text(json.dumps(r))
    print(rt, rep, "threads", threads, "p50 %.4f p95 %.4f p99 %.4f first %.2f" % (p50, p95, p99, first))


def report():
    d = {}
    for rt in ("torch", "ort"):
        v = [json.load(open(f"results/step7_{rt}_r{r}.json"))["p50"] for r in range(1, 6)]
        d[rt] = v
        print(rt, "p50 per run", [round(x, 4) for x in v],
              "mean %.4f  range %.4f  (%.1f%% of mean)" % (np.mean(v), max(v) - min(v), (max(v) - min(v)) / np.mean(v) * 100))
    diff = abs(np.mean(d["torch"]) - np.mean(d["ort"]))
    spread = max(max(d["torch"]) - min(d["torch"]), max(d["ort"]) - min(d["ort"]))
    faster = "ort" if np.mean(d["ort"]) < np.mean(d["torch"]) else "torch"
    print("difference of means: %.4f ms, larger run-to-run range: %.4f ms" % (diff, spread))
    print("faster:", faster, "| difference exceeds run-to-run variation:", diff > spread,
          "| speedup %.2fx" % (max(np.mean(d["torch"]), np.mean(d["ort"])) / min(np.mean(d["torch"]), np.mean(d["ort"]))))


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export()
    elif sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        report()
