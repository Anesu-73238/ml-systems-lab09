import json, os, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SIZES = [128, 256, 512, 1024, 2048]
N_ADD = 2 ** 25


def bench(fn, warm, reps):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    peak_gf = float(sys.argv[1]) if len(sys.argv) > 1 else None
    peak_bw = float(sys.argv[2]) if len(sys.argv) > 2 else None
    torch.manual_seed(42)
    torch.set_num_threads(os.cpu_count())
    res = {"threads": torch.get_num_threads(), "matmul": [], "add": {}}

    for n in SIZES:
        a, b = torch.randn(n, n), torch.randn(n, n)
        t = bench(lambda: torch.matmul(a, b), 5, 50 if n <= 512 else 20)
        gf = 2 * n ** 3 / t / 1e9
        res["matmul"].append({"n": n, "ms": round(t * 1000, 4), "gflops": round(gf, 1),
                              "intensity": round(n / 6, 2)})
        print("matmul", n, round(t * 1000, 3), "ms", round(gf, 1), "GFLOP/s")

    a, b, c = torch.randn(N_ADD), torch.randn(N_ADD), torch.empty(N_ADD)
    t = bench(lambda: torch.add(a, b, out=c), 3, 30)
    bw = 3 * 4 * N_ADD / t / 1e9
    gf_add = N_ADD / t / 1e9
    res["add"] = {"N": N_ADD, "ms": round(t * 1000, 3), "GBps": round(bw, 1),
                  "gflops": round(gf_add, 2), "intensity": round(1 / 12, 3)}
    print("add", round(t * 1000, 3), "ms", round(bw, 1), "GB/s", round(gf_add, 2), "GFLOP/s")

    Path("results").mkdir(exist_ok=True)
    Path("results/step5.json").write_text(json.dumps(res, indent=2))

    plt.figure(figsize=(7, 5))
    xs = [m["intensity"] for m in res["matmul"]]
    ys = [m["gflops"] for m in res["matmul"]]
    plt.loglog(xs, ys, "o", label="matmul n=128..2048")
    for m in res["matmul"]:
        plt.annotate(str(m["n"]), (m["intensity"], m["gflops"]), textcoords="offset points", xytext=(4, 4))
    plt.loglog([res["add"]["intensity"]], [gf_add], "s", label="element-wise add")
    if peak_gf and peak_bw:
        x = np.logspace(-2, 3, 200)
        plt.loglog(x, np.minimum(peak_gf, peak_bw * x), "k--", label="published roofline")
        print("ridge point (FLOP/byte):", round(peak_gf / peak_bw, 2))
    plt.xlabel("arithmetic intensity (FLOP/byte)")
    plt.ylabel("achieved GFLOP/s")
    plt.title("Roofline-style experiment")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("results/step5_roofline.png", dpi=150)


if __name__ == "__main__":
    main()
