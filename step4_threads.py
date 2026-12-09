import glob, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import BaselineCNN, set_seed

BATCHES = (1, 64)
WARMUP, REPS = 10, 100


def run(t, rep):
    torch.set_num_threads(t)
    set_seed()
    model = BaselineCNN()
    model.load_state_dict(torch.load("models/baseline.pt"))
    model.eval()
    out = {}
    with torch.no_grad():
        for b in BATCHES:
            x = torch.randn(b, 1, 28, 28)
            for _ in range(WARMUP):
                model(x)
            ts = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(x)
                ts.append(time.perf_counter() - t0)
            out[str(b)] = float(np.median(ts)) * 1000
    Path("results").mkdir(exist_ok=True)
    Path(f"results/step4_t{t}_r{rep}.json").write_text(json.dumps(out))
    print(t, rep, {k: round(v, 3) for k, v in out.items()})


def plot():
    data = defaultdict(lambda: defaultdict(list))
    for f in glob.glob("results/step4_t*_r*.json"):
        t = int(Path(f).stem.split("_")[1][1:])
        for b, v in json.load(open(f)).items():
            data[b][t].append(v)
    plt.figure(figsize=(6, 4))
    ts = sorted(next(iter(data.values())).keys())
    for b in sorted(data, key=int):
        base = np.mean(data[b][1])
        sp = [base / np.mean(data[b][t]) for t in ts]
        plt.plot(ts, sp, "o-", label=f"batch {b}")
        print("batch", b, {t: round(s, 2) for t, s in zip(ts, sp)})
    plt.plot(ts, ts, "k--", label="ideal linear")
    plt.xscale("log", base=2)
    plt.yscale("log", base=2)
    plt.xticks(ts, ts)
    plt.xlabel("CPU threads")
    plt.ylabel("speedup vs 1 thread")
    plt.title("Thread scaling")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/step4_speedup.png", dpi=150)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        plot()
