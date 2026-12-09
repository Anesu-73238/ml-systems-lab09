import json, sys, time
from pathlib import Path
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import BaselineCNN, set_seed

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
WARMUP, REPS = 10, 100


def main():
    run = int(sys.argv[1])
    set_seed()
    model = BaselineCNN()
    model.load_state_dict(torch.load("models/baseline.pt"))
    model.eval()
    res = {}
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
            med = float(np.median(ts))
            res[b] = {"median_ms": round(med * 1000, 4), "throughput": round(b / med, 1)}
            print(b, res[b])
    Path("results").mkdir(exist_ok=True)
    Path(f"results/step3_run{run}.json").write_text(json.dumps(res, indent=2))

    files = sorted(f for f in glob.glob("results/step3_run*.json") if not f.endswith("run0.json"))
    if files:
        data = np.array([[json.load(open(f))[str(b)]["throughput"] for b in BATCHES] for f in files])
        mean, lo, hi = data.mean(0), data.min(0), data.max(0)
        plt.figure(figsize=(6, 4))
        plt.plot(BATCHES, mean, "o-")
        plt.fill_between(BATCHES, lo, hi, alpha=0.3)
        plt.xscale("log", base=2)
        plt.xlabel("batch size")
        plt.ylabel("throughput (samples/s)")
        plt.title(f"Throughput vs batch size ({len(files)} runs, band = min-max)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("results/step3_throughput.png", dpi=150)
        print("gain vs previous batch size:")
        for i in range(1, len(BATCHES)):
            print(BATCHES[i], f"{(mean[i] / mean[i - 1] - 1) * 100:+.0f}%")


if __name__ == "__main__":
    main()
