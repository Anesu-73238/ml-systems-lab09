import json, os, platform, sys, time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import BaselineCNN, set_seed

WARMUP, REPS = 10, 100


def main():
    run = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    set_seed()
    model = BaselineCNN()
    model.load_state_dict(torch.load("models/baseline.pt"))
    model.eval()
    x = torch.randn(1, 1, 28, 28)

    warm, ts = [], []
    with torch.no_grad():
        for _ in range(WARMUP):
            t0 = time.perf_counter()
            model(x)
            warm.append((time.perf_counter() - t0) * 1000)
        for _ in range(REPS):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000)

    p50, p95, p99 = np.percentile(ts, [50, 95, 99])
    out = {
        "run": run, "p50_ms": round(p50, 4), "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4), "mean_ms": round(float(np.mean(ts)), 4),
        "first_call_ms": round(warm[0], 4),
        "throughput_per_s": round(1000 / float(np.mean(ts)), 1),
        "warmup_ms": [round(w, 4) for w in warm],
        "env": {"cpu": platform.processor(), "logical_cores": os.cpu_count(),
                "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
                "python": platform.python_version(), "os": platform.platform()},
    }
    Path("results").mkdir(exist_ok=True)
    Path(f"results/step2_run{run}.json").write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(ts, bins=30)
    for v, n in [(p50, "p50"), (p95, "p95"), (p99, "p99")]:
        ax[0].axvline(v, color="r", ls="--")
        ax[0].text(v, ax[0].get_ylim()[1] * 0.9, n, rotation=90)
    ax[0].set(xlabel="latency (ms)", ylabel="count", title=f"Batch-1 latency, {REPS} runs")
    ax[1].plot(range(1, WARMUP + 1), warm, "o-")
    ax[1].set(xlabel="warm-up call #", ylabel="latency (ms)", title="Cold start")
    fig.tight_layout()
    fig.savefig(f"results/step2_run{run}.png", dpi=150)
    print(out["p50_ms"], out["p95_ms"], out["p99_ms"], "first call:", out["first_call_ms"])


if __name__ == "__main__":
    main()
