import json, time
from pathlib import Path

import torch
from codecarbon import OfflineEmissionsTracker

from common import BaselineCNN, fit, make_loaders, set_seed

EPOCHS = 3
INF_SECONDS = 60


def tracker(name):
    return OfflineEmissionsTracker(
        country_iso_code="POL", project_name=name, output_dir="results",
        output_file=f"step6_{name}.csv", measure_power_secs=1, log_level="error")


def main():
    Path("results").mkdir(exist_ok=True)
    set_seed()
    train, val, test = make_loaders(num_workers=0)
    model = BaselineCNN()

    t = tracker("training")
    t.start()
    t0 = time.perf_counter()
    fit(model, train, val, EPOCHS, tag="train ")
    co2_train = t.stop()
    dur_train = time.perf_counter() - t0
    e_train = t.final_emissions_data.energy_consumed

    model = BaselineCNN()
    model.load_state_dict(torch.load("models/baseline.pt"))
    model.eval()
    x = torch.randn(1, 1, 28, 28)
    n = 0
    t = tracker("inference")
    t.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        while time.perf_counter() - t0 < INF_SECONDS:
            model(x)
            n += 1
    co2_inf = t.stop()
    dur_inf = time.perf_counter() - t0
    e_inf = t.final_emissions_data.energy_consumed

    out = {
        "training": {"epochs": EPOCHS, "seconds": round(dur_train, 1),
                     "energy_kWh": e_train, "co2_kg": co2_train},
        "inference": {"inferences": n, "seconds": round(dur_inf, 1),
                      "energy_kWh": e_inf, "co2_kg": co2_inf,
                      "energy_Wh_per_1000": e_inf * 1000 / n * 1000,
                      "co2_g_per_1000": co2_inf * 1000 / n * 1000},
    }
    Path("results/step6.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
