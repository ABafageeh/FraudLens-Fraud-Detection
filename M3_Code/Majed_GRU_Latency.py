import json
import time
import numpy as np
import torch
from pathlib import Path
from Majed_GRU_M3 import AttentionGRU

torch.set_num_threads(2)

folder = Path("M3_Results/GRU_Ablation_MaskedAttention_BCE_Seed42")

with open(folder / "results.json") as f:
    config = json.load(f)

weights = torch.load(
    folder / "model.pt",
    map_location="cpu",
    weights_only=True
)

results = {}

for device in ["cpu", "cuda"]:

    if device == "cuda" and not torch.cuda.is_available():
        continue

    model = AttentionGRU(
        config["input_features"],
        hidden=config["hidden_size"],
        masked=config["masked_attention"]
    )

    model.load_state_dict(weights)
    model.to(device)
    model.eval()

    x = torch.randn(
        1,
        config["sequence_length"],
        config["input_features"],
        device=device
    )

    mask = torch.ones(
        1,
        config["sequence_length"],
        dtype=torch.bool,
        device=device
    )

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    times = []

    with torch.inference_mode():

        for _ in range(100):
            torch.sigmoid(model(x, mask))

        sync()

        for _ in range(1000):
            sync()
            start = time.perf_counter()

            torch.sigmoid(model(x, mask))

            sync()
            times.append(
                (time.perf_counter() - start) * 1000
            )

    results[device] = {
        "batch_size": 1,
        "warmup_runs": 100,
        "measured_runs": 1000,
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "std_ms": float(np.std(times)),
        "p95_ms": float(np.percentile(times, 95))
    }

print(json.dumps(results, indent=2))

with open(folder / "latency.json", "w") as f:
    json.dump(results, f, indent=2)

print("Latency results saved successfully.")