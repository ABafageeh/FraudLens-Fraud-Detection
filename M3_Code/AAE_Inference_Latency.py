import json
import time
import platform
import torch
import numpy as np
from pathlib import Path
from Mohammed_AAE_M3 import AdversarialAE

torch.set_num_threads(2)
torch.manual_seed(42)

folder = Path("M3_Results/AAE_M3_20Epochs_Seed42")

weights = torch.load(
    folder / "model.pt",
    map_location="cpu",
    weights_only=True
)

results = []

for device in ["cpu", "cuda"]:
    if device == "cuda" and not torch.cuda.is_available():
        continue

    model = AdversarialAE(19, hidden=48, latent=12)
    model.load_state_dict(weights)
    model = model.to(device).eval()

    for batch_size in [1, 256, 1024]:
        x = torch.randn(batch_size, 19).to(device)
        timings = []

        with torch.inference_mode():
            for _ in range(100):
                scores = ((model(x) - x) ** 2).mean(dim=1)

            if device == "cuda":
                torch.cuda.synchronize()

            for _ in range(1000):
                start = time.perf_counter()

                scores = ((model(x) - x) ** 2).mean(dim=1)

                if device == "cuda":
                    torch.cuda.synchronize()

                timings.append(
                    (time.perf_counter() - start) * 1000
                )

        mean_ms = float(np.mean(timings))

        result = {
            "device": device,
            "hardware": (
                torch.cuda.get_device_name(0)
                if device == "cuda"
                else platform.processor()
            ),
            "batch_size": batch_size,
            "mean_batch_latency_ms": mean_ms,
            "median_latency_ms": float(np.median(timings)),
            "p95_latency_ms": float(np.percentile(timings, 95)),
            "ms_per_transaction": mean_ms / batch_size,
            "transactions_per_second": batch_size * 1000 / mean_ms
        }

        results.append(result)
        print(json.dumps(result, indent=2))

with open(folder / "inference_latency.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nBenchmark completed successfully.")