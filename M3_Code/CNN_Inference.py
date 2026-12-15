
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self, d, dilation=True):
        super().__init__()

        rate = 2 if dilation else 1

        self.net = nn.Sequential(
            nn.Conv1d(d, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(
                32, 32, 3,
                padding=rate,
                dilation=rate
            ),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )

        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        return self.fc(
            self.net(x.transpose(1, 2)).squeeze(-1)
        ).flatten()


def benchmark(folder, dilation, device):
    folder = Path(folder)

    weights = torch.load(
        folder / 'model.pt',
        map_location=device,
        weights_only=True
    )

    d = weights['net.0.weight'].shape[1]

    model = CNN(d, dilation).to(device)
    model.load_state_dict(weights)
    model.eval()

    x = torch.randn(1, 6, d, device=device)

    times = []

    with torch.inference_mode():

        for _ in range(100):
            torch.sigmoid(model(x))

        if device.type == 'cuda':
            torch.cuda.synchronize()

        for _ in range(1000):

            if device.type == 'cuda':
                torch.cuda.synchronize()

            start = time.perf_counter()

            torch.sigmoid(model(x))

            if device.type == 'cuda':
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000)

    result = {
        'model': folder.name,
        'device': str(device),
        'dilation': dilation,
        'parameters': sum(
            p.numel() for p in model.parameters()
        ),
        'input_features': d,
        'window_size': 6,
        'batch_size': 1,
        'warmup_runs': 100,
        'measured_runs': 1000,
        'mean_latency_ms': float(np.mean(times)),
        'median_latency_ms': float(np.median(times)),
        'std_latency_ms': float(np.std(times)),
        'p95_latency_ms': float(np.percentile(times, 95)),
        'p99_latency_ms': float(np.percentile(times, 99)),
        'min_latency_ms': float(np.min(times)),
        'max_latency_ms': float(np.max(times))
    }

    print(json.dumps(result, indent=2), flush=True)

    return result


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)

    devices = [torch.device('cpu')]

    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    models = [
        ('CNN_Baseline_Seed42', True),
        ('CNN_Ablation_NoDilation_BCE_Seed42', False),
        ('CNN_Improved_Seed123', False),
        ('CNN_Improved_Seed2026', False)
    ]

    results = []

    for name, dilation in models:
        for device in devices:
            result = benchmark(
                Path('M3_Results') / name,
                dilation,
                device
            )

            results.append(result)

    out = Path('M3_Results/CNN_Inference')
    out.mkdir(parents=True, exist_ok=True)

    with open(out / 'inference_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print('\nCNN inference benchmark completed.')
    print('Results saved to:', out)


if __name__ == '__main__':
    main()
