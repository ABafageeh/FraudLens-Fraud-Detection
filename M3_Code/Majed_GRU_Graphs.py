import json
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc

root = Path("M3_Results")
out = root / "GRU_Graphs"
out.mkdir(exist_ok=True)

experiments = {
    "Baseline": "GRU_Baseline_Seed42",
    "20 Epochs": "GRU_20Epochs_Seed42",
    "30 Epochs": "GRU_30Epochs_Seed42",
    "40 Epochs": "GRU_40Epochs_Seed42",
    "BCE": "GRU_Ablation_BCE_Seed42",
    "Masked Attention": "GRU_Ablation_MaskedAttention_Seed42",
    "BCE + Masked Attention": "GRU_Ablation_MaskedAttention_BCE_Seed42",
    "Seed 123": "GRU_Improved_Seed123",
    "Seed 2026": "GRU_Improved_Seed2026"
}

results = {}

for name, folder in experiments.items():
    with open(root / folder / "results.json") as f:
        results[name] = json.load(f)

def save(name):
    plt.tight_layout()
    plt.savefig(out / name, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", name)

# 1. Training loss
plt.figure(figsize=(9, 5))

for name in ["20 Epochs", "30 Epochs", "40 Epochs"]:
    losses = results[name]["losses"]
    plt.plot(range(1, len(losses) + 1), losses, label=name)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("GRU Training Loss")
plt.legend()
plt.grid(alpha=0.3)
save("GRU_Training_Loss.png")

# 2. Precision-recall curves
plt.figure(figsize=(8, 6))

for name in [
    "Baseline", "20 Epochs", "30 Epochs",
    "40 Epochs", "BCE", "Masked Attention",
    "BCE + Masked Attention"
]:
    data = np.load(
        root / experiments[name] / "test_predictions.npz"
    )
    plt.plot(
        data["recall"],
        data["precision"],
        label=f"{name} ({results[name]['auprc']:.4f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("GRU Precision-Recall Curves")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
save("GRU_PR_Curves.png")

# 3. Epoch comparison
names = ["20 Epochs", "30 Epochs", "40 Epochs"]

plt.figure(figsize=(7, 5))
values = [results[n]["auprc"] for n in names]
bars = plt.bar(names, values)
plt.bar_label(bars, fmt="%.4f")
plt.ylabel("Test AUPRC")
plt.title("GRU Epoch Comparison")
plt.ylim(0, max(values) * 1.2)
save("GRU_Epoch_Comparison.png")

# 4. Ablation study
names = [
    "20 Epochs", "BCE",
    "Masked Attention", "BCE + Masked Attention"
]

plt.figure(figsize=(10, 5))
values = [results[n]["auprc"] for n in names]
bars = plt.bar(names, values)
plt.bar_label(bars, fmt="%.4f")
plt.ylabel("Test AUPRC")
plt.title("GRU Ablation Study")
plt.ylim(0, max(values) * 1.2)
plt.xticks(rotation=15)
save("GRU_Ablation_Study.png")

# 5. Multi-seed stability
names = [
    "BCE + Masked Attention",
    "Seed 123", "Seed 2026"
]

values = [results[n]["auprc"] for n in names]

plt.figure(figsize=(7, 5))
bars = plt.bar(["42", "123", "2026"], values)
plt.bar_label(bars, fmt="%.4f")
plt.axhline(
    np.mean(values),
    linestyle="--",
    label=f"Mean: {np.mean(values):.4f}"
)
plt.xlabel("Random Seed")
plt.ylabel("Test AUPRC")
plt.title("GRU Multi-Seed Stability")
plt.ylim(0, max(values) * 1.2)
plt.legend()
save("GRU_Seed_Stability.png")

# 6. Confusion matrix
best = "BCE + Masked Attention"
cm = np.array(results[best]["confusion_matrix"])

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.colorbar()

for i in range(2):
    for j in range(2):
        plt.text(
            j, i, f"{cm[i, j]:,}",
            ha="center", va="center",
            color="white" if cm[i, j] > cm.max()/2 else "black"
        )

plt.xticks([0, 1], ["Legitimate", "Fraud"])
plt.yticks([0, 1], ["Legitimate", "Fraud"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("GRU Confusion Matrix - Seed 42")
save("GRU_Confusion_Matrix.png")

# 7. ROC curve
data = np.load(
    root / experiments[best] / "test_predictions.npz"
)

fpr, tpr, _ = roc_curve(data["labels"], data["scores"])

plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, label=f"ROC-AUC: {auc(fpr, tpr):.4f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("GRU ROC Curve - Seed 42")
plt.legend()
plt.grid(alpha=0.3)
save("GRU_ROC_Curve.png")

# 8. Inference latency
with open(root / experiments[best] / "latency.json") as f:
    latency = json.load(f)

plt.figure(figsize=(7, 5))
values = [
    latency["cpu"]["mean_ms"],
    latency["cuda"]["mean_ms"]
]
bars = plt.bar(["CPU", "GPU"], values)
plt.bar_label(bars, fmt="%.4f")
plt.ylabel("Mean Latency (ms)")
plt.title("GRU Single-Transaction Inference Latency")
plt.ylim(0, max(values) * 1.2)
save("GRU_Inference_Latency.png")

print("\nMulti-seed AUPRC:")
print("Mean:", np.mean([
    results[n]["auprc"] for n in names
]))
print("Sample SD:", np.std([
    results[n]["auprc"] for n in names
], ddof=1))

print("\nAll 8 graphs generated successfully.")