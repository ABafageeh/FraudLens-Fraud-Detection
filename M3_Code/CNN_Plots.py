
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score

ROOT = Path("M3_Results")
OUT = ROOT / "CNN_Plots"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "CNN_Summary.csv").set_index("run")

baseline = "CNN_Baseline_Seed42"
improved = "CNN_Ablation_NoDilation_BCE_Seed42"

epoch_runs = [
    baseline,
    "CNN_20Epochs_Seed42",
    "CNN_30Epochs_Seed42",
    "CNN_40Epochs_Seed42"
]

baseline_runs = [
    baseline,
    "CNN_10Epochs_Seed123",
    "CNN_10Epochs_Seed2026"
]

improved_runs = [
    improved,
    "CNN_Improved_Seed123",
    "CNN_Improved_Seed2026"
]


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", name)


def load_result(run):
    return json.loads(
        (ROOT / run / "results.json").read_text()
    )


# 1. Epoch comparison

plt.figure(figsize=(8, 5))

epochs = [10, 20, 30, 40]

plt.plot(
    epochs,
    df.loc[epoch_runs, "validation_auprc"],
    marker="o",
    label="Validation AUPRC"
)

plt.plot(
    epochs,
    df.loc[epoch_runs, "auprc"],
    marker="s",
    label="Test AUPRC"
)

plt.xlabel("Epochs")
plt.ylabel("AUPRC (Average Precision)")
plt.title("CNN Epoch Comparison")
plt.xticks(epochs)
plt.legend()
plt.grid(alpha=0.3)

save("01_Epoch_Comparison.png")


# 2. Training loss

plt.figure(figsize=(8, 5))

for run in epoch_runs:
    result = load_result(run)
    losses = result["losses"]

    plt.plot(
        range(1, len(losses) + 1),
        losses,
        label=f'{result["epochs"]} epochs'
    )

plt.xlabel("Epoch")
plt.ylabel("Focal Loss")
plt.title("CNN Training Loss")
plt.legend()
plt.grid(alpha=0.3)

save("02_Training_Loss.png")


# 3. Precision-recall curves

plt.figure(figsize=(8, 6))

for run, label in [
    (baseline, "Original CNN"),
    (improved, "Improved CNN")
]:
    with np.load(ROOT / run / "test_predictions.npz") as data:
        y = data["labels"]
        scores = data["scores"]

    precision, recall, _ = precision_recall_curve(y, scores)
    ap = average_precision_score(y, scores)

    plt.plot(
        recall,
        precision,
        label=f"{label} (AP = {ap:.4f})"
    )

plt.axhline(
    y.mean(),
    linestyle="--",
    label="Random baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("CNN Precision-Recall Curves (Seed 42)")
plt.xlim(0, 1)
plt.ylim(0, 1.02)
plt.legend()
plt.grid(alpha=0.3)

save("03_Precision_Recall.png")


# 4. Confusion matrices

for run, label, filename in [
    (baseline, "Original CNN", "04_Baseline_Confusion_Matrix.png"),
    (improved, "Improved CNN", "05_Improved_Confusion_Matrix.png")
]:
    result = load_result(run)
    cm = np.array(result["confusion_matrix"])

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()

    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=13,
                color="white" if cm[i, j] > cm.max() / 2 else "black"
            )

    plt.xticks([0, 1], ["Legitimate", "Fraud"])
    plt.yticks([0, 1], ["Legitimate", "Fraud"])
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title(f"{label} Confusion Matrix")

    save(filename)


# 5. Ablation comparison

ablation_runs = [
    baseline,
    "CNN_Abation_BCE_Seed42",
    "CNN_Ablation_NoDilation_Seed42",
    improved
]

ablation_runs[1] = "CNN_Ablation_BCE_Seed42"

labels = [
    "Original",
    "BCE",
    "No Dilation",
    "BCE + No Dilation"
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10, 5))

plt.bar(
    x - width / 2,
    df.loc[ablation_runs, "validation_auprc"],
    width,
    label="Validation"
)

plt.bar(
    x + width / 2,
    df.loc[ablation_runs, "auprc"],
    width,
    label="Test"
)

plt.xticks(x, labels)
plt.ylabel("AUPRC (Average Precision)")
plt.title("CNN Ablation Study (Seed 42)")
plt.legend()
plt.grid(axis="y", alpha=0.3)

save("06_Ablation_Comparison.png")


# 6. Three-seed performance comparison

metrics = [
    "auprc",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

metric_labels = [
    "AUPRC",
    "Precision",
    "Recall",
    "F1",
    "ROC-AUC"
]

base = df.loc[baseline_runs, metrics]
imp = df.loc[improved_runs, metrics]

x = np.arange(len(metrics))

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    base.mean(),
    width,
    yerr=base.std(),
    capsize=4,
    label="Original CNN"
)

plt.bar(
    x + width / 2,
    imp.mean(),
    width,
    yerr=imp.std(),
    capsize=4,
    label="Improved CNN"
)

plt.xticks(x, metric_labels)
plt.ylabel("Score")
plt.title("CNN Performance Across Three Seeds (Mean +/- SD)")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)

save("07_Three_Seed_Comparison.png")


# 7. Training time comparison

plt.figure(figsize=(7, 5))

plt.bar(
    ["Original CNN", "Improved CNN"],
    [
        df.loc[baseline_runs, "training_seconds"].mean(),
        df.loc[improved_runs, "training_seconds"].mean()
    ],
    yerr=[
        df.loc[baseline_runs, "training_seconds"].std(),
        df.loc[improved_runs, "training_seconds"].std()
    ],
    capsize=5
)

plt.ylabel("Training Time (seconds)")
plt.title("CNN Training Time Comparison")
plt.grid(axis="y", alpha=0.3)

save("08_Training_Time.png")

print("\nCNN plots completed successfully.")
print("Results saved to:", OUT)
