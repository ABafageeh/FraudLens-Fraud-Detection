import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("M3_Results/AAE_M3_20Epochs_Seed42")

with open(folder / "results.json") as f:
    results = json.load(f)

test = np.load(folder / "test_predictions.npz")
risk = pd.read_csv(folder / "risk_scoring.csv")

# 1. Training loss
plt.figure(figsize=(7, 5))
plt.plot(range(1, len(results["losses"]) + 1),
         results["losses"], marker="o")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("AAE Training Loss")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / "training_loss.png", dpi=300)
plt.close()

# 2. Precision-recall curve
plt.figure(figsize=(7, 5))
plt.plot(test["recall"], test["precision"],
         label=f'AP = {results["auprc"]:.4f}')
plt.axhline(test["labels"].mean(), linestyle="--",
            color="gray", label="Random baseline")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("AAE Precision-Recall Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(folder / "pr_curve.png", dpi=300)
plt.close()

# 3. Confusion matrix
cm = np.array(results["confusion_matrix"])

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.colorbar()

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i, j]),
                 ha="center", va="center",
                 color="white" if cm[i, j] > cm.max()/2 else "black")

plt.xticks([0, 1], ["Legitimate", "Fraud"])
plt.yticks([0, 1], ["Legitimate", "Fraud"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("AAE Confusion Matrix")
plt.tight_layout()
plt.savefig(folder / "confusion_matrix.png", dpi=300)
plt.close()

# 4. Risk-level fraud rates
plt.figure(figsize=(7, 5))

bars = plt.bar(
    risk["Risk Level"],
    risk["Fraud Rate (%)"],
    color=["green", "gold", "orange", "red"]
)

for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2,
             h + 0.2, f"{h:.2f}%", ha="center")

plt.ylabel("Fraud Rate (%)")
plt.title("AAE Fraud Rate by Risk Level")
plt.ylim(0, max(risk["Fraud Rate (%)"]) * 1.2)
plt.tight_layout()
plt.savefig(folder / "risk_levels.png", dpi=300)
plt.close()

print("All four graphs saved successfully.")