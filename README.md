# FraudLens — Fraud Detection

A university team project exploring deep-learning approaches to financial transaction fraud detection using the **IEEE-CIS Fraud Detection** dataset.

The project implements five model approaches, evaluates their predictions, and compares selected performance and inference measurements.

## Project overview

Fraud detection is an imbalanced classification problem: fraudulent transactions are much less common than legitimate transactions. For that reason, the project considers ranking and class-specific metrics, with **area under the precision–recall curve (AUPRC)** used as the main evaluation metric.

### Models

| Model | Approach | Project implementation |
|---|---|---|
| ANN | Artificial neural network with entity embeddings | Abdullah |
| 1D CNN | Convolutional neural network | Fahad |
| GRU | Gated recurrent unit with masked attention | Majed |
| AAE | Adversarial autoencoder | Mohammed |
| HGNN | Heterogeneous graph neural network | Abdulwadod |

The HGNN is a **paper-based implementation/benchmark**, not an exact reproduction of the original authors' implementation.

## Repository contents

```text
FraudLens-Fraud-Detection/
├── M3_Code/                       # Training, inference, scoring and comparison scripts
│   └── requirements.txt           # Python dependencies
├── M3_Results/                    # Saved models, predictions, metrics, tables and figures
├── FraudLens_Final_Report.docx    # Final project report
├── FraudLens_Final_Report.pdf     # Final project report (PDF)
├── FraudLens_Final_Presentation.pptx
└── README.md
```

## Dataset

The project uses the **IEEE-CIS Fraud Detection** dataset from Kaggle:

- [IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

The dataset is **not included** in this repository. Download it from Kaggle and place the original dataset ZIP in the project root. The scripts shown below use this filename:

```text
ieee-fraud-detection (1).zip
```

Do not commit the dataset or other private/raw data to the repository.

The experiments use 590,540 transactions with a chronological split:
- 70% training
- 15% validation
- 15% testing

## Environment setup

Run commands from the repository root.

The project dependency file is located at `M3_Code/requirements.txt`. The recorded environment used PyTorch 2.7.1 with CUDA 12.8 support.

Install the PyTorch CUDA build:

```bash
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining project dependencies:

```bash
pip install -r M3_Code/requirements.txt
```

If you are using a CPU-only machine, install a compatible CPU build of PyTorch instead of the CUDA build above.

## Running the models

The following commands are the project run commands. They write new outputs to separate `Rerun_*` folders so the submitted results in `M3_Results` are not overwritten.

### ANN

```bash
python M3_Code/Abdullah_ANN_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 40 --seed 42 --device cuda --out Rerun_ANN
```

### 1D CNN

```bash
python M3_Code/Fahad_CNN_Ablation.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 10 --seed 42 --device cuda --loss bce --no-dilation --out Rerun_CNN
```

### GRU

```bash
python M3_Code/Majed_GRU_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 20 --seed 42 --loss bce --mask-attention --out Rerun_GRU
```

### Adversarial Autoencoder

```bash
python M3_Code/Mohammed_AAE_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 20 --seed 42 --device cpu --out Rerun_AAE
```

### HGNN

```bash
python M3_Code/Abdulwadod_Paper_Based_HGNN.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 10 --seed 42 --out Rerun_HGNN
```

**Note:** The example commands use the CUDA device for ANN and CNN. Change the device argument as appropriate for your hardware and the options supported by each script.

## Risk scoring

The project uses validation-score percentiles (80th, 95th and 99th) to divide transactions into four proposed risk levels:

| Risk level | Proposed action |
|---|---|
| LOW | Approve |
| ELEVATED | Approve and flag |
| HIGH | Additional authentication |
| CRITICAL | Decline and investigate |

These are project-level proposed actions. They were not deployed or tested in a real payment system.

## Final comparison

To regenerate the comparison tables and figures from the available submitted results, run:

```bash
python M3_Code/Final_Comparison.py
```

The project evaluates accuracy, precision, recall, F1-score, ROC-AUC, AUPRC, training time, inference latency, parameter count and model size.

Benchmark conditions differ between some model experiments. In particular, training devices and inference measurement methods were not identical across every model, so latency comparisons should be interpreted with that limitation in mind.

## Results and documentation

- `M3_Results/` contains the submitted model outputs, prediction files, metrics, CSV summaries and figures.
- `FraudLens_Final_Report.pdf` contains the final written report.
- `FraudLens_Final_Report.docx` is the editable report.
- `FraudLens_Final_Presentation.pptx` contains the project presentation.

## Team

| Team member | Project responsibility |
|---|---|
| Abdullah | ANN with entity embeddings |
| Fahad | 1D CNN |
| Majed | GRU with masked attention |
| Mohammed | Adversarial Autoencoder |
| Abdulwadod | Paper-based HGNN benchmark |

## Notes

- The dataset must be obtained separately from Kaggle.
- Run commands from the repository root unless a script's instructions say otherwise.
- Use separate output directories for new experiments to preserve the submitted results.
- The HGNN is a paper-based implementation, not an exact reproduction.
- Risk-level actions are proposed for the project and are not production recommendations.
