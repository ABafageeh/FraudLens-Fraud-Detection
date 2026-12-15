# FraudLens — Financial Fraud Detection

A university team project exploring deep-learning approaches to financial transaction fraud detection using the **IEEE-CIS Fraud Detection** dataset.

The project implements five model approaches, evaluates their predictions, and compares selected classification metrics, computational costs, and risk-scoring outputs.

## Project workflow

```mermaid
flowchart TD
    A[IEEE-CIS transaction data] --> B[Data loading and preprocessing]
    B --> C[Chronological train / validation / test split]
    C --> D1[ANN]
    C --> D2[1D CNN]
    C --> D3[GRU with masked attention]
    C --> D4[Adversarial Autoencoder]
    C --> D5[Paper-based HGNN]
    D1 --> E[Model evaluation]
    D2 --> E
    D3 --> E
    D4 --> E
    D5 --> E
    E --> F[Final model comparison]
    E --> G[Validation-based risk scoring]
```

## Models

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
├── M3_Results/
│   ├── Final_Comparison/          # Final comparison tables and figures
│   ├── ...                        # Model outputs, predictions, metrics and plots
├── FraudLens_Final_Report.docx    # Final project report
├── FraudLens_Final_Report.pdf     # Final project report (PDF)
├── FraudLens_Final_Presentation.pptx
└── README.md
```

## Dataset

The project uses the **IEEE-CIS Fraud Detection** dataset from Kaggle:

[IEEE-CIS Fraud Detection — Kaggle](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

The dataset is **not included** in this repository. Download it from Kaggle and place the original dataset ZIP in the project root. The example commands below expect this filename:

```text
ieee-fraud-detection.zip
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

The commands below write new outputs to separate `Rerun_*` folders so the submitted results in `M3_Results` are not overwritten. Run them from the repository root after downloading the dataset.

### ANN

```bash
python M3_Code/Abdullah_ANN_M3.py --zip "ieee-fraud-detection.zip" --rows 590540 --epochs 40 --seed 42 --device cuda --out Rerun_ANN
```

### 1D CNN

```bash
python M3_Code/Fahad_CNN_Ablation.py --zip "ieee-fraud-detection.zip" --rows 590540 --epochs 10 --seed 42 --device cuda --loss bce --no-dilation --out Rerun_CNN
```

### GRU

```bash
python M3_Code/Majed_GRU_M3.py --zip "ieee-fraud-detection.zip" --rows 590540 --epochs 20 --seed 42 --loss bce --mask-attention --out Rerun_GRU
```

### Adversarial Autoencoder

```bash
python M3_Code/Mohammed_AAE_M3.py --zip "ieee-fraud-detection.zip" --rows 590540 --epochs 20 --seed 42 --device cpu --out Rerun_AAE
```

### HGNN

```bash
python M3_Code/Abdulwadod_Paper_Based_HGNN.py --zip "ieee-fraud-detection.zip" --rows 590540 --epochs 10 --seed 42 --out Rerun_HGNN
```

**Hardware note:** The example commands use CUDA for ANN and CNN, while the AAE command uses CPU. Change device options to match your hardware and each script's supported arguments.

## Selected results

The following figures are included in `M3_Results/Final_Comparison/` and are displayed here directly from the repository.

### AUPRC comparison

AUPRC was used as the main evaluation metric because the dataset is imbalanced.

![AUPRC comparison across the five models](M3_Results/Final_Comparison/AUPRC_Comparison.png)

### Precision–recall curves

![Precision–recall comparison across the five models](M3_Results/Final_Comparison/PR_Comparison.png)

### Risk-level comparison

The project grouped transactions into four risk levels using validation-score percentiles (80th, 95th and 99th).

![Risk-level comparison across the five models](M3_Results/Final_Comparison/Risk_Comparison.png)

These charts reflect the submitted experiment outputs. Benchmark conditions differed between some model experiments, including training devices and inference measurement methods, so computational comparisons should be interpreted with that limitation in mind.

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

AUPRC is the main metric discussed for model comparison. Accuracy is also reported, but it should be considered alongside precision, recall and AUPRC because the dataset is imbalanced.

## Results and documentation

- `M3_Results/` contains the submitted model outputs, prediction files, metrics, CSV summaries and figures.
- `M3_Results/Final_Comparison/` contains the final comparison CSV files and figures.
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

## Notes and limitations

- The dataset must be obtained separately from Kaggle.
- Run commands from the repository root unless a script's instructions say otherwise.
- Use separate output directories for new experiments to preserve the submitted results.
- The HGNN is a paper-based implementation, not an exact reproduction.
- Risk-level actions are proposed for the project and are not production recommendations.
- Training devices and benchmarking methods differed between some model experiments.
