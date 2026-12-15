# Solution 4 – Adversarial Autoencoder (AAE)

## Overview

This solution uses an Adversarial Autoencoder to detect fraudulent transactions based on reconstruction error. Transactions with higher reconstruction errors are considered more suspicious.

## Requirements

- Python
- PyTorch
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

Install the required libraries:

```cmd
pip install torch numpy pandas scikit-learn matplotlib
```

## Dataset

IEEE-CIS Fraud Detection dataset containing 590,540 transactions.

Dataset split:
- Training: 70%
- Validation: 15%
- Testing: 15%

## Files

- Mohammed_AAE_M3.py: Model training and evaluation.
- AAE_Inference_Latency.py: Measures CPU and GPU inference time.
- AAE_Risk_Scoring.py: Assigns transactions to four risk levels.
- AAE_Plots.py: Generates evaluation graphs.

## Running the Code

Run the following commands from the main FraudLens_M3 folder.

### Training

```cmd
python M3_Code\Mohammed_AAE_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 20 --seed 42 --hidden 48 --latent 12 --batch-size 256 --lr 0.001 --adv-weight 0.01 --reconstruction mse --device cpu --out M3_Results\AAE_M3_20Epochs_Seed42
```

### Inference Time

```cmd
python M3_Code\AAE_Inference_Latency.py
```

### Risk Scoring

```cmd
python M3_Code\AAE_Risk_Scoring.py
```

### Graphs

```cmd
python M3_Code\AAE_Plots.py
```

## Results

The model saves its trained weights, evaluation metrics, predictions and graphs in the M3_Results folder.

The risk-scoring system divides transactions into LOW, ELEVATED, HIGH and CRITICAL risk levels.

## Hardware

The model was trained on a CPU. Inference speed was tested using both the CPU and an NVIDIA GeForce RTX 2060 GPU.