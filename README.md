
# FraudLens - Milestone 3

## Project Overview

FraudLens is a deep learning project for detecting fraudulent
transactions using the IEEE-CIS Fraud Detection dataset.

We implemented and compared five models:

- Abdullah: ANN with entity embeddings
- Fahad: 1D CNN
- Majed: GRU with masked attention
- Mohammed: Adversarial Autoencoder
- Abdulwadod: Paper-based HGNN benchmark

## Dataset

IEEE-CIS Fraud Detection:
https://www.kaggle.com/competitions/ieee-fraud-detection/data

We used all 590,540 transactions with a chronological
70% training, 15% validation and 15% testing split.

Place the original dataset ZIP in the project folder as:
ieee-fraud-detection (1).zip

## Installation

Install PyTorch with CUDA support:

pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128

Install the remaining dependencies:

pip install -r M3_Code/requirements.txt

## Running the Models

Run all commands from the main project folder.
Use a separate output folder when repeating experiments
to avoid overwriting the submitted results.

### ANN

python M3_Code/Abdullah_ANN_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 40 --seed 42 --device cuda --out Rerun_ANN

### CNN

python M3_Code/Fahad_CNN_Ablation.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 10 --seed 42 --device cuda --loss bce --no-dilation --out Rerun_CNN

### GRU

python M3_Code/Majed_GRU_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 20 --seed 42 --loss bce --mask-attention --out Rerun_GRU

### AAE

python M3_Code/Mohammed_AAE_M3.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 20 --seed 42 --device cpu --out Rerun_AAE

### HGNN

python M3_Code/Abdulwadod_Paper_Based_HGNN.py --zip "ieee-fraud-detection (1).zip" --rows 590540 --epochs 10 --seed 42 --out Rerun_HGNN

The HGNN is a paper-based implementation, not an exact
reproduction of the original authors' implementation.

## Risk Scoring

We used validation score percentiles (80, 95 and 99)
to divide transactions into four risk levels:

- LOW: Approve
- ELEVATED: Approve and flag
- HIGH: Additional authentication
- CRITICAL: Decline and investigate

These actions are proposed for the project and were
not deployed in a real payment system.

## Final Comparison

To generate the comparison tables and graphs from
the submitted results, run:

python M3_Code/Final_Comparison.py

## Project Structure

- M3_Code: Model training and evaluation scripts.
- M3_Results: Saved models, experiments and graphs.
- M3_Results/Final_Comparison: Final comparison results.
- requirements.txt: Python dependencies inside M3_Code.

## Evaluation

We compared accuracy, precision, recall, F1-score,
ROC-AUC, AUPRC, training time, inference latency,
parameter count and model size.

AUPRC was our main evaluation metric because the
dataset is imbalanced.

All five models were tested for CPU and GPU inference
latency. Training devices and benchmarking methods
differed between some models.