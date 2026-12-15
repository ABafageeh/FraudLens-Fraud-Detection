
"""Paper-based HGNN implementation of Sha et al. (2025), arXiv:2504.08183.
We implemented relation-specific attention, temporal decay and weighted BCE.
This is a paper-based implementation, not an exact reproduction of the author code.
"""

import argparse, json, os, time, zipfile, random
from collections import defaultdict, deque
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    precision_score, recall_score, f1_score,
    confusion_matrix, precision_recall_curve
)

RELATIONS = ['card', 'email', 'address', 'product']

NUM = [
    'TransactionAmt', 'C1', 'C2', 'C3', 'C4', 'C5', 'C6',
    'D1', 'D2', 'D3', 'D4', 'D5',
    'V1', 'V2', 'V3', 'V4', 'V5', 'dist1', 'dist2'
]

CAT = [
    'ProductCD', 'card1', 'card2', 'card3', 'card4',
    'card5', 'card6', 'addr1', 'P_emaildomain', 'R_emaildomain'
]


def load(zip_path, rows):
    cols = set(NUM + CAT + [
        'TransactionDT', 'isFraud', 'TransactionID'
    ])

    with zipfile.ZipFile(zip_path) as z:
        with z.open('train_transaction.csv') as f:
            df = pd.read_csv(
                f,
                usecols=lambda c: c in cols,
                nrows=rows,
                low_memory=False
            )

    return df.sort_values(
        ['TransactionDT', 'TransactionID'],
        kind='stable'
    ).reset_index(drop=True)


def prepare(df):
    n = len(df)
    a = int(.7 * n)
    b = int(.85 * n)

    numeric = df[[c for c in NUM if c in df]].copy()

    for c in numeric:
        median = numeric[c].iloc[:a].median()
        numeric[c] = numeric[c].fillna(
            float(median) if pd.notna(median) else 0
        )

    # Frequency encoding using training data only
    for c in CAT:
        if c in df:
            s = df[c].fillna('missing').astype(str)
            freq = s.iloc[:a].value_counts(normalize=True)
            numeric[c + '_freq'] = (
                s.map(freq).fillna(0).astype(np.float32)
            )

    scaler = StandardScaler()
    x = numeric.to_numpy(np.float32)

    x[:a] = scaler.fit_transform(x[:a])
    x[a:] = scaler.transform(x[a:])
    x = np.nan_to_num(np.clip(x, -10, 10)).astype(np.float32)

    t = df.TransactionDT.to_numpy(np.float64)
    y = df.isFraud.to_numpy(np.float32)

    def joined(cols):
        return (
            df[cols].fillna('missing')
            .astype(str).agg('|'.join, axis=1).to_numpy()
        )

    keys = {
        'card': joined(['card1', 'card2', 'card3', 'card5']),
        'email': joined(['P_emaildomain']),
        'address': joined(['addr1', 'ProductCD']),
        'product': joined(['ProductCD', 'card4'])
    }

    return x, y, t, keys, a, b


def build_past_neighbors(keys, t, a, b, k):
    # Use previous transactions within each data split
    n = len(t)

    nbr = np.full(
        (n, len(RELATIONS), k),
        -1,
        dtype=np.int32
    )

    for lo, hi in [(0, a), (a, b), (b, n)]:
        history = [
            defaultdict(lambda: deque(maxlen=k))
            for _ in RELATIONS
        ]

        for i in range(lo, hi):
            for r, name in enumerate(RELATIONS):
                q = history[r][keys[name][i]]

                if q:
                    nbr[i, r, -len(q):] = list(q)

                q.append(i)

    return nbr


class HeterogeneousTemporalAttention(nn.Module):

    def __init__(self, d, hidden=48, lambda_decay=.02):
        super().__init__()

        self.input = nn.Linear(d, hidden)

        self.relation = nn.ModuleList([
            nn.Linear(hidden, hidden, bias=False)
            for _ in RELATIONS
        ])

        self.att = nn.Parameter(
            torch.empty(len(RELATIONS), 2 * hidden)
        )

        nn.init.xavier_uniform_(self.att)

        self.output = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

        self.lambda_decay = lambda_decay

    def forward(self, center, neighbor, age_days, mask):
        h = torch.relu(self.input(center))
        hn = torch.relu(self.input(neighbor))

        aggregate = torch.zeros_like(h)

        for r, proj in enumerate(self.relation):
            q = proj(h)
            v = proj(hn[:, r])

            pair = torch.cat([
                q[:, None, :].expand_as(v), v
            ], dim=-1)

            logit = nn.functional.leaky_relu(
                (pair * self.att[r]).sum(-1),
                negative_slope=.2
            )

            # Give more attention to recent transactions
            logit = logit - self.lambda_decay * age_days[:, r]

            valid = mask[:, r]
            logit = logit.masked_fill(~valid, -1e9)

            weights = torch.softmax(logit, dim=-1) * valid.float()

            weights = weights / (
                weights.sum(-1, keepdim=True) + 1e-8
            )

            aggregate += torch.sum(
                weights[:, :, None] * v, dim=1
            )

        aggregate = aggregate / len(RELATIONS)

        return self.output(
            torch.cat([h, torch.relu(aggregate)], dim=-1)
        ).flatten()


def batches(ids, x, t, nbr, batch_size, shuffle=False):
    ids = np.asarray(ids)

    if shuffle:
        ids = np.random.permutation(ids)

    for j in range(0, len(ids), batch_size):
        ii = ids[j:j + batch_size]

        nnids = nbr[ii]
        mask = nnids >= 0
        safe = np.maximum(nnids, 0)

        ages = np.maximum(
            (t[ii, None, None] - t[safe]) / 86400, 0
        ).astype(np.float32)

        yield (
            ii,
            torch.from_numpy(x[ii]),
            torch.from_numpy(x[safe]),
            torch.from_numpy(ages),
            torch.from_numpy(mask)
        )


def infer(model, ids, x, t, nbr, batch_size):
    model.eval()
    p = []

    with torch.no_grad():
        for _, c, ne, age, mask in batches(
            ids, x, t, nbr, batch_size
        ):
            p.append(
                torch.sigmoid(
                    model(c, ne, age, mask)
                ).numpy()
            )

    return np.concatenate(p)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument('--zip', required=True)
    ap.add_argument('--rows', type=int, default=590540)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--out', default='Abdulwadod_HGNN_Results')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--neighbors', type=int, default=3)
    ap.add_argument('--hidden', type=int, default=48)
    ap.add_argument('--lambda-decay', type=float, default=.02)

    ap.add_argument('--seed', type=int, default=42)

    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    df = load(args.zip, args.rows)
    x, y, t, keys, a, b = prepare(df)

    print("Dataset rows:", len(y), flush=True)
    print("Training samples:", a, flush=True)
    print("Validation samples:", b - a, flush=True)
    print("Test samples:", len(y) - b, flush=True)

    print(
        "Constructing historical relation neighborhoods...",
        flush=True
    )

    nbr = build_past_neighbors(
        keys, t, a, b, args.neighbors
    )

    model = HeterogeneousTemporalAttention(
        x.shape[1], args.hidden, args.lambda_decay
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=.001
    )

    positives = max(float(y[:a].sum()), 1.)
    negatives = float(a) - positives

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negatives / positives)
    )

    losses = []
    start = time.perf_counter()

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = []

        for ii, c, ne, age, mask in batches(
            np.arange(a), x, t, nbr,
            args.batch_size, True
        ):
            optimizer.zero_grad()

            pred = model(c, ne, age, mask)

            loss = criterion(
                pred, torch.from_numpy(y[ii])
            )

            loss.backward()
            optimizer.step()

            epoch_loss.append(loss.item())

        losses.append(float(np.mean(epoch_loss)))

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"loss={losses[-1]:.6f}",
            flush=True
        )

    training_seconds = time.perf_counter() - start

    val = infer(
        model, np.arange(a, b),
        x, t, nbr, args.batch_size
    )

    test = infer(
        model, np.arange(b, len(y)),
        x, t, nbr, args.batch_size
    )

    # Select classification threshold using validation data
    pv, rv, thresholds = precision_recall_curve(
        y[a:b], val
    )

    f = (
        2 * pv[:-1] * rv[:-1]
        / (pv[:-1] + rv[:-1] + 1e-10)
    )

    threshold = (
        float(thresholds[int(np.argmax(f))])
        if len(thresholds) else .5
    )

    pred = test >= threshold

    # Measure batched inference time
    start_latency = time.perf_counter()

    _ = infer(
        model,
        np.arange(b, min(b + 4096, len(y))),
        x, t, nbr, args.batch_size
    )

    elapsed = time.perf_counter() - start_latency
    measured = min(4096, len(y) - b)

    result = {
        'model': 'Sha2025_paper_based_HGNN',
        'replication_status': 'paper-based, not exact author reproduction',
        'rows': len(y),
        'split': [a, b - a, len(y) - b],
        'epochs': args.epochs,
        'seed': args.seed,
        'test_fraud_count': int(y[b:].sum()),
        'accuracy': float(accuracy_score(y[b:], pred)),
        'auc_roc': float(roc_auc_score(y[b:], test)),
        'auprc': float(average_precision_score(y[b:], test)),
        'precision': float(
            precision_score(y[b:], pred, zero_division=0)
        ),
        'recall': float(
            recall_score(y[b:], pred, zero_division=0)
        ),
        'f1': float(
            f1_score(y[b:], pred, zero_division=0)
        ),
        'confusion_matrix': confusion_matrix(
            y[b:], pred
        ).tolist(),
        'threshold': threshold,
        'parameters': sum(
            p.numel() for p in model.parameters()
        ),
        'training_seconds': training_seconds,
        'inference_ms_per_transaction': elapsed / measured * 1000,
        'losses': losses,
        'relation_types': RELATIONS,
        'neighbors_per_relation': args.neighbors,
        'lambda_decay_per_day': args.lambda_decay,
        'smote_used': False,
        'published_reference': {
            'accuracy': .947,
            'auc_roc': .921,
            'parameters': 3900000
        },
        'method_notes': (
            'Historical card, email, address and product relations. '
            'Training-only preprocessing and weighted BCE. '
            'No SMOTE.'
        )
    }

    # Save evaluation results
    with open(os.path.join(args.out, 'results.json'), 'w') as f:
        json.dump(result, f, indent=2)

    p, r, _ = precision_recall_curve(y[b:], test)

    # Save test predictions
    np.savez_compressed(
        os.path.join(args.out, 'test_predictions.npz'),
        labels=y[b:],
        scores=test,
        precision=p,
        recall=r
    )

    # Save validation predictions for risk scoring
    np.savez_compressed(
        os.path.join(args.out, 'validation_predictions.npz'),
        labels=y[a:b],
        scores=val
    )

    # Save trained model
    torch.save(
        model.state_dict(),
        os.path.join(args.out, 'model.pt')
    )

    print(json.dumps(result, indent=2), flush=True)
    print("HGNN training completed successfully.", flush=True)


if __name__ == '__main__':
    main()
