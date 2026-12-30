"""Covertype L=64 RankHash — variante secondaire explicitement identifiée.

- k=1 vs k=5
- condensation E2 (code,label) non pondérée, et variante pondérée par la
  multiplicité de bucket (identifiée comme variante, ne modifie pas le
  résultat principal de 04) ;
- contrôles aléatoires : un seul vecteur d'indices par graine, >= 5 graines,
  stratifiés appariés (+ non stratifié), résultats individuels en CSV.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import _popcount64


def pack64(bits):
    N, L = bits.shape
    if L < 64:
        bits = np.hstack([bits, np.zeros((N, 64 - L), dtype=np.uint8)])
    return np.packbits(bits, axis=1).view(np.uint64).ravel()


def knn_f1(cb, yb, ce, ye, k=5, weights=None):
    preds = np.empty(len(ce), dtype=np.int64)
    for i in range(len(ce)):
        hd = _popcount64(np.bitwise_xor(cb, ce[i]))
        idx = np.argpartition(hd, k - 1)[:k]
        if weights is None:
            preds[i] = np.bincount(yb[idx], minlength=7).argmax()
        else:
            preds[i] = np.bincount(yb[idx], weights=weights[idx], minlength=7).argmax()
    return float(f1_score(ye, preds, average="macro"))


class HashNetCov(nn.Module):
    def __init__(self, in_dim=54, hidden=512, bit_length=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, bit_length),
        )

    def forward(self, x):
        return torch.tanh(self.encoder(x))


def train_rank_hash(X_train, n_bits=64, epochs=25, batch=1024, lr=5e-4, K=5, Nneg=10, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    M = len(X_train)
    b2 = (X_train ** 2).sum(1, keepdims=True)
    D2 = b2 + b2.T - 2.0 * (X_train @ X_train.T)
    D2 += np.eye(M, dtype=np.float32) * 1e9
    pos_idx = np.argpartition(D2, K, axis=1)[:, :K]
    low_range = M - K * 4
    order_hi = np.argpartition(-D2, low_range - 1, axis=1)[:, :low_range]
    neg_idx = np.zeros((M, Nneg), dtype=np.int64)
    for j in range(Nneg):
        neg_idx[:, j] = order_hi[np.arange(M), rng.integers(0, low_range, M)]
    del D2, order_hi

    Xt = torch.from_numpy(X_train.astype(np.float32))
    pos_t, neg_t = torch.from_numpy(pos_idx), torch.from_numpy(neg_idx)
    model = HashNetCov(X_train.shape[1], 512, n_bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    n_steps = M // batch
    for ep in range(epochs):
        model.train()
        qw = 0.001 + 0.15 * (ep / max(1, epochs - 1))
        perm = torch.randperm(M)
        for s in range(n_steps):
            a = perm[s * batch:(s + 1) * batch]
            p = pos_t[a, torch.randint(0, K, (len(a),))]
            n = neg_t[a, torch.randint(0, Nneg, (len(a),))]
            b_idx = torch.cat([a, p, n]).unique()
            u = model(Xt[b_idx])
            loc = {int(v): i for i, v in enumerate(b_idx.tolist())}
            al = torch.tensor([loc[int(v)] for v in a.tolist()])
            pl = torch.tensor([loc[int(v)] for v in p.tolist()])
            nl = torch.tensor([loc[int(v)] for v in n.tolist()])
            ua = F.normalize(u[al], p=2, dim=1)
            up = F.normalize(u[pl], p=2, dim=1)
            un = F.normalize(u[nl], p=2, dim=1)
            rl = F.relu((ua * un).sum(1) - (ua * up).sum(1) + 1.0).mean()
            dec = u.mean(0).abs().mean()
            quant = ((u.abs() - 1.0) ** 2).mean()
            loss = rl + 1.0 * dec + qw * quant
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def class_counts(y, n_cls=7):
    return {int(c): int(np.sum(y == c)) for c in range(n_cls)}


def pick_indices(y, targets, rng):
    idx = []
    for c in sorted(targets):
        k = int(targets[c])
        if k <= 0:
            continue
        ci = np.flatnonzero(y == c)
        assert k <= len(ci)
        idx.append(rng.choice(ci, size=k, replace=False))
    out = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
    rng.shuffle(out)
    return out.astype(np.int64)


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    selection_seeds = [42, 7, 123, 2024, 2025]

    X, y = fetch_covtype(return_X_y=True)
    y = y - 1
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    sc = StandardScaler()
    Xb = sc.fit_transform(X[:400_000]).astype(np.float32)
    yb = y[:400_000]
    Xs = sc.transform(X[400_000:500_000]).astype(np.float32)
    ys = y[400_000:500_000]
    Xte = sc.transform(X[500_000:]).astype(np.float32)
    yte = y[500_000:]
    q_idx = np.concatenate([
        rng.choice(np.flatnonzero(yte == c), size=min(150, int((yte == c).sum())), replace=False)
        for c in range(7)
    ])
    Xe, ye = Xte[q_idx], yte[q_idx]
    print(
        f"Base={len(Xb)} Stream={len(Xs)} Eval={len(Xe)} eval_classes={class_counts(ye)}",
        flush=True,
    )

    model = train_rank_hash(Xb[:20_000], n_bits=64)
    with torch.no_grad():
        cb = pack64((model(torch.from_numpy(Xb)) >= 0).numpy().astype(np.uint8))
        cs = pack64((model(torch.from_numpy(Xs)) >= 0).numpy().astype(np.uint8))
        ce = pack64((model(torch.from_numpy(Xe)) >= 0).numpy().astype(np.uint8))

    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(cb), dtype=dt)
    pairs["c"] = cb
    pairs["y"] = yb
    _, first_idx, counts = np.unique(pairs, return_index=True, return_counts=True)
    kept_n = len(first_idx)
    kept_frac = 100.0 * kept_n / len(cb)
    w_e2 = counts.astype(np.float64)
    kept_yb = yb[first_idx]
    kept_class_counts = class_counts(kept_yb)

    rows = []
    csv_path = BASE_DIR / "results_04b_covtype_weighted.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    for k in [1, 5]:
        f1_full = knn_f1(cb, yb, ce, ye, k=k)
        f1_e2 = knn_f1(cb[first_idx], yb[first_idx], ce, ye, k=k)
        # Variante pondérée explicitement identifiée (multiplicité de bucket)
        f1_e2_w = knn_f1(cb[first_idx], yb[first_idx], ce, ye, k=k, weights=w_e2)
        print(
            f"[Covtype L=64 RankHash k={k}] kept={kept_n} ({kept_frac:.1f}%) | "
            f"F1_full={f1_full:.4f} | E2_unweighted={f1_e2:.4f} | "
            f"E2_weighted_variant={f1_e2_w:.4f}",
            flush=True,
        )
        base_row = dict(
            dataset="covtype", encoder="RankHash", L=64, k=k,
            n_queries=len(Xe), kept_n=kept_n,
            kept_frac=round(kept_frac, 2), rejected_pct=round(100.0 - kept_frac, 2),
            variant="weighted_bucket_multiplicity",
            shared_index_vector=True,
        )
        save_row(**base_row, stage="full", seed=0, control_type="none",
                 f1_macro=round(f1_full, 4),
                 extra_json=json.dumps({"kept_class_counts": kept_class_counts}))
        save_row(**base_row, stage="e2_main_unweighted", seed=0, control_type="maintenance",
                 f1_macro=round(f1_e2, 4),
                 extra_json=json.dumps({"kept_class_counts": kept_class_counts}))
        save_row(**base_row, stage="e2_main_weighted_variant", seed=0, control_type="maintenance",
                 f1_macro=round(f1_e2_w, 4),
                 extra_json=json.dumps({"kept_class_counts": kept_class_counts}))
        for s in selection_seeds:
            rng_s = np.random.default_rng(s)
            idx_r = pick_indices(yb, kept_class_counts, rng_s)
            assert len(idx_r) == kept_n and len(np.unique(idx_r)) == kept_n
            f1_r = knn_f1(cb[idx_r], yb[idx_r], ce, ye, k=k)
            save_row(**base_row, stage="e2_random", seed=s, control_type="stratified_matched",
                     f1_macro=round(f1_r, 4),
                     extra_json=json.dumps({"kept_class_counts": kept_class_counts}))
            rng_u = np.random.default_rng(s)
            idx_ru = rng_u.choice(len(cb), size=kept_n, replace=False)
            f1_ru = knn_f1(cb[idx_ru], yb[idx_ru], ce, ye, k=k)
            save_row(**base_row, stage="e2_random", seed=s, control_type="unstratified",
                     f1_macro=round(f1_ru, 4),
                     extra_json=json.dumps({"kept_class_counts": kept_class_counts}))

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "Covertype (sklearn.datasets.fetch_covtype)",
        "note": "Variante secondaire : pondération par multiplicité de bucket explicitement identifiée ; ne modifie pas results_04_covtype.csv.",
        "perm_seed": 42,
        "selection_seeds": selection_seeds,
        "model_seed": 0,
        "split_sizes": {"base": 400000, "stream": 100000, "eval": len(Xe)},
        "kept_n": int(kept_n),
        "kept_frac_pct": round(kept_frac, 2),
        "kept_class_counts": kept_class_counts,
        "eval_class_counts": class_counts(ye),
        "k_values": [1, 5],
    }
    with open(BASE_DIR / "manifest_04b_covtype_weighted.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
