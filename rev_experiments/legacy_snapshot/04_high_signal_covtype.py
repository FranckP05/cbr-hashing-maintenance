import sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import _popcount64

def fit_itq(X_train, n_bits, n_iter=50, seed=42):
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    cov = (Xc.T @ Xc) / len(Xc)
    eigvals, eigvecs = np.linalg.eigh(cov)
    W_pca = eigvecs[:, ::-1][:, :min(n_bits, X_train.shape[1])].astype(np.float32)
    if n_bits > X_train.shape[1]:
        # Not needed here since we use L<=54 or 32/48, pad if needed
        pass
    V = Xc @ W_pca
    rng = np.random.default_rng(seed)
    R = np.linalg.qr(rng.standard_normal((V.shape[1], V.shape[1])).astype(np.float32))[0]
    for _ in range(n_iter):
        Z = V @ R
        B = np.where(Z >= 0, 1.0, -1.0).astype(np.float32)
        U, _, Vt = np.linalg.svd(B.T @ V)
        R = (Vt.T @ U.T).astype(np.float32)
    return mu.astype(np.float32), (W_pca @ R).astype(np.float32)

def encode_itq(X, mu, W):
    return (((X - mu) @ W) >= 0).astype(np.uint8)

def pack64(bits):
    N, L = bits.shape
    if L < 64:
        bits = np.hstack([bits, np.zeros((N, 64 - L), dtype=np.uint8)])
    return np.packbits(bits, axis=1).view(np.uint64).ravel()

def hamming_knn_f1(cb, yb, ce, ye, k=5):
    preds = np.empty(len(ce), dtype=np.int64)
    for i in range(len(ce)):
        hd = _popcount64(np.bitwise_xor(cb, ce[i]))
        idx = np.argpartition(hd, k - 1)[:k]
        vals, cnts = np.unique(yb[idx], return_counts=True)
        preds[i] = vals[np.argmax(cnts)]
    return float(f1_score(ye, preds, average="macro"))

class HashNetCov(nn.Module):
    def __init__(self, in_dim=54, hidden=256, bit_length=48):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, bit_length),
        )
    def forward(self, x):
        return torch.tanh(self.encoder(x))

def train_hashnet_sup(X_train, y_train, n_bits=48, epochs=25, batch=512, lr=1e-3, seed=0):
    """Supervised + neighbor-preserving hash net on Covtype."""
    torch.manual_seed(seed)
    Xt = torch.from_numpy(X_train.astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.int64))
    model = HashNetCov(X_train.shape[1], 256, n_bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    M = len(X_train)
    n_steps = M // batch
    for ep in range(epochs):
        model.train()
        qw = 0.001 + 0.1 * (ep / max(1, epochs - 1))
        perm = torch.randperm(M)
        for s in range(n_steps):
            idx = perm[s*batch:(s+1)*batch]
            u = model(Xt[idx])
            un = F.normalize(u, p=2, dim=1)
            sim = un @ un.T
            yb = yt[idx].view(-1, 1)
            S = (yb == yb.T).float()
            pos_loss = S * (1.0 - sim)
            neg_loss = (1.0 - S) * F.relu(sim - 0.0)
            loss_sim = (pos_loss + neg_loss).mean()
            dec = u.mean(0).abs().mean()
            quant = ((u.abs() - 1.0) ** 2).mean()
            loss = loss_sim + 0.5 * dec + qw * quant
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

def main():
    print(">>> Loading Covertype (581k, d=54, 7 classes)...", flush=True)
    X, y = fetch_covtype(return_X_y=True)
    y = y - 1  # 0..6
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    scaler = StandardScaler()
    X_base_raw = scaler.fit_transform(X[:400_000]).astype(np.float32)
    y_base = y[:400_000]
    X_stream_raw = scaler.transform(X[400_000:500_000]).astype(np.float32)
    y_stream = y[400_000:500_000]
    X_test_raw = scaler.transform(X[500_000:]).astype(np.float32)
    y_test = y[500_000:]
    # 1,000 stratified test queries (or balanced ~140 per class where available)
    q_idx = []
    for c in range(7):
        ci = np.flatnonzero(y_test == c)
        q_idx.append(rng.choice(ci, size=min(150, len(ci)), replace=False))
    q_idx = np.concatenate(q_idx)
    X_eval = X_test_raw[q_idx]
    y_eval = y_test[q_idx]
    print(f"Base={len(X_base_raw)} Stream={len(X_stream_raw)} Eval={len(X_eval)} (7 classes)", flush=True)

    # Continuous 5-NN baseline
    S = X_eval @ X_base_raw.T
    # L2 distance
    b2 = (X_base_raw ** 2).sum(1)[None, :]
    q2 = (X_eval ** 2).sum(1)[:, None]
    d2 = q2 + b2 - 2.0 * S
    top5 = np.argpartition(d2, 5, axis=1)[:, :5]
    preds_lin = np.array([np.bincount(y_base[top5[i]], minlength=7).argmax() for i in range(len(X_eval))])
    print(f"Continuous 5-NN Macro-F1: {f1_score(y_eval, preds_lin, average='macro'):.4f}", flush=True)

    X_tr = X_base_raw[:30_000]
    y_tr = y_base[:30_000]

    for L in [32, 48]:
        for enc_name in ["ITQ", "SupervisedHash"]:
            if enc_name == "ITQ":
                mu, W = fit_itq(X_tr, L)
                cb = pack64(encode_itq(X_base_raw, mu, W))
                cs = pack64(encode_itq(X_stream_raw, mu, W))
                ce = pack64(encode_itq(X_eval, mu, W))
            else:
                model = train_hashnet_sup(X_tr, y_tr, n_bits=L)
                with torch.no_grad():
                    cb = pack64((model(torch.from_numpy(X_base_raw)) >= 0).numpy().astype(np.uint8))
                    cs = pack64((model(torch.from_numpy(X_stream_raw)) >= 0).numpy().astype(np.uint8))
                    ce = pack64((model(torch.from_numpy(X_eval)) >= 0).numpy().astype(np.uint8))

            f1_full = hamming_knn_f1(cb, y_base, ce, y_eval, k=5)
            # E2 (r=0, grouped by (code, label))
            dt = np.dtype([("c", np.uint64), ("y", np.int64)])
            pairs = np.empty(len(cb), dtype=dt); pairs["c"] = cb; pairs["y"] = y_base
            _, first_idx = np.unique(pairs, return_index=True)
            f1_e2 = hamming_knn_f1(cb[first_idx], y_base[first_idx], ce, y_eval, k=5)
            # Random at same size (3 seeds)
            f1_e2_r = [hamming_knn_f1(cb[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                                      y_base[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                                      ce, y_eval, k=5) for s in [42, 7, 123]]
            # E1 (100k stream, (code, label))
            seen = set((int(cb[i]), int(y_base[i])) for i in range(len(cb)))
            kept = []
            for j in range(len(cs)):
                k = (int(cs[j]), int(y_stream[j]))
                if k not in seen:
                    seen.add(k)
                    kept.append(j)
            kept = np.array(kept, dtype=np.int64)
            rej_pct = 100.0 * (1.0 - len(kept) / len(cs))
            f1_e1 = hamming_knn_f1(np.concatenate([cb, cs[kept]]), np.concatenate([y_base, y_stream[kept]]), ce, y_eval, k=5)
            rk = np.random.default_rng(42).choice(len(cs), size=len(kept), replace=False)
            f1_e1_r = hamming_knn_f1(np.concatenate([cb, cs[rk]]), np.concatenate([y_base, y_stream[rk]]), ce, y_eval, k=5)
            print(f"[{enc_name:14s} L={L:2d}] F1_full={f1_full:.4f} | E2_kept={len(first_idx):6d} ({100*len(first_idx)/len(cb):4.1f}%) F1_E2={f1_e2:.4f} vs rand={np.mean(f1_e2_r):.4f}±{np.std(f1_e2_r):.4f} | E1_rej={rej_pct:5.1f}% F1_E1={f1_e1:.4f} vs rand={f1_e1_r:.4f}", flush=True)

if __name__ == "__main__":
    main()
