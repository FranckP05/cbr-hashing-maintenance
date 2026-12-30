import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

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
    # L2 distance matrix for neighbors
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
            a = perm[s*batch:(s+1)*batch]
            p = pos_t[a, torch.randint(0, K, (len(a),))]
            n = neg_t[a, torch.randint(0, Nneg, (len(a),))]
            b_idx = torch.cat([a, p, n]).unique()
            u = model(Xt[b_idx])
            loc = {int(v): i for i, v in enumerate(b_idx.tolist())}
            al = torch.tensor([loc[int(v)] for v in a.tolist()])
            pl = torch.tensor([loc[int(v)] for v in p.tolist()])
            nl = torch.tensor([loc[int(v)] for v in n.tolist()])
            ua, up, un = F.normalize(u[al], p=2, dim=1), F.normalize(u[pl], p=2, dim=1), F.normalize(u[nl], p=2, dim=1)
            rl = F.relu((ua * un).sum(1) - (ua * up).sum(1) + 1.0).mean()
            dec = u.mean(0).abs().mean()
            quant = ((u.abs() - 1.0) ** 2).mean()
            loss = rl + 1.0 * dec + qw * quant
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

def main():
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
    q_idx = np.concatenate([rng.choice(np.flatnonzero(yte == c), size=min(150, (yte == c).sum()), replace=False) for c in range(7)])
    Xe, ye = Xte[q_idx], yte[q_idx]

    # Train 64-bit L2-ranking HashNet
    model = train_rank_hash(Xb[:20_000], n_bits=64)
    with torch.no_grad():
        cb = pack64((model(torch.from_numpy(Xb)) >= 0).numpy().astype(np.uint8))
        cs = pack64((model(torch.from_numpy(Xs)) >= 0).numpy().astype(np.uint8))
        ce = pack64((model(torch.from_numpy(Xe)) >= 0).numpy().astype(np.uint8))

    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(cb), dtype=dt); pairs["c"] = cb; pairs["y"] = yb
    _, first_idx, counts = np.unique(pairs, return_index=True, return_counts=True)
    w_e2 = counts.astype(np.float64)

    for k in [1, 5]:
        f1_full = knn_f1(cb, yb, ce, ye, k=k)
        f1_e2 = knn_f1(cb[first_idx], yb[first_idx], ce, ye, k=k)
        f1_e2_w = knn_f1(cb[first_idx], yb[first_idx], ce, ye, k=k, weights=w_e2)
        f1_r = [knn_f1(cb[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                       yb[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                       ce, ye, k=k) for s in [42, 7, 123]]
        print(f"[Covtype L=64 RankHash k={k}] kept={len(first_idx)} ({100*len(first_idx)/len(cb):.1f}%) | F1_full={f1_full:.4f} | E2_unweighted={f1_e2:.4f} | E2_weighted={f1_e2_w:.4f} | Random={np.mean(f1_r):.4f}±{np.std(f1_r):.4f}", flush=True)

if __name__ == "__main__":
    main()
