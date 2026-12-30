import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score

sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import _popcount64

def fit_itq(X_train, n_bits, n_iter=50, seed=42):
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    cov = (Xc.T @ Xc) / len(Xc)
    _, eigvecs = np.linalg.eigh(cov)
    W_pca = eigvecs[:, ::-1][:, :n_bits].astype(np.float32)
    V = Xc @ W_pca
    rng = np.random.default_rng(seed)
    R = np.linalg.qr(rng.standard_normal((n_bits, n_bits)).astype(np.float32))[0]
    for _ in range(n_iter):
        Z = V @ R
        B = np.where(Z >= 0, 1.0, -1.0).astype(np.float32)
        U, _, Vt = np.linalg.svd(B.T @ V)
        R = (Vt.T @ U.T).astype(np.float32)
    return mu.astype(np.float32), (W_pca @ R).astype(np.float32)

def pack64(bits):
    N, L = bits.shape
    if L < 64:
        bits = np.hstack([bits, np.zeros((N, 64 - L), dtype=np.uint8)])
    return np.packbits(bits, axis=1).view(np.uint64).ravel()

def knn_f1(cb, yb, ce, ye, k=5, n_cls=10):
    preds = np.empty(len(ce), dtype=np.int64)
    for i in range(len(ce)):
        hd = _popcount64(np.bitwise_xor(cb, ce[i]))
        idx = np.argpartition(hd, k - 1)[:k]
        preds[i] = np.bincount(yb[idx], minlength=n_cls).argmax()
    return float(f1_score(ye, preds, average="macro"))

class HashNetMNIST(nn.Module):
    def __init__(self, in_dim=784, hidden=512, bit_length=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, bit_length),
        )
    def forward(self, x):
        return torch.tanh(self.encoder(x))

def train_sup_mnist(X_tr, y_tr, n_bits=32, epochs=20, batch=512, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    model = HashNetMNIST(784, 512, n_bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    M = len(X_tr)
    for ep in range(epochs):
        model.train()
        qw = 0.001 + 0.15 * (ep / max(1, epochs - 1))
        perm = torch.randperm(M)
        for s in range(M // batch):
            idx = perm[s*batch:(s+1)*batch]
            u = model(Xt[idx])
            un = F.normalize(u, p=2, dim=1)
            sim = un @ un.T
            yb = yt[idx].view(-1, 1)
            S = (yb == yb.T).float()
            loss_sim = (S * (1.0 - sim) + (1.0 - S) * F.relu(sim)).mean()
            dec = u.mean(0).abs().mean()
            quant = ((u.abs() - 1.0) ** 2).mean()
            loss = loss_sim + 1.0 * dec + qw * quant
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

def main():
    print(">>> Loading MNIST (70k, d=784, 10 classes)...", flush=True)
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="auto")
    X = (X / 255.0).astype(np.float32)
    y = y.astype(np.int64)
    # 50k base, 10k stream, 1k test
    Xb, yb = X[:50_000], y[:50_000]
    Xs, ys = X[50_000:60_000], y[50_000:60_000]
    Xe, ye = X[60_000:61_000], y[60_000:61_000]

    # Continuous 5-NN
    b2 = (Xb ** 2).sum(1)[None, :]
    q2 = (Xe ** 2).sum(1)[:, None]
    D2 = q2 + b2 - 2.0 * (Xe @ Xb.T)
    top5 = np.argpartition(D2, 5, axis=1)[:, :5]
    preds_lin = np.array([np.bincount(yb[top5[i]], minlength=10).argmax() for i in range(len(Xe))])
    print(f"Continuous 5-NN Macro-F1: {f1_score(ye, preds_lin, average='macro'):.4f}", flush=True)

    for L in [16, 32, 64]:
        for enc in ["ITQ", "SupervisedHash"]:
            if enc == "ITQ":
                mu, W = fit_itq(Xb[:20_000], L)
                cb = pack64(((Xb - mu) @ W >= 0).astype(np.uint8))
                cs = pack64(((Xs - mu) @ W >= 0).astype(np.uint8))
                ce = pack64(((Xe - mu) @ W >= 0).astype(np.uint8))
            else:
                model = train_sup_mnist(Xb[:20_000], yb[:20_000], n_bits=L)
                with torch.no_grad():
                    cb = pack64((model(torch.from_numpy(Xb)) >= 0).numpy().astype(np.uint8))
                    cs = pack64((model(torch.from_numpy(Xs)) >= 0).numpy().astype(np.uint8))
                    ce = pack64((model(torch.from_numpy(Xe)) >= 0).numpy().astype(np.uint8))

            f1_full = knn_f1(cb, yb, ce, ye, k=5)
            dt = np.dtype([("c", np.uint64), ("y", np.int64)])
            pairs = np.empty(len(cb), dtype=dt); pairs["c"] = cb; pairs["y"] = yb
            _, first_idx = np.unique(pairs, return_index=True)
            f1_e2 = knn_f1(cb[first_idx], yb[first_idx], ce, ye, k=5)
            f1_e2_r = [knn_f1(cb[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                              yb[np.random.default_rng(s).choice(len(cb), len(first_idx), replace=False)],
                              ce, ye, k=5) for s in [42, 7, 123]]

            seen = set((int(cb[i]), int(yb[i])) for i in range(len(cb)))
            kept = []
            for j in range(len(cs)):
                k = (int(cs[j]), int(ys[j]))
                if k not in seen:
                    seen.add(k); kept.append(j)
            kept = np.array(kept, dtype=np.int64)
            rej_pct = 100.0 * (1.0 - len(kept) / len(cs))
            f1_e1 = knn_f1(np.concatenate([cb, cs[kept]]), np.concatenate([yb, ys[kept]]), ce, ye, k=5)
            rk = np.random.default_rng(42).choice(len(cs), size=len(kept), replace=False)
            f1_e1_r = knn_f1(np.concatenate([cb, cs[rk]]), np.concatenate([yb, ys[rk]]), ce, ye, k=5)
            print(f"[{enc:14s} L={L:2d}] F1_full={f1_full:.4f} | E2_kept={len(first_idx):5d} ({100*len(first_idx)/len(cb):5.1f}%) F1_E2={f1_e2:.4f} vs rand={np.mean(f1_e2_r):.4f}±{np.std(f1_e2_r):.4f} | E1_rej={rej_pct:5.1f}% F1_E1={f1_e1:.4f} vs rand={f1_e1_r:.4f}", flush=True)

if __name__ == "__main__":
    main()
