"""MNIST (signal fort) — protocole E1/E2 corrigé et requêtes stratifiées.

Corrections :
- requêtes d'évaluation stratifiées par classe (100/classe) depuis les 10k
  images de test OpenML, au lieu d'une tranche contiguë ;
- un seul vecteur d'indices aléatoires partagé entre codes et labels ;
- >= 5 graines de sélection, résultats individuels sauvegardés ;
- contrôles E2/E1 stratifiés appariés (+ non stratifié en secondaire) ;
- diagnostic collisions (code, label), tailles de buckets et ex æquo ;
- sorties CSV + manifeste JSON + log via tee.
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
from sklearn.datasets import fetch_openml
from sklearn.metrics import f1_score

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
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
            idx = perm[s * batch:(s + 1) * batch]
            u = model(Xt[idx])
            un = F.normalize(u, p=2, dim=1)
            sim = un @ un.T
            yb = yt[idx].view(-1, 1)
            S = (yb == yb.T).float()
            loss_sim = (S * (1.0 - sim) + (1.0 - S) * F.relu(sim)).mean()
            dec = u.mean(0).abs().mean()
            quant = ((u.abs() - 1.0) ** 2).mean()
            loss = loss_sim + 1.0 * dec + qw * quant
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def class_counts(y, n_cls=10):
    return {int(c): int(np.sum(y == c)) for c in range(n_cls)}


def pick_indices(y, targets, rng):
    idx = []
    for c in sorted(targets):
        k = int(targets[c])
        if k <= 0:
            continue
        ci = np.flatnonzero(y == c)
        assert k <= len(ci), f"classe {c}: demande {k} > dispo {len(ci)}"
        idx.append(rng.choice(ci, size=k, replace=False))
    out = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
    rng.shuffle(out)
    return out.astype(np.int64)


def code_diagnostics(cb, yb, n_cls=10):
    """Compte codes et (code,label) via dtype structuré, sans cast flottant."""
    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(cb), dtype=dt)
    pairs["c"] = cb
    pairs["y"] = yb
    u_codes, code_counts = np.unique(cb, return_counts=True)
    u_pairs, first_pair_idx = np.unique(pairs, return_index=True)
    # collisions inter-labels : codes présents dans >1 couple (code,label) unique
    _, code_pair_multiplicity = np.unique(u_pairs["c"], return_counts=True)
    mixed = int(np.sum(code_pair_multiplicity > 1))
    top1 = int(code_counts.max()) if len(code_counts) else 0
    return {
        "n_unique_codes": int(len(u_codes)),
        "n_unique_code_label": int(len(u_pairs)),
        "n_codes_mixed_label": int(mixed),
        "top1_bucket": top1,
        "top1_bucket_pct": round(100.0 * top1 / max(1, len(cb)), 2),
        "n_singleton_codes": int((code_counts == 1).sum()),
    }, first_pair_idx


def tie_diagnostics(cb, ce, k=5, n_sample=100, seed=0):
    rng = np.random.default_rng(seed)
    qidx = rng.choice(len(ce), size=min(n_sample, len(ce)), replace=False)
    ties = []
    for i in qidx:
        hd = _popcount64(np.bitwise_xor(cb, ce[i]))
        kth = int(np.partition(hd, k - 1)[k - 1])
        ties.append(int(np.sum(hd <= kth)))
    ties = np.array(ties)
    return {
        "n_queries_sampled": int(len(ties)),
        "mean_neighbors_at_most_kth": float(ties.mean()),
        "median_neighbors_at_most_kth": float(np.median(ties)),
        "max_neighbors_at_most_kth": int(ties.max()),
        "frac_queries_with_tie_beyond_k": float(np.mean(ties > k)),
    }


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    n_cls = 10
    selection_seeds = [42, 7, 123, 2024, 2025]

    print(">>> Loading MNIST (70k, d=784, 10 classes)...", flush=True)
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="auto")
    X = (X / 255.0).astype(np.float32)
    y = y.astype(np.int64)

    # Splits fixés (identiques à l'expérience antérieure sauf requêtes d'évaluation)
    Xb, yb = X[:50_000], y[:50_000]
    Xs, ys = X[50_000:60_000], y[50_000:60_000]
    Xte, yte = X[60_000:70_000], y[60_000:70_000]  # 10k test OpenML

    # Requêtes stratifiées : 100 par classe depuis les 10k images de test
    rng_q = np.random.default_rng(42)
    q_idx_local = np.concatenate([
        rng_q.choice(np.flatnonzero(yte == c), size=min(100, int((yte == c).sum())), replace=False)
        for c in range(n_cls)
    ])
    rng_q.shuffle(q_idx_local)
    Xe, ye = Xte[q_idx_local], yte[q_idx_local]
    global_eval_indices = 60_000 + q_idx_local.astype(np.int64)
    print(
        f"Base={len(Xb)} Stream={len(Xs)} Eval={len(Xe)} "
        f"eval_class_counts={class_counts(ye, n_cls)} "
        f"(available per class in heldout={class_counts(yte, n_cls)})",
        flush=True,
    )
    print(f"Base class counts: {class_counts(yb, n_cls)}", flush=True)
    print(f"Stream class counts: {class_counts(ys, n_cls)}", flush=True)
    print(f"Train subset first 20k class counts: {class_counts(yb[:20_000], n_cls)}", flush=True)

    rows = []
    csv_path = BASE_DIR / "results_04c_mnist.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Continuous 5-NN baseline
    b2 = (Xb ** 2).sum(1)[None, :]
    q2 = (Xe ** 2).sum(1)[:, None]
    D2 = q2 + b2 - 2.0 * (Xe @ Xb.T)
    top5 = np.argpartition(D2, 5, axis=1)[:, :5]
    preds_lin = np.array([np.bincount(yb[top5[i]], minlength=n_cls).argmax() for i in range(len(Xe))])
    f1_cont = float(f1_score(ye, preds_lin, average="macro"))
    print(f"Continuous 5-NN Macro-F1: {f1_cont:.4f}", flush=True)
    save_row(
        dataset="mnist", encoder="continuous", L=0, stage="continuous_5nn",
        seed=0, control_type="none", n_base_index=len(Xb), n_queries=len(Xe),
        n_classes=n_cls, f1_macro=round(f1_cont, 4), kept_n=np.nan,
        kept_frac=np.nan, rejected_pct=np.nan, extra_json="{}",
        shared_index_vector=True,
    )

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "MNIST openml mnist_784 v1",
        "split": {
            "base": "original indices [0, 50000)",
            "stream": "original indices [50000, 60000)",
            "test_pool": "original indices [60000, 70000)",
            "eval_selection": "100 per class from test_pool, rng seed 42",
        },
        "split_sizes": {"base": 50000, "stream": 10000, "test_pool": 10000, "eval_queries": len(Xe)},
        "class_counts": {
            "base": class_counts(yb, n_cls),
            "stream": class_counts(ys, n_cls),
            "test_pool": class_counts(yte, n_cls),
            "eval": class_counts(ye, n_cls),
            "train_subset_first_20k": class_counts(yb[:20_000], n_cls),
        },
        "selection_seeds": selection_seeds,
        "query_seed": 42,
        "model_seed": 0,
        "KNeighbors": 5,
        "configs": [],
    }
    np.savez_compressed(
        BASE_DIR / "splits_04c_mnist.npz",
        eval_indices_global=global_eval_indices,
        train_subset_base_indices=np.arange(20_000, dtype=np.int64),
    )

    for L in [16, 32, 64]:
        for enc in ["ITQ", "SupervisedHash"]:
            t0 = time.perf_counter()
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
            enc_s = time.perf_counter() - t0

            diag, first_idx = code_diagnostics(cb, yb, n_cls)
            diag["tie_k5_full"] = tie_diagnostics(cb, ce, k=5, n_sample=100, seed=0)
            kept_cb, kept_yb = cb[first_idx], yb[first_idx]
            kept_n = len(first_idx)
            assert kept_n == diag["n_unique_code_label"]
            kept_frac = 100.0 * kept_n / len(cb)
            kept_class_counts = class_counts(kept_yb, n_cls)
            diag["tie_k5_e2"] = tie_diagnostics(kept_cb, ce, k=5, n_sample=100, seed=0)

            f1_full = knn_f1(cb, yb, ce, ye, k=5, n_cls=n_cls)
            f1_e2 = knn_f1(kept_cb, kept_yb, ce, ye, k=5, n_cls=n_cls)
            print(
                f"[{enc:14s} L={L:2d}] enc={enc_s:.1f}s {diag} | "
                f"F1_full={f1_full:.4f} | E2_kept={kept_n} ({kept_frac:.1f}%) F1_E2={f1_e2:.4f}",
                flush=True,
            )
            cfg = {
                "encoder": enc, "L": L, "encode_s": round(enc_s, 1),
                **diag,
                "e2_kept_n": int(kept_n),
                "e2_kept_frac_pct": round(kept_frac, 2),
                "e2_kept_class_counts": kept_class_counts,
                "f1_full": round(f1_full, 4),
                "f1_e2": round(f1_e2, 4),
            }
            manifest["configs"].append(cfg)
            extra_cfg = json.dumps({
                **diag,
                "kept_class_counts": kept_class_counts,
            })
            save_row(
                dataset="mnist", encoder=enc, L=L, stage="full", seed=0,
                control_type="none", n_base_index=len(cb), n_queries=len(Xe),
                n_classes=n_cls, f1_macro=round(f1_full, 4), kept_n=np.nan,
                kept_frac=np.nan, rejected_pct=np.nan, extra_json=extra_cfg,
                shared_index_vector=True,
            )
            save_row(
                dataset="mnist", encoder=enc, L=L, stage="e2_main", seed=0,
                control_type="maintenance", n_base_index=len(kept_cb),
                n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_e2, 4),
                kept_n=kept_n, kept_frac=round(kept_frac, 2),
                rejected_pct=round(100.0 - kept_frac, 2), extra_json=extra_cfg,
                shared_index_vector=True,
            )

            # Contrôles E2 (5 graines, vecteur unique par graine)
            for s in selection_seeds:
                rng_s = np.random.default_rng(s)
                idx_random = pick_indices(yb, kept_class_counts, rng_s)
                assert len(idx_random) == kept_n and len(np.unique(idx_random)) == kept_n
                f1_r = knn_f1(cb[idx_random], yb[idx_random], ce, ye, k=5, n_cls=n_cls)
                save_row(
                    dataset="mnist", encoder=enc, L=L, stage="e2_random", seed=s,
                    control_type="stratified_matched", n_base_index=kept_n,
                    n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_r, 4),
                    kept_n=kept_n, kept_frac=round(kept_frac, 2),
                    rejected_pct=round(100.0 - kept_frac, 2), extra_json=extra_cfg,
                    shared_index_vector=True,
                )
                rng_u = np.random.default_rng(s)
                idx_random_u = rng_u.choice(len(cb), size=kept_n, replace=False)
                f1_ru = knn_f1(cb[idx_random_u], yb[idx_random_u], ce, ye, k=5, n_cls=n_cls)
                save_row(
                    dataset="mnist", encoder=enc, L=L, stage="e2_random", seed=s,
                    control_type="unstratified", n_base_index=kept_n,
                    n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_ru, 4),
                    kept_n=kept_n, kept_frac=round(kept_frac, 2),
                    rejected_pct=round(100.0 - kept_frac, 2), extra_json=extra_cfg,
                    shared_index_vector=True,
                )

            # E1 (10k stream, clés (code, label))
            seen = set((int(cb[i]), int(yb[i])) for i in range(len(cb)))
            kept = []
            for j in range(len(cs)):
                k = (int(cs[j]), int(ys[j]))
                if k not in seen:
                    seen.add(k)
                    kept.append(j)
            kept = np.array(kept, dtype=np.int64)
            rej_pct = 100.0 * (1.0 - len(kept) / len(cs))
            f1_e1 = knn_f1(
                np.concatenate([cb, cs[kept]]),
                np.concatenate([yb, ys[kept]]),
                ce, ye, k=5, n_cls=n_cls,
            )
            kept_stream_classes = class_counts(ys[kept], n_cls)
            e1_extra = json.dumps({
                "kept_stream_class_counts": kept_stream_classes,
                "n_stream": int(len(cs)),
            })
            print(
                f"   E1: rej={rej_pct:.1f}% kept={len(kept)} F1={f1_e1:.4f} "
                f"kept_classes={kept_stream_classes}",
                flush=True,
            )
            cfg["e1_rej_pct"] = round(rej_pct, 2)
            cfg["e1_f1"] = round(f1_e1, 4)
            save_row(
                dataset="mnist", encoder=enc, L=L, stage="e1_main", seed=0,
                control_type="maintenance", n_base_index=len(cb) + len(kept),
                n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_e1, 4),
                kept_n=int(len(kept)), kept_frac=round(100.0 * len(kept) / len(cs), 2),
                rejected_pct=round(rej_pct, 2), extra_json=e1_extra,
                shared_index_vector=True,
            )
            for s in selection_seeds:
                rng_s = np.random.default_rng(s)
                idx_r = pick_indices(ys, kept_stream_classes, rng_s)
                assert len(idx_r) == len(kept)
                f1_r = knn_f1(
                    np.concatenate([cb, cs[idx_r]]),
                    np.concatenate([yb, ys[idx_r]]),
                    ce, ye, k=5, n_cls=n_cls,
                )
                save_row(
                    dataset="mnist", encoder=enc, L=L, stage="e1_random", seed=s,
                    control_type="stratified_matched", n_base_index=len(cb) + len(kept),
                    n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_r, 4),
                    kept_n=int(len(kept)), kept_frac=round(100.0 * len(kept) / len(cs), 2),
                    rejected_pct=round(rej_pct, 2), extra_json=e1_extra,
                    shared_index_vector=True,
                )
                rng_u = np.random.default_rng(s)
                idx_ru = rng_u.choice(len(cs), size=len(kept), replace=False)
                f1_ru = knn_f1(
                    np.concatenate([cb, cs[idx_ru]]),
                    np.concatenate([yb, ys[idx_ru]]),
                    ce, ye, k=5, n_cls=n_cls,
                )
                save_row(
                    dataset="mnist", encoder=enc, L=L, stage="e1_random", seed=s,
                    control_type="unstratified", n_base_index=len(cb) + len(kept),
                    n_queries=len(Xe), n_classes=n_cls, f1_macro=round(f1_ru, 4),
                    kept_n=int(len(kept)), kept_frac=round(100.0 * len(kept) / len(cs), 2),
                    rejected_pct=round(rej_pct, 2), extra_json=e1_extra,
                    shared_index_vector=True,
                )

    summary_json = BASE_DIR / "manifest_04c_mnist.json"
    with open(summary_json, "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Saved {summary_json}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
