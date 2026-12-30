"""Covertype (analyse secondaire, signal plus fort) — protocole E1/E2 corrigé.

Corrections :
- un seul vecteur d'indices par contrôle aléatoire, utilisé à la fois pour
  les codes et les labels (jamais deux appels rng.choice) ;
- >= 5 graines de sélection, résultats individuels sauvegardés ;
- contrôles aléatoires stratifiés appariés en composition de classes (+ non
  stratifié en secondaire) ;
- clés de maintenance (code, label) avec dtype structuré ;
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
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import _popcount64


def fit_itq(X_train, n_bits, n_iter=50, seed=42):
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    cov = (Xc.T @ Xc) / len(Xc)
    eigvals, eigvecs = np.linalg.eigh(cov)
    W_pca = eigvecs[:, ::-1][:, :min(n_bits, X_train.shape[1])].astype(np.float32)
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
    """Supervised + neighbor-preserving hash net on Covtype (unchanged)."""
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
            idx = perm[s * batch:(s + 1) * batch]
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
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def class_counts(y, n_cls):
    return {int(c): int(np.sum(y == c)) for c in range(n_cls)}


def pick_indices(y, targets, rng):
    """Un seul vecteur d'indices aléatoires, stratifié selon targets (dict)."""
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


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    n_cls = 7
    selection_seeds = [42, 7, 123, 2024, 2025]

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

    # 1,000 stratified test queries (~150 per class where available)
    q_idx = []
    for c in range(n_cls):
        ci = np.flatnonzero(y_test == c)
        q_idx.append(rng.choice(ci, size=min(150, len(ci)), replace=False))
    q_idx = np.concatenate(q_idx)
    X_eval = X_test_raw[q_idx]
    y_eval = y_test[q_idx]
    print(
        f"Base={len(X_base_raw)} Stream={len(X_stream_raw)} Eval={len(X_eval)} "
        f"eval_class_counts={class_counts(y_eval, n_cls)}",
        flush=True,
    )

    rows = []
    csv_path = BASE_DIR / "results_04_covtype.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Continuous 5-NN baseline
    b2 = (X_base_raw ** 2).sum(1)[None, :]
    q2 = (X_eval ** 2).sum(1)[:, None]
    d2 = q2 + b2 - 2.0 * (X_eval @ X_base_raw.T)
    top5 = np.argpartition(d2, 5, axis=1)[:, :5]
    preds_lin = np.array([np.bincount(y_base[top5[i]], minlength=n_cls).argmax() for i in range(len(X_eval))])
    f1_cont = float(f1_score(y_eval, preds_lin, average="macro"))
    print(f"Continuous 5-NN Macro-F1: {f1_cont:.4f}", flush=True)
    save_row(
        dataset="covtype", encoder="continuous", L=0, stage="continuous_5nn",
        seed=0, control_type="none", n_base_index=len(X_base_raw),
        n_queries=len(X_eval), n_classes=n_cls, f1_macro=round(f1_cont, 4),
        kept_n=np.nan, kept_frac=np.nan, rejected_pct=np.nan, extra_json="{}",
        shared_index_vector=True,
    )

    X_tr = X_base_raw[:30_000]
    y_tr = y_base[:30_000]
    print(f"Train subset: n={len(X_tr)} class_counts={class_counts(y_tr, n_cls)}", flush=True)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "Covertype (sklearn.datasets.fetch_covtype)",
        "perm_seed": 42,
        "split_sizes": {"base": 400000, "stream": 100000, "test_remaining": len(y_test), "eval_queries": len(X_eval)},
        "class_counts": {
            "base": class_counts(y_base, n_cls),
            "stream": class_counts(y_stream, n_cls),
            "eval": class_counts(y_eval, n_cls),
            "train_subset_first_30k": class_counts(y_tr, n_cls),
        },
        "selection_seeds": selection_seeds,
        "model_seed": 0,
        "KNeighbors": 5,
        "eval_indices_saved": True,
        "configs": [],
    }
    np.savez_compressed(
        BASE_DIR / "splits_04_covtype.npz",
        eval_indices=q_idx.astype(np.int64),
        train_indices=np.arange(30_000, dtype=np.int64),
    )

    for L in [32, 48]:
        for enc_name in ["ITQ", "SupervisedHash"]:
            t0 = time.perf_counter()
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
            enc_s = time.perf_counter() - t0

            # Diagnostiques (code,label) sans conversion flottante
            dt = np.dtype([("c", np.uint64), ("y", np.int64)])
            pairs_b = np.empty(len(cb), dtype=dt)
            pairs_b["c"] = cb
            pairs_b["y"] = y_base
            _, first_idx = np.unique(pairs_b, return_index=True)
            u_codes = np.unique(cb)
            u_pairs = np.unique(pairs_b)
            # collisions de code entre labels
            _, code_pair_multiplicity = np.unique(u_pairs["c"], return_counts=True)
            n_mixed_codes = int(np.sum(code_pair_multiplicity > 1))

            f1_full = hamming_knn_f1(cb, y_base, ce, y_eval, k=5)
            kept_cb, kept_yb = cb[first_idx], y_base[first_idx]
            kept_n = len(first_idx)
            kept_frac = 100.0 * kept_n / len(cb)
            kept_class_counts = {int(c): int(np.sum(kept_yb == c)) for c in range(n_cls)}
            f1_e2 = hamming_knn_f1(kept_cb, kept_yb, ce, y_eval, k=5)
            print(
                f"[{enc_name:14s} L={L:2d}] enc={enc_s:.1f}s uniq_codes={len(u_codes)} "
                f"uniq_pairs={len(u_pairs)} mixed_codes={n_mixed_codes} | "
                f"F1_full={f1_full:.4f} | E2_kept={kept_n} ({kept_frac:.1f}%) F1_E2={f1_e2:.4f}",
                flush=True,
            )
            cfg = {
                "encoder": enc_name, "L": L, "encode_s": round(enc_s, 1),
                "n_unique_codes": int(len(u_codes)),
                "n_unique_code_label": int(len(u_pairs)),
                "n_codes_mixed_label": int(n_mixed_codes),
                "e2_kept_n": int(kept_n),
                "e2_kept_frac_pct": round(kept_frac, 2),
                "e2_kept_class_counts": kept_class_counts,
                "f1_full": round(f1_full, 4),
                "f1_e2": round(f1_e2, 4),
            }
            manifest["configs"].append(cfg)
            extra_cfg = json.dumps({
                "n_unique_codes": int(len(u_codes)),
                "n_unique_code_label": int(len(u_pairs)),
                "n_codes_mixed_label": int(n_mixed_codes),
                "kept_class_counts": kept_class_counts,
            })
            save_row(
                dataset="covtype", encoder=enc_name, L=L, stage="full", seed=0,
                control_type="none", n_base_index=len(cb), n_queries=len(X_eval),
                n_classes=n_cls, f1_macro=round(f1_full, 4), kept_n=np.nan,
                kept_frac=np.nan, rejected_pct=np.nan, extra_json=extra_cfg,
                shared_index_vector=True,
            )
            save_row(
                dataset="covtype", encoder=enc_name, L=L, stage="e2_main", seed=0,
                control_type="maintenance", n_base_index=len(kept_cb), n_queries=len(X_eval),
                n_classes=n_cls, f1_macro=round(f1_e2, 4), kept_n=kept_n,
                kept_frac=round(kept_frac, 2), rejected_pct=round(100.0 - kept_frac, 2),
                extra_json=extra_cfg, shared_index_vector=True,
            )

            # Contrôles E2 : 5 graines, un seul vecteur d'indices par graine
            for s in selection_seeds:
                # Stratifié apparié (même composition de classes que kept)
                rng_s = np.random.default_rng(s)
                idx_random = pick_indices(y_base, kept_class_counts, rng_s)
                assert len(idx_random) == kept_n and len(np.unique(idx_random)) == kept_n
                f1_r = hamming_knn_f1(cb[idx_random], y_base[idx_random], ce, y_eval, k=5)
                save_row(
                    dataset="covtype", encoder=enc_name, L=L, stage="e2_random", seed=s,
                    control_type="stratified_matched", n_base_index=kept_n,
                    n_queries=len(X_eval), n_classes=n_cls, f1_macro=round(f1_r, 4),
                    kept_n=kept_n, kept_frac=round(kept_frac, 2),
                    rejected_pct=round(100.0 - kept_frac, 2), extra_json=extra_cfg,
                    shared_index_vector=True,
                )
                # Non stratifié (secondaire, même taille)
                rng_u = np.random.default_rng(s)
                idx_random_u = rng_u.choice(len(cb), size=kept_n, replace=False)
                f1_ru = hamming_knn_f1(cb[idx_random_u], y_base[idx_random_u], ce, y_eval, k=5)
                save_row(
                    dataset="covtype", encoder=enc_name, L=L, stage="e2_random", seed=s,
                    control_type="unstratified", n_base_index=kept_n,
                    n_queries=len(X_eval), n_classes=n_cls, f1_macro=round(f1_ru, 4),
                    kept_n=kept_n, kept_frac=round(kept_frac, 2),
                    rejected_pct=round(100.0 - kept_frac, 2), extra_json=extra_cfg,
                    shared_index_vector=True,
                )

            # E1 (100k stream, clés (code, label))
            seen = set((int(cb[i]), int(y_base[i])) for i in range(len(cb)))
            kept = []
            for j in range(len(cs)):
                k = (int(cs[j]), int(y_stream[j]))
                if k not in seen:
                    seen.add(k)
                    kept.append(j)
            kept = np.array(kept, dtype=np.int64)
            rej_pct = 100.0 * (1.0 - len(kept) / len(cs))
            cb_e1 = np.concatenate([cb, cs[kept]])
            yb_e1 = np.concatenate([y_base, y_stream[kept]])
            f1_e1 = hamming_knn_f1(cb_e1, yb_e1, ce, y_eval, k=5)
            kept_stream_classes = {int(c): int(np.sum(y_stream[kept] == c)) for c in range(n_cls)}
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
                dataset="covtype", encoder=enc_name, L=L, stage="e1_main", seed=0,
                control_type="maintenance", n_base_index=len(cb_e1), n_queries=len(X_eval),
                n_classes=n_cls, f1_macro=round(f1_e1, 4), kept_n=int(len(kept)),
                kept_frac=round(100.0 * len(kept) / len(cs), 2), rejected_pct=round(rej_pct, 2),
                extra_json=e1_extra, shared_index_vector=True,
            )
            for s in selection_seeds:
                rng_s = np.random.default_rng(s)
                idx_r = pick_indices(y_stream, kept_stream_classes, rng_s)
                assert len(idx_r) == len(kept)
                f1_r = hamming_knn_f1(
                    np.concatenate([cb, cs[idx_r]]),
                    np.concatenate([y_base, y_stream[idx_r]]),
                    ce, y_eval, k=5,
                )
                save_row(
                    dataset="covtype", encoder=enc_name, L=L, stage="e1_random", seed=s,
                    control_type="stratified_matched", n_base_index=len(cb) + len(kept),
                    n_queries=len(X_eval), n_classes=n_cls, f1_macro=round(f1_r, 4),
                    kept_n=int(len(kept)), kept_frac=round(100.0 * len(kept) / len(cs), 2),
                    rejected_pct=round(rej_pct, 2), extra_json=e1_extra,
                    shared_index_vector=True,
                )
                rng_u = np.random.default_rng(s)
                idx_ru = rng_u.choice(len(cs), size=len(kept), replace=False)
                f1_ru = hamming_knn_f1(
                    np.concatenate([cb, cs[idx_ru]]),
                    np.concatenate([y_base, y_stream[idx_ru]]),
                    ce, y_eval, k=5,
                )
                save_row(
                    dataset="covtype", encoder=enc_name, L=L, stage="e1_random", seed=s,
                    control_type="unstratified", n_base_index=len(cb) + len(kept),
                    n_queries=len(X_eval), n_classes=n_cls, f1_macro=round(f1_ru, 4),
                    kept_n=int(len(kept)), kept_frac=round(100.0 * len(kept) / len(cs), 2),
                    rejected_pct=round(rej_pct, 2), extra_json=e1_extra,
                    shared_index_vector=True,
                )

    summary_json = BASE_DIR / "manifest_04_covtype.json"
    with open(summary_json, "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Saved {summary_json}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
