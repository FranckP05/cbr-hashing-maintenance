"""Audit ITQ / HashNetV3 — longueurs, traceability, injection (protocole complété).

Sorties sauvegardées :
- results_01_itq_lengths.csv : une ligne par encodeur x longueur
- results_01_e2_controls.csv : contrôles aléatoires E2 (>=5 graines, individuels)
- results_01_e1_controls.csv : contrôles aléatoires E1 (>=5 graines, individuels)
- results_01_injection.csv : injection de redondance 0/20/40/60 % par encodeur/graine
- results_01_traceability.csv : distances rejeté/représentant vs contrôles appariés
- manifest_01_camelyon.json + splits_01_camelyon.npz : split et provenance

Corrections de protocole :
- un seul vecteur d'indices par contrôle aléatoire (même tableau pour codes et labels) ;
- contrôles random E1/E2 en >=5 graines, stratifiés appariés (et non stratifiés en secondaire) ;
- traceability : représentant réel de la base, paires aléatoires de même classe sans
  auto-paires, dispersion sur plusieurs tirages ;
- injection : sauvegarde de tous les taux, distinction rejets de base / auto-collisions
  du flux / rejets injectés.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides, build_split_matrices
from config.seeds import SPLIT_SEED
from indexes.hecbr_index import _popcount64
from benchmark.metrics import macro_f1


def pack_codes(bits_uint8):
    """Pack (N, L) uint8 {0,1} into (N,) uint64 for L<=64 or (N,2) uint64 for L=128."""
    N, L = bits_uint8.shape
    if L < 64:
        pad = np.zeros((N, 64 - L), dtype=np.uint8)
        b64 = np.hstack([bits_uint8, pad])
        return np.packbits(b64, axis=1).view(np.uint64).ravel()
    elif L == 64:
        return np.packbits(bits_uint8, axis=1).view(np.uint64).ravel()
    elif L == 128:
        c0 = np.packbits(bits_uint8[:, :64], axis=1).view(np.uint64).ravel()
        c1 = np.packbits(bits_uint8[:, 64:], axis=1).view(np.uint64).ravel()
        return np.column_stack([c0, c1])
    raise ValueError(L)


def hamming_knn_predict(cb, yb, ce, ye, L, k=10):
    """Exact Hamming k-NN prediction (chunked vectorisation, same rule as legacy)."""
    preds = np.empty(len(ce), dtype=np.int64)
    N = len(cb)
    chunk = max(1, min(16, int(12_000_000 // max(1, N))))
    if L <= 64:
        cb = np.ascontiguousarray(cb, dtype=np.uint64)
        for s in range(0, len(ce), chunk):
            qs = ce[s:s + chunk]
            hd = _popcount64(np.bitwise_xor(qs[:, None], cb[None, :])).astype(np.uint8)
            idx = np.argpartition(hd, k - 1, axis=1)[:, :k]
            for i in range(len(qs)):
                vals, cnts = np.unique(yb[idx[i]], return_counts=True)
                preds[s + i] = vals[np.argmax(cnts)]
    else:
        c0, c1 = cb[:, 0], cb[:, 1]
        q0, q1 = ce[:, 0], ce[:, 1]
        for s in range(0, len(ce), chunk):
            q0s = q0[s:s + chunk]
            q1s = q1[s:s + chunk]
            hd = (
                _popcount64(np.bitwise_xor(q0s[:, None], c0[None, :]))
                + _popcount64(np.bitwise_xor(q1s[:, None], c1[None, :]))
            ).astype(np.uint8)
            idx = np.argpartition(hd, k - 1, axis=1)[:, :k]
            for i in range(len(q0s)):
                vals, cnts = np.unique(yb[idx[i]], return_counts=True)
                preds[s + i] = vals[np.argmax(cnts)]
    return macro_f1(ye, preds)


def fit_itq(X_train, n_bits, n_iter=50, seed=42):
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    cov = (Xc.T @ Xc) / len(Xc)
    eigvals, eigvecs = np.linalg.eigh(cov)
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


def encode_itq(X, mu, W, bs=100_000):
    out = np.empty((len(X), W.shape[1]), dtype=np.uint8)
    for s in range(0, len(X), bs):
        e = min(s + bs, len(X))
        out[s:e] = (((X[s:e] - mu) @ W) >= 0).astype(np.uint8)
    return out


class HashNetFlex(nn.Module):
    def __init__(self, in_dim=512, hidden=512, bit_length=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, bit_length),
        )

    def forward(self, x):
        return torch.tanh(self.encoder(x))


def train_hashnet(X_train, n_bits, epochs=20, batch=1024, lr=2e-4, K=4, Nneg=8, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    M = len(X_train)
    mu = X_train.mean(0, keepdims=True)
    sd = X_train.std(0, keepdims=True) + 1e-6
    Xn_np = ((X_train - mu) / sd).astype(np.float32)
    C = X_train @ X_train.T
    C -= np.eye(M, dtype=np.float32)
    pos_idx = np.argpartition(-C, K, axis=1)[:, :K]
    low_range = M - K * 3
    order_lo = np.argpartition(C, low_range - 1, axis=1)[:, :low_range]
    neg_idx = np.zeros((M, Nneg), dtype=np.int64)
    for j in range(Nneg):
        jj = rng.integers(0, low_range, M)
        neg_idx[:, j] = order_lo[np.arange(M), jj]
    del C, order_lo

    Xn = torch.from_numpy(Xn_np)
    pos_t = torch.from_numpy(pos_idx)
    neg_t = torch.from_numpy(neg_idx)
    model = HashNetFlex(512, 512, n_bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    n_steps = M // batch
    for ep in range(epochs):
        model.train()
        qw = 0.0001 + (0.2 - 0.0001) * (ep / max(1, epochs - 1))
        perm = torch.randperm(M)
        for s in range(n_steps):
            a = perm[s * batch:(s + 1) * batch]
            p = pos_t[a, torch.randint(0, K, (len(a),))]
            n = neg_t[a, torch.randint(0, Nneg, (len(a),))]
            b_idx = torch.cat([a, p, n]).unique()
            u = model(Xn[b_idx])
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
    return model, mu.astype(np.float32), sd.astype(np.float32)


def encode_hashnet(model, X, mu, sd, bs=32768):
    out = np.empty((len(X), model.encoder[-1].out_features), dtype=np.uint8)
    with torch.no_grad():
        for s in range(0, len(X), bs):
            e = min(s + bs, len(X))
            xt = torch.from_numpy(((X[s:e] - mu) / sd).astype(np.float32))
            out[s:e] = (model(xt) >= 0).numpy().astype(np.uint8)
    return out


def code_keys_and_stats(bits, y, L):
    pk = pack_codes(bits)
    p = bits.mean(0)
    h = -(p * np.log2(p + 1e-12) + (1 - p) * np.log2(1 - p + 1e-12))
    if L <= 64:
        vals, cnts = np.unique(pk, return_counts=True)
        dt = np.dtype([("c", np.uint64), ("y", np.int64)])
        pairs = np.empty(len(pk), dtype=dt)
        pairs["c"] = pk
        pairs["y"] = y
        u_pairs, first_pair_idx = np.unique(pairs, return_index=True)
        _, code_pair_mult = np.unique(u_pairs["c"], return_counts=True)
        n_mixed_codes = int(np.sum(code_pair_mult > 1))
    else:
        dt_c = np.dtype([("c0", np.uint64), ("c1", np.uint64)])
        c_arr = np.empty(len(pk), dtype=dt_c)
        c_arr["c0"] = pk[:, 0]
        c_arr["c1"] = pk[:, 1]
        vals, cnts = np.unique(c_arr, return_counts=True)
        dt = np.dtype([("c0", np.uint64), ("c1", np.uint64), ("y", np.int64)])
        pairs = np.empty(len(pk), dtype=dt)
        pairs["c0"] = pk[:, 0]
        pairs["c1"] = pk[:, 1]
        pairs["y"] = y
        u_pairs, first_pair_idx = np.unique(pairs, return_index=True)
        c_pairs = np.empty(len(u_pairs), dtype=dt_c)
        c_pairs["c0"] = u_pairs["c0"]
        c_pairs["c1"] = u_pairs["c1"]
        _, code_pair_mult = np.unique(c_pairs, return_counts=True)
        n_mixed_codes = int(np.sum(code_pair_mult > 1))
    pr = cnts / len(bits)
    h_joint = -float(np.sum(pr * np.log2(pr)))
    return pk, {
        "n_unique_codes": int(len(vals)),
        "n_unique_code_label": int(len(u_pairs)),
        "n_codes_mixed_label": int(n_mixed_codes),
        "p1_min": float(p.min()),
        "p1_max": float(p.max()),
        "mean_bit_H": float(h.mean()),
        "sum_bit_H": float(h.sum()),
        "H_joint": h_joint,
        "top1_bucket": int(cnts.max()),
        "singleton_pct": float(100.0 * (cnts == 1).sum() / len(cnts)),
    }, first_pair_idx


def key_of(pk, idx, y, L):
    yi = int(y[idx])
    if L <= 64:
        return (int(pk[idx]), yi)
    return (int(pk[idx, 0]), int(pk[idx, 1]), yi)


def pick_stratified_indices(y, targets, rng):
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


def cosine_rows(A, B):
    num = (A * B).sum(1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12
    return num / den


def dist_stats(vals):
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "std": float(vals.std()),
        "q25": float(np.percentile(vals, 25)),
        "q75": float(np.percentile(vals, 75)),
        "n_pairs": int(len(vals)),
    }


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    selection_seeds = [42, 7, 123, 2024, 2025]
    stream_perm_seeds = [42, 7, 123]

    print(">>> Loading Camelyon16 cache...", flush=True)
    sd, sl = load_slides()
    sids = sorted(sl.keys())
    b0, bv, bt = split_slides(sids, sl, seed=SPLIT_SEED)
    sizes = {sid: sd[sid].shape[0] for sid in b0 + bv}
    test_sizes = {sid: sd[sid].shape[0] for sid in bt}
    full_ids = b0 + bv
    X_full, y_full, _, _, X_test, y_test = build_split_matrices(
        base_ids=b0 + bv, val_ids=[], test_ids=bt,
        slide_data=sd, slide_labels=sl, normalize_l2=True,
    )
    del sd
    rng_cap = np.random.default_rng(SPLIT_SEED + 11)
    keep = rng_cap.choice(X_full.shape[0], size=1_000_000, replace=False)
    X_base = np.ascontiguousarray(X_full[keep], dtype=np.float32)
    y_base = y_full[keep]

    # Stream 100k from val_ids NOT in keep
    offs = np.cumsum([0] + [sizes[s] for s in full_ids])
    keep_sorted = np.sort(keep)
    is_in_keep = np.zeros(X_full.shape[0], dtype=bool)
    is_in_keep[keep_sorted] = True
    val_start = offs[len(b0)]
    val_cand = np.flatnonzero(~is_in_keep[val_start:]) + val_start
    rng_fl = np.random.default_rng(7)
    fl_idx = rng_fl.choice(val_cand, size=100_000, replace=False)
    X_stream = np.ascontiguousarray(X_full[fl_idx], dtype=np.float32)
    y_stream = y_full[fl_idx]
    del X_full, y_full

    # Eval 300 stratified 50/50
    rng_q = np.random.default_rng(SPLIT_SEED + 7)
    ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
    n_pos = min(150, len(ip))
    n_neg = min(150, len(ineg))
    chosen = np.concatenate([
        rng_q.choice(ip, n_pos, replace=False),
        rng_q.choice(ineg, n_neg, replace=False),
    ])
    rng_q.shuffle(chosen)
    X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
    y_eval = y_test[chosen]
    del X_test, y_test

    # Train sample strictly from X_base (0% overlap with stream)
    train_idx = np.random.default_rng(0).choice(len(X_base), size=20_000, replace=False)
    X_train = X_base[train_idx]
    print(
        f">>> Data ready in {time.perf_counter() - t_start:.1f}s | base={len(X_base)} "
        f"(c0={int((y_base == 0).sum())}, c1={int((y_base == 1).sum())}) "
        f"stream={len(X_stream)} (c0={int((y_stream == 0).sum())}, c1={int((y_stream == 1).sum())}) "
        f"eval={len(X_eval)} (c0={int((y_eval == 0).sum())}, c1={int((y_eval == 1).sum())})",
        flush=True,
    )

    # Manifest + split arrays
    def sha(a):
        return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

    np.savez_compressed(
        BASE_DIR / "splits_01_camelyon.npz",
        keep=keep.astype(np.int64),
        stream_full_indices=fl_idx.astype(np.int64),
        eval_test_indices=chosen.astype(np.int64),
        train_base_indices=train_idx.astype(np.int64),
    )
    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "Camelyon16 cached 512-D SimCLR features (399 slides, 4886434 patches)",
        "split_seed": int(SPLIT_SEED),
        "rng_cap_seed": int(SPLIT_SEED + 11),
        "rng_stream_seed": 7,
        "rng_query_seed": int(SPLIT_SEED + 7),
        "rng_train_seed": 0,
        "base_slides": len(b0),
        "val_slides": len(bv),
        "test_slides": len(bt),
        "full_trainval_cases": int(len(keep) + len(val_cand)),
        "stream_candidate_cases": int(len(val_cand)),
        "base_cases": int(len(X_base)),
        "stream_cases": int(len(X_stream)),
        "eval_cases": int(len(X_eval)),
        "class_counts": {
            "base": {0: int((y_base == 0).sum()), 1: int((y_base == 1).sum())},
            "stream": {0: int((y_stream == 0).sum()), 1: int((y_stream == 1).sum())},
            "eval": {0: int((y_eval == 0).sum()), 1: int((y_eval == 1).sum())},
            "train_subset": {0: int((y_base[train_idx] == 0).sum()), 1: int((y_base[train_idx] == 1).sum())},
        },
        "hashes_sha256": {
            "keep": sha(keep.astype(np.int64)),
            "stream_full_indices": sha(fl_idx.astype(np.int64)),
            "eval_test_indices": sha(chosen.astype(np.int64)),
            "train_base_indices": sha(train_idx.astype(np.int64)),
        },
        "selection_seeds": selection_seeds,
        "stream_perm_seeds": stream_perm_seeds,
        "injection_seeds": [123, 7, 2024],
        "lengths": [16, 32, 64, 128],
        "encoders": ["ITQ", "HashNetV3"],
        "model_seed": 0,
    }

    rows = []
    e2_rows, e1_rows, inj_rows, trace_rows = [], [], [], []
    csv_paths = {
        "itq": BASE_DIR / "results_01_itq_lengths.csv",
        "e2": BASE_DIR / "results_01_e2_controls.csv",
        "e1": BASE_DIR / "results_01_e1_controls.csv",
        "inj": BASE_DIR / "results_01_injection.csv",
        "trace": BASE_DIR / "results_01_traceability.csv",
    }

    def flush_csvs():
        pd.DataFrame(rows).to_csv(csv_paths["itq"], index=False)
        if e2_rows:
            pd.DataFrame(e2_rows).to_csv(csv_paths["e2"], index=False)
        if e1_rows:
            pd.DataFrame(e1_rows).to_csv(csv_paths["e1"], index=False)
        if inj_rows:
            pd.DataFrame(inj_rows).to_csv(csv_paths["inj"], index=False)
        if trace_rows:
            pd.DataFrame(trace_rows).to_csv(csv_paths["trace"], index=False)

    for L in [16, 32, 64, 128]:
        for enc_name in ["ITQ", "HashNetV3"]:
            t0 = time.perf_counter()
            if enc_name == "ITQ":
                mu, W = fit_itq(X_train, L)
                b_base = encode_itq(X_base, mu, W)
                b_stream = encode_itq(X_stream, mu, W)
                b_eval = encode_itq(X_eval, mu, W)
            else:
                model, mu, sd_ = train_hashnet(X_train, L)
                b_base = encode_hashnet(model, X_base, mu, sd_)
                b_stream = encode_hashnet(model, X_stream, mu, sd_)
                b_eval = encode_hashnet(model, X_eval, mu, sd_)
            enc_s = time.perf_counter() - t0

            pk_b, st_b, first_pair_idx = code_keys_and_stats(b_base, y_base, L)
            pk_s = pack_codes(b_stream)
            pk_e = pack_codes(b_eval)
            print(
                f"\n[{enc_name:9s} L={L:3d}] encode={enc_s:.1f}s | uniq={st_b['n_unique_codes']} "
                f"pairs={st_b['n_unique_code_label']} mixed={st_b['n_codes_mixed_label']} "
                f"H_joint={st_b['H_joint']:.2f} sumH={st_b['sum_bit_H']:.2f} "
                f"top1={st_b['top1_bucket']}",
                flush=True,
            )

            f1_full = hamming_knn_predict(pk_b, y_base, pk_e, y_eval, L, 10)
            kept_cb, kept_yb = pk_b[first_pair_idx], y_base[first_pair_idx]
            f1_e2 = hamming_knn_predict(kept_cb, kept_yb, pk_e, y_eval, L, 10)
            kept_class_counts = {0: int((kept_yb == 0).sum()), 1: int((kept_yb == 1).sum())}
            kept_n = len(first_pair_idx)
            e2_rand_strat, e2_rand_unstrat = [], []
            for s in selection_seeds:
                rng_s = np.random.default_rng(s)
                idx_r = pick_stratified_indices(y_base, kept_class_counts, rng_s)
                assert len(idx_r) == kept_n and len(np.unique(idx_r)) == kept_n
                f1_r = hamming_knn_predict(pk_b[idx_r], y_base[idx_r], pk_e, y_eval, L, 10)
                e2_rand_strat.append(f1_r)
                e2_rows.append({
                    "encoder": enc_name, "L": L, "stage": "e2_random", "seed": s,
                    "control_type": "stratified_matched", "kept_n": int(kept_n),
                    "f1_macro": round(float(f1_r), 4),
                    "shared_index_vector": True,
                })
                rng_u = np.random.default_rng(s)
                idx_ru = rng_u.choice(len(pk_b), size=kept_n, replace=False)
                f1_ru = hamming_knn_predict(pk_b[idx_ru], y_base[idx_ru], pk_e, y_eval, L, 10)
                e2_rand_unstrat.append(f1_ru)
                e2_rows.append({
                    "encoder": enc_name, "L": L, "stage": "e2_random", "seed": s,
                    "control_type": "unstratified", "kept_n": int(kept_n),
                    "f1_macro": round(float(f1_ru), 4),
                    "shared_index_vector": True,
                })
            e2_rows.append({
                "encoder": enc_name, "L": L, "stage": "e2_main", "seed": 0,
                "control_type": "maintenance", "kept_n": int(kept_n),
                "f1_macro": round(float(f1_e2), 4), "shared_index_vector": True,
            })
            print(
                f"  F1_full={f1_full:.4f} | E2 kept={kept_n} ({100*kept_n/len(pk_b):.1f}%) "
                f"F1={f1_e2:.4f} | rand_strat={np.mean(e2_rand_strat):.4f}±{np.std(e2_rand_strat):.4f} "
                f"| rand_unstrat={np.mean(e2_rand_unstrat):.4f}±{np.std(e2_rand_unstrat):.4f}",
                flush=True,
            )

            # ---- E1 + traceability ----
            rep_map = {}
            for i in range(len(pk_b)):
                k = key_of(pk_b, i, y_base, L)
                if k not in rep_map:
                    rep_map[k] = i

            f1_seeds = []
            e1_rand_strat_all, e1_rand_unstrat_all = [], []
            disc_by_seed = {}
            for s_idx, s in enumerate(stream_perm_seeds):
                order = np.random.default_rng(s).permutation(len(pk_s))
                seen = dict(rep_map)
                kept = []
                disc_pairs = []
                for j in order:
                    k = key_of(pk_s, j, y_stream, L)
                    if k in seen:
                        if L == 64 and len(disc_pairs) < 5000 and seen[k] < len(X_base):
                            disc_pairs.append((int(j), int(seen[k])))
                    else:
                        seen[k] = len(pk_b) + len(kept)
                        kept.append(int(j))
                rej_pct = 100.0 * (1.0 - len(kept) / len(pk_s))
                kept_arr = np.array(kept, dtype=np.int64)
                cb_all = np.concatenate([pk_b, pk_s[kept_arr]])
                yb_all = np.concatenate([y_base, y_stream[kept_arr]])
                f1_e1 = hamming_knn_predict(cb_all, yb_all, pk_e, y_eval, L, 10)
                f1_seeds.append(f1_e1)
                kept_stream_classes = {
                    0: int((y_stream[kept_arr] == 0).sum()),
                    1: int((y_stream[kept_arr] == 1).sum()),
                }
                if L == 64:
                    disc_by_seed[s] = disc_pairs
                e1_rows.append({
                    "encoder": enc_name, "L": L, "stage": "e1_main",
                    "stream_perm_seed": s, "selection_seed": 0,
                    "control_type": "maintenance", "stream_n": int(len(pk_s)),
                    "kept_n": int(len(kept_arr)),
                    "kept_frac_pct": round(100.0 * len(kept_arr) / len(pk_s), 2),
                    "rejected_pct": round(rej_pct, 2),
                    "f1_macro": round(float(f1_e1), 4),
                    "shared_index_vector": True,
                })
                for rs in selection_seeds:
                    rng_r = np.random.default_rng(rs)
                    idx_r = pick_stratified_indices(y_stream, kept_stream_classes, rng_r)
                    assert len(idx_r) == len(kept_arr)
                    f1_r = hamming_knn_predict(
                        np.concatenate([pk_b, pk_s[idx_r]]),
                        np.concatenate([y_base, y_stream[idx_r]]),
                        pk_e, y_eval, L, 10,
                    )
                    e1_rand_strat_all.append(f1_r)
                    e1_rows.append({
                        "encoder": enc_name, "L": L, "stage": "e1_random",
                        "stream_perm_seed": s, "selection_seed": rs,
                        "control_type": "stratified_matched", "stream_n": int(len(pk_s)),
                        "kept_n": int(len(kept_arr)),
                        "kept_frac_pct": round(100.0 * len(kept_arr) / len(pk_s), 2),
                        "rejected_pct": round(rej_pct, 2),
                        "f1_macro": round(float(f1_r), 4),
                        "shared_index_vector": True,
                    })
                    rng_ru = np.random.default_rng(rs)
                    idx_ru = rng_ru.choice(len(pk_s), size=len(kept_arr), replace=False)
                    f1_ru = hamming_knn_predict(
                        np.concatenate([pk_b, pk_s[idx_ru]]),
                        np.concatenate([y_base, y_stream[idx_ru]]),
                        pk_e, y_eval, L, 10,
                    )
                    e1_rand_unstrat_all.append(f1_ru)
                    e1_rows.append({
                        "encoder": enc_name, "L": L, "stage": "e1_random",
                        "stream_perm_seed": s, "selection_seed": rs,
                        "control_type": "unstratified", "stream_n": int(len(pk_s)),
                        "kept_n": int(len(kept_arr)),
                        "kept_frac_pct": round(100.0 * len(kept_arr) / len(pk_s), 2),
                        "rejected_pct": round(rej_pct, 2),
                        "f1_macro": round(float(f1_ru), 4),
                        "shared_index_vector": True,
                    })
                print(
                    f"  E1 seed={s}: rej={rej_pct:.2f}% kept={len(kept_arr)} F1={f1_e1:.4f} "
                    f"(rand_strat mean={np.mean(e1_rand_strat_all[-len(selection_seeds):]):.4f})",
                    flush=True,
                )

            row = {
                "encoder": enc_name, "L": L, "train_enc_s": round(enc_s, 1),
                **st_b,
                "f1_full": round(f1_full, 4),
                "e1_rej_pct": round(float(np.mean([100.0 * (1 - r["kept_n"] / r["stream_n"]) for r in e1_rows if r["encoder"] == enc_name and r["L"] == L and r["stage"] == "e1_main"])), 2),
                "e1_f1": round(float(np.mean(f1_seeds)), 4),
                "e1_f1_std": round(float(np.std(f1_seeds)), 4),
                "e1_rand_f1": round(float(np.mean(e1_rand_strat_all)), 4),
                "e1_rand_f1_std": round(float(np.std(e1_rand_strat_all)), 4),
                "e1_rand_unstrat_f1": round(float(np.mean(e1_rand_unstrat_all)), 4),
                "e1_rand_unstrat_f1_std": round(float(np.std(e1_rand_unstrat_all)), 4),
                "e2_kept": int(kept_n),
                "e2_red_pct": round(100.0 * (1 - kept_n / len(pk_b)), 2),
                "e2_f1": round(f1_e2, 4),
                "e2_rand_f1": round(float(np.mean(e2_rand_strat)), 4),
                "e2_rand_f1_std": round(float(np.std(e2_rand_strat)), 4),
                "e2_rand_unstrat_f1": round(float(np.mean(e2_rand_unstrat)), 4),
                "e2_rand_unstrat_f1_std": round(float(np.std(e2_rand_unstrat)), 4),
            }
            rows.append(row)
            flush_csvs()

            # ---- Traceability (L=64) ----
            if L == 64:
                print("  Traceability (L=64):", flush=True)
                for s, disc_pairs in disc_by_seed.items():
                    if not disc_pairs:
                        continue
                    dp = np.array(disc_pairs, dtype=np.int64)
                    jj, rep = dp[:, 0], dp[:, 1]
                    # rep_index < len(X_base) garanti; X_stream et X_base disjoints
                    Xd, Xr = X_stream[jj], X_base[rep]
                    l2_d = np.linalg.norm(Xd - Xr, axis=1)
                    cos_d = cosine_rows(Xd, Xr)
                    for metric, vals in [("L2", l2_d), ("cosine", cos_d)]:
                        trace_rows.append({
                            "encoder": enc_name, "L": L, "method": "discarded_vs_rep",
                            "draw": int(s), "metric": metric, **dist_stats(vals),
                        })
                    # Contrôle apparié : représentant vs partenaire aléatoire même classe
                    rng_c = np.random.default_rng(1000 + s)
                    partner = np.empty(len(rep), dtype=np.int64)
                    for cls in [0, 1]:
                        pos = np.flatnonzero(y_base[rep] == cls)
                        if len(pos) == 0:
                            continue
                        ci = np.flatnonzero(y_base == cls)
                        p = rng_c.choice(ci, size=len(pos), replace=True)
                        same = p == rep[pos]
                        tries = 0
                        while np.any(same) and tries < 10:
                            p[same] = rng_c.choice(ci, size=int(same.sum()), replace=True)
                            same = p == rep[pos]
                            tries += 1
                        partner[pos] = p
                    Xp = X_base[partner]
                    l2_c = np.linalg.norm(Xr - Xp, axis=1)
                    cos_c = cosine_rows(Xr, Xp)
                    for metric, vals in [("L2", l2_c), ("cosine", cos_c)]:
                        trace_rows.append({
                            "encoder": enc_name, "L": L,
                            "method": "matched_rep_vs_random_same_class",
                            "draw": int(s), "metric": metric, **dist_stats(vals),
                        })
                    print(
                        f"    draw=stream_seed={s}: n={len(rep)} "
                        f"disc L2={l2_d.mean():.4f} (med {np.median(l2_d):.4f}) cos={cos_d.mean():.4f} | "
                        f"matched L2={l2_c.mean():.4f} (med {np.median(l2_c):.4f}) cos={cos_c.mean():.4f}",
                        flush=True,
                    )
                # Paires aléatoires même classe sans auto-paires, 10 tirages
                for draw_seed in range(100, 110):
                    rng_p = np.random.default_rng(draw_seed)
                    A_list, B_list = [], []
                    for cls in [0, 1]:
                        ci = np.flatnonzero(y_base == cls)
                        n_c = min(2500, len(ci) // 2)
                        if n_c <= 0:
                            continue
                        pick = rng_p.choice(ci, size=2 * n_c, replace=False)
                        A_list.append(X_base[pick[:n_c]])
                        B_list.append(X_base[pick[n_c:]])
                    A = np.concatenate(A_list)
                    B = np.concatenate(B_list)
                    l2_r = np.linalg.norm(A - B, axis=1)
                    cos_r = cosine_rows(A, B)
                    for metric, vals in [("L2", l2_r), ("cosine", cos_r)]:
                        trace_rows.append({
                            "encoder": enc_name, "L": L,
                            "method": "random_same_class_pairs",
                            "draw": int(draw_seed), "metric": metric, **dist_stats(vals),
                        })
                    if draw_seed == 100:
                        print(
                            f"    random_same_class draw=100: n={len(A)} "
                            f"L2={l2_r.mean():.4f} (med {np.median(l2_r):.4f}) cos={cos_r.mean():.4f}",
                            flush=True,
                        )
                flush_csvs()

            # ---- Injection de redondance (L=64) ----
            if L == 64:
                base_set = set((int(pk_b[i]), int(y_base[i])) for i in range(len(pk_b)))
                baseline_by_seed = {}
                for seed_inj in manifest["injection_seeds"]:
                    for dup_rate in [0.0, 0.2, 0.4, 0.6]:
                        n_tot = 20_000
                        n_dup = int(round(dup_rate * n_tot))
                        n_fresh = n_tot - n_dup
                        rng_inj = np.random.default_rng(seed_inj)
                        # Échantillon de flux « frais » sans remise (même protocole
                        # pour tous les taux à graine fixée : tirage aléatoire)
                        fresh_idx = rng_inj.choice(len(pk_s), size=n_fresh, replace=False)
                        if n_dup > 0:
                            dup_idx = rng_inj.choice(len(pk_b), size=n_dup, replace=False)
                            pk_inj = np.concatenate([pk_s[fresh_idx], pk_b[dup_idx]])
                            y_inj = np.concatenate([y_stream[fresh_idx], y_base[dup_idx]])
                        else:
                            pk_inj = pk_s[fresh_idx]
                            y_inj = y_stream[fresh_idx]
                        # Rejets de base : clé déjà présente dans la base
                        base_rej = np.array([
                            (int(pk_inj[j]), int(y_inj[j])) in base_set
                            for j in range(n_fresh)
                        ], dtype=bool)
                        # Rejets totaux sur les cas frais (base + auto-collisions flux)
                        seen_inj = set(base_set)
                        rej_fresh = 0
                        for j in range(n_fresh):
                            k = (int(pk_inj[j]), int(y_inj[j]))
                            if k in seen_inj:
                                rej_fresh += 1
                            else:
                                seen_inj.add(k)
                        injected_rej = 0
                        for j in range(n_fresh, n_tot):
                            k = (int(pk_inj[j]), int(y_inj[j]))
                            if k in seen_inj:
                                injected_rej += 1
                            else:
                                seen_inj.add(k)
                        # Rejets totaux sur tout le flux mélangé (ordre frais puis dups)
                        total_rej = rej_fresh + injected_rej
                        base_rej_fresh_pct = 100.0 * base_rej.mean() if n_fresh else np.nan
                        total_fresh_rej_pct = 100.0 * rej_fresh / n_fresh if n_fresh else np.nan
                        injected_rej_pct = 100.0 * injected_rej / n_dup if n_dup > 0 else np.nan
                        overall_rej_pct = 100.0 * total_rej / n_tot
                        row_inj = {
                            "encoder": enc_name,
                            "L": L,
                            "injection_seed": int(seed_inj),
                            "dup_rate": float(dup_rate),
                            "n_total": int(n_tot),
                            "n_fresh": int(n_fresh),
                            "n_injected": int(n_dup),
                            "base_rej_fresh_pct": round(float(base_rej_fresh_pct), 3),
                            "self_or_seen_fresh_rej_pct": round(float(total_fresh_rej_pct - base_rej_fresh_pct), 3),
                            "total_fresh_rej_pct": round(float(total_fresh_rej_pct), 3),
                            "injected_rej_pct": round(float(injected_rej_pct), 3) if n_dup > 0 else np.nan,
                            "overall_rej_pct": round(float(overall_rej_pct), 3),
                            "protocol": "fresh sampled w/o replacement from stream; injected = exact base (code,label) duplicates sampled w/o replacement; keys (code,label); processed fresh then dups",
                        }
                        if dup_rate == 0.0:
                            baseline_by_seed[seed_inj] = overall_rej_pct
                        row_inj["baseline_overall_rej_pct"] = round(float(baseline_by_seed.get(seed_inj, np.nan)), 3)
                        row_inj["incremental_overall_pp"] = round(float(overall_rej_pct - baseline_by_seed.get(seed_inj, overall_rej_pct)), 3)
                        inj_rows.append(row_inj)
                    print(
                        f"  Injection seed={seed_inj}: "
                        + ", ".join(
                            f"{int(100*r['dup_rate'])}%:overall={r['overall_rej_pct']:.2f}% "
                            f"(fresh_base={r['base_rej_fresh_pct']:.2f}%, inj={r['injected_rej_pct'] if not np.isnan(r['injected_rej_pct']) else 0:.1f}%)"
                            for r in inj_rows if r["encoder"] == enc_name and r["injection_seed"] == seed_inj
                        ),
                        flush=True,
                    )
                flush_csvs()
            del b_base, b_stream, b_eval, pk_b, pk_s, pk_e

    manifest["completed"] = True
    manifest["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    with open(BASE_DIR / "manifest_01_camelyon.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    flush_csvs()
    for name, p in csv_paths.items():
        if p.exists():
            df = pd.read_csv(p)
            print(f"Saved {p} rows={len(df)} cols={list(df.columns)}", flush=True)
        else:
            print(f"NOT CREATED {p}", flush=True)
    print(f"Saved {BASE_DIR / 'manifest_01_camelyon.json'}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
