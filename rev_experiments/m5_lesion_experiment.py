#!/usr/bin/env python3
"""M5 CAMELYON16 lesion-level E1/E2 experiment.

Dataset: m5_lesion_work/features_m5_lesion.npz + patch manifest (512-D ResNet18
features of 20x H&E patches labelled from official XML polygons).
Roles are disjoint slide sets (paper split):
    base (4 slides, 960 patches)  -> train hash + base index
    stream (2 slides, 480)        -> E1 new cases (base split, unseen slides)
    val (2 slides, 480)           -> sanity only, no threshold/model choice on test
    test (6 slides, 1373)         -> held-out evaluation queries only

Encoders: ITQ and supervised HashNet (tanh), L in {32,48,64} bits, 3 model seeds.
Maintenance:
  E2: dedup keys (code,label) keeping first occurrence; compared to 5 stratified
      matched random subsets (same class composition) + 5 unstratified controls.
  E1: sequential retention of stream cases if (code,label) unseen in base/stream;
      compared to stratified matched random controls (5 stream permutations x
      5 selection seeds) + unstratified secondary.
Exact Hamming k-NN (k=10), deterministic stable tie-break by base index.
All outputs CSV per config/seed/control + manifest JSON + log via tee.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
WORK = BASE_DIR / "m5_lesion_work"
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import _popcount64

K = 10
BIT_LENGTHS = [32, 48, 64]
MODEL_SEEDS = [42, 7, 123]
SELECTION_SEEDS = [42, 7, 123, 2024, 2025]
STREAM_PERM_SEEDS = [42, 7, 123, 2024, 2025]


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


class HashNetFlex(nn.Module):
    """Architecture HashNetFlex de 01_audit_itq_lengths_traceability.py."""
    def __init__(self, in_dim=512, hidden=512, bit_length=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, bit_length),
        )

    def forward(self, x):
        return torch.tanh(self.encoder(x))


def train_hashnet(X_train, n_bits, epochs=80, batch=128, lr=1e-3, K=4, Nneg=8, seed=0):
    """Entraînement voisin-préservant de 01 (K voisins, Nneg négatifs)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    M = len(X_train)
    mu = X_train.mean(0, keepdims=True)
    sd = X_train.std(0, keepdims=True) + 1e-6
    Xn_np = ((X_train - mu) / sd).astype(np.float32)
    C = X_train @ X_train.T
    C -= np.eye(M, dtype=np.float32)
    kk = min(K, M - 1)
    pos_idx = np.argpartition(-C, kk, axis=1)[:, :kk]
    low_range = max(kk + 1, M - kk * 3)
    order_lo = np.argpartition(C, low_range - 1, axis=1)[:, :low_range]
    neg_idx = np.zeros((M, Nneg), dtype=np.int64)
    for j in range(Nneg):
        jj = rng.integers(0, low_range, M)
        neg_idx[:, j] = order_lo[np.arange(M), jj]
    del C, order_lo
    Xn = torch.from_numpy(Xn_np)
    pos_t = torch.from_numpy(pos_idx)
    neg_t = torch.from_numpy(neg_idx)
    model = HashNetFlex(X_train.shape[1], 512, n_bits)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    n_steps = max(1, M // batch)
    for ep in range(epochs):
        model.train()
        qw = 0.0001 + (0.2 - 0.0001) * (ep / max(1, epochs - 1))
        perm = torch.randperm(M)
        for s in range(n_steps):
            a = perm[s * batch:(s + 1) * batch]
            p = pos_t[a, torch.randint(0, kk, (len(a),))]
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


def encode_hashnet(model, X, mu, sd, bs=1024):
    out = []
    with torch.no_grad():
        for s in range(0, len(X), bs):
            xt = torch.from_numpy(((X[s:s + bs] - mu) / sd).astype(np.float32))
            u = model(xt)
            out.append((u.numpy() >= 0).astype(np.uint8))
    return np.concatenate(out, axis=0)


def hamming_knn_f1(cb, yb, ce, ye, k=K):
    """Exact Hamming k-NN macro-F1, stable tie-break by ascending base index."""
    cb = np.ascontiguousarray(cb, dtype=np.uint64)
    ce = np.ascontiguousarray(ce, dtype=np.uint64)
    hd = _popcount64(np.bitwise_xor(ce[:, None], cb[None, :]))
    order = np.argsort(hd, axis=1, kind="stable")[:, :k]
    preds = np.empty(len(ce), dtype=np.int64)
    for i in range(len(ce)):
        vals, cnts = np.unique(yb[order[i]], return_counts=True)
        # deterministic majority: max count, then smallest label
        preds[i] = vals[np.argmax(cnts)]
    return float(f1_score(ye, preds, average="macro"))


def pair_keys(codes_u64, y):
    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(codes_u64), dtype=dt)
    pairs["c"] = codes_u64
    pairs["y"] = y
    return pairs


def code_stats(codes_u64, y):
    u_codes, code_counts = np.unique(codes_u64, return_counts=True)
    pairs = pair_keys(codes_u64, y)
    u_pairs, first_idx = np.unique(pairs, return_index=True)
    _, code_pair_mult = np.unique(u_pairs["c"], return_counts=True)
    n_mixed = int(np.sum(code_pair_mult > 1))
    # bit marginal entropy from packed 64-bit codes (only used bits are meaningful)
    return {
        "n_unique_codes": int(len(u_codes)),
        "n_unique_code_label": int(len(u_pairs)),
        "n_codes_mixed_label": n_mixed,
        "top1_bucket": int(code_counts.max()),
        "first_pair_idx": first_idx,
    }


def pick_stratified_indices(y_pool, targets, rng):
    idx = []
    for c in sorted(targets):
        k = int(targets[c])
        if k <= 0:
            continue
        ci = np.flatnonzero(y_pool == c)
        assert k <= len(ci), f"class {c}: requested {k} > available {len(ci)}"
        idx.append(rng.choice(ci, size=k, replace=False))
    out = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
    rng.shuffle(out)
    return out.astype(np.int64)


def main():
    t_start = time.perf_counter()
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(WORK / "m5_lesion_patch_manifest.csv")
    z = np.load(WORK / "features_m5_lesion.npz")
    X_raw = z["X"].astype(np.float32)
    y_all = z["y"].astype(np.int64)
    assert np.array_equal(z["row_index"], df["row_index"].to_numpy())
    assert X_raw.shape == (len(df), 512) and np.isfinite(X_raw).all()
    idx = {r: df.index[df["role"] == r].to_numpy(dtype=np.int64)
           for r in ["base", "stream", "val", "test"]}
    print(f"Loaded N={len(df)} features={X_raw.shape}; roles="
          f"{ {r: len(v) for r, v in idx.items()} }", flush=True)
    for r in idx:
        print(f"  {r}: class counts={dict(Counter(y_all[idx[r]].tolist()))}", flush=True)

    scaler = StandardScaler().fit(X_raw[idx["base"]])
    X = scaler.transform(X_raw).astype(np.float32)
    Xb, yb = X[idx["base"]], y_all[idx["base"]]
    Xs, ys = X[idx["stream"]], y_all[idx["stream"]]
    Xv, yv = X[idx["val"]], y_all[idx["val"]]
    Xt, yt = X[idx["test"]], y_all[idx["test"]]

    # Continuous baselines trained on base only (test never used for fitting)
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.linear_model import LogisticRegression
    knn = KNeighborsClassifier(n_neighbors=K, metric="euclidean", weights="uniform")
    knn.fit(Xb, yb)
    f1_knn10_test = float(f1_score(yt, knn.predict(Xt), average="macro"))
    f1_knn10_val = float(f1_score(yv, knn.predict(Xv), average="macro"))
    lr = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    lr.fit(Xb, yb)
    f1_lr_test = float(f1_score(yt, lr.predict(Xt), average="macro"))
    f1_lr_val = float(f1_score(yv, lr.predict(Xv), average="macro"))
    print(f"Continuous 10-NN: test={f1_knn10_test:.4f} val={f1_knn10_val:.4f} | "
          f"LogReg: test={f1_lr_test:.4f} val={f1_lr_val:.4f}", flush=True)

    rows = []
    csv_path = BASE_DIR / "results_m5_camelyon_lesion.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    save_row(
        dataset="camelyon16_lesion", encoder="continuous", L=0, model_seed=0,
        stage="continuous_knn10", stream_perm_seed=0, selection_seed=0,
        control_type="none", n_base_index=len(Xb), n_queries=len(Xt),
        n_classes=2, f1_macro=round(f1_knn10_test, 4), kept_n=np.nan,
        kept_frac_pct=np.nan, rejected_pct=np.nan,
        extra_json=json.dumps({"f1_val": round(f1_knn10_val, 4), "k": K,
                               "scaler": "StandardScaler fit on base only"}),
        shared_index_vector=True,
    )
    save_row(
        dataset="camelyon16_lesion", encoder="continuous", L=0, model_seed=0,
        stage="continuous_logreg", stream_perm_seed=0, selection_seed=0,
        control_type="none", n_base_index=len(Xb), n_queries=len(Xt),
        n_classes=2, f1_macro=round(f1_lr_test, 4), kept_n=np.nan,
        kept_frac_pct=np.nan, rejected_pct=np.nan,
        extra_json=json.dumps({"f1_val": round(f1_lr_val, 4), "C": 1.0,
                               "scaler": "StandardScaler fit on base only"}),
        shared_index_vector=True,
    )

    manifest = {
        "script": str(Path(__file__).resolve()),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "CAMELYON16 lesion-level patches, XML polygon labels, 512-D ResNet18 features",
        "n_patches": int(len(df)),
        "role_sizes": {r: int(len(v)) for r, v in idx.items()},
        "role_class_counts": {
            r: {str(c): int((y_all[v] == c).sum()) for c in (0, 1)} for r, v in idx.items()
        },
        "slides_by_role": df.groupby("role")["slide_id"].unique().apply(sorted).to_dict(),
        "K_neighbors": K,
        "bit_lengths": BIT_LENGTHS,
        "model_seeds": MODEL_SEEDS,
        "selection_seeds": SELECTION_SEEDS,
        "stream_perm_seeds": STREAM_PERM_SEEDS,
        "scaler": "StandardScaler fit on base role only",
        "hamming_tie_break": "stable sort by distance then ascending base index",
        "continuous_knn10": {"f1_test": round(f1_knn10_test, 4), "f1_val": round(f1_knn10_val, 4)},
        "continuous_logreg": {"f1_test": round(f1_lr_test, 4), "f1_val": round(f1_lr_val, 4)},
        "configs": [],
    }

    for L in BIT_LENGTHS:
        for enc_name in ["ITQ", "HashNetV3"]:
            for mseed in MODEL_SEEDS:
                t0 = time.perf_counter()
                if enc_name == "ITQ":
                    mu, W = fit_itq(Xb, L, seed=mseed)
                    bb = pack64(encode_itq(Xb, mu, W))
                    bs = pack64(encode_itq(Xs, mu, W))
                    bv = pack64(encode_itq(Xv, mu, W))
                    bt = pack64(encode_itq(Xt, mu, W))
                else:
                    model, hmu, hsd = train_hashnet(Xb, n_bits=L, seed=mseed)
                    bb = pack64(encode_hashnet(model, Xb, hmu, hsd))
                    bs = pack64(encode_hashnet(model, Xs, hmu, hsd))
                    bv = pack64(encode_hashnet(model, Xv, hmu, hsd))
                    bt = pack64(encode_hashnet(model, Xt, hmu, hsd))
                enc_s = time.perf_counter() - t0

                st = code_stats(bb, yb)
                first_idx = st["first_pair_idx"]
                f1_full = hamming_knn_f1(bb, yb, bt, yt, K)
                f1_full_val = hamming_knn_f1(bb, yb, bv, yv, K)
                kept_cb, kept_yb = bb[first_idx], yb[first_idx]
                kept_n = len(first_idx)
                kept_frac = 100.0 * kept_n / len(bb)
                kept_class_counts = {int(c): int((kept_yb == c).sum()) for c in (0, 1)}
                f1_e2 = hamming_knn_f1(kept_cb, kept_yb, bt, yt, K)

                extra_cfg = {
                    "n_unique_codes": st["n_unique_codes"],
                    "n_unique_code_label": st["n_unique_code_label"],
                    "n_codes_mixed_label": st["n_codes_mixed_label"],
                    "top1_bucket": st["top1_bucket"],
                    "kept_class_counts": kept_class_counts,
                    "encode_s": round(enc_s, 2),
                    "f1_val": round(f1_full_val, 4),
                }
                print(
                    f"[{enc_name:14s} L={L:2d} seed={mseed:3d}] enc={enc_s:.1f}s "
                    f"uniq_codes={st['n_unique_codes']} uniq_pairs={st['n_unique_code_label']} "
                    f"mixed={st['n_codes_mixed_label']} | F1_full={f1_full:.4f} "
                    f"(val={f1_full_val:.4f}) | E2 kept={kept_n} ({kept_frac:.1f}%) "
                    f"F1_E2={f1_e2:.4f}",
                    flush=True,
                )
                save_row(
                    dataset="camelyon16_lesion", encoder=enc_name, L=L,
                    model_seed=mseed, stage="full", stream_perm_seed=0,
                    selection_seed=0, control_type="none", n_base_index=len(bb),
                    n_queries=len(bt), n_classes=2, f1_macro=round(f1_full, 4),
                    kept_n=np.nan, kept_frac_pct=np.nan, rejected_pct=np.nan,
                    extra_json=json.dumps(extra_cfg), shared_index_vector=True,
                )
                save_row(
                    dataset="camelyon16_lesion", encoder=enc_name, L=L,
                    model_seed=mseed, stage="e2_main", stream_perm_seed=0,
                    selection_seed=0, control_type="maintenance",
                    n_base_index=kept_n, n_queries=len(bt), n_classes=2,
                    f1_macro=round(f1_e2, 4), kept_n=kept_n,
                    kept_frac_pct=round(kept_frac, 2),
                    rejected_pct=round(100.0 - kept_frac, 2),
                    extra_json=json.dumps(extra_cfg), shared_index_vector=True,
                )

                # E2 random controls: 5 seeds, shared index for codes and labels
                e2_strat, e2_unstrat = [], []
                for s in SELECTION_SEEDS:
                    rng_s = np.random.default_rng(s)
                    idx_r = pick_stratified_indices(yb, kept_class_counts, rng_s)
                    assert len(idx_r) == kept_n and len(np.unique(idx_r)) == kept_n
                    f1_r = hamming_knn_f1(bb[idx_r], yb[idx_r], bt, yt, K)
                    e2_strat.append(f1_r)
                    save_row(
                        dataset="camelyon16_lesion", encoder=enc_name, L=L,
                        model_seed=mseed, stage="e2_random", stream_perm_seed=0,
                        selection_seed=s, control_type="stratified_matched",
                        n_base_index=kept_n, n_queries=len(bt), n_classes=2,
                        f1_macro=round(f1_r, 4), kept_n=kept_n,
                        kept_frac_pct=round(kept_frac, 2),
                        rejected_pct=round(100.0 - kept_frac, 2),
                        extra_json=json.dumps({"shared_index_vector": True}),
                        shared_index_vector=True,
                    )
                    rng_u = np.random.default_rng(s)
                    idx_ru = rng_u.choice(len(bb), size=kept_n, replace=False)
                    f1_ru = hamming_knn_f1(bb[idx_ru], yb[idx_ru], bt, yt, K)
                    e2_unstrat.append(f1_ru)
                    save_row(
                        dataset="camelyon16_lesion", encoder=enc_name, L=L,
                        model_seed=mseed, stage="e2_random", stream_perm_seed=0,
                        selection_seed=s, control_type="unstratified",
                        n_base_index=kept_n, n_queries=len(bt), n_classes=2,
                        f1_macro=round(f1_ru, 4), kept_n=kept_n,
                        kept_frac_pct=round(kept_frac, 2),
                        rejected_pct=round(100.0 - kept_frac, 2),
                        extra_json=json.dumps({"shared_index_vector": True}),
                        shared_index_vector=True,
                    )

                # E1 sequential retention of disjoint stream slides
                base_keys = set(zip(bb.tolist(), yb.tolist()))
                e1_main_f1, e1_rej = [], []
                e1_ctrl_strat, e1_ctrl_unstrat = [], []
                for sp in STREAM_PERM_SEEDS:
                    order = np.random.default_rng(sp).permutation(len(bs))
                    seen = set(base_keys)
                    kept = []
                    for j in order:
                        key = (int(bs[j]), int(ys[j]))
                        if key not in seen:
                            seen.add(key)
                            kept.append(int(j))
                    kept_arr = np.array(kept, dtype=np.int64)
                    kept_stream_classes = {
                        int(c): int((ys[kept_arr] == c).sum()) for c in (0, 1)
                    }
                    rej_pct = 100.0 * (1.0 - len(kept_arr) / len(bs))
                    cb_e1 = np.concatenate([bb, bs[kept_arr]])
                    yb_e1 = np.concatenate([yb, ys[kept_arr]])
                    f1_e1 = hamming_knn_f1(cb_e1, yb_e1, bt, yt, K)
                    f1_e1_val = hamming_knn_f1(cb_e1, yb_e1, bv, yv, K)
                    e1_main_f1.append(f1_e1)
                    e1_rej.append(rej_pct)
                    extra_e1 = {
                        "n_stream": int(len(bs)),
                        "kept_stream_class_counts": kept_stream_classes,
                        "f1_val": round(f1_e1_val, 4),
                    }
                    save_row(
                        dataset="camelyon16_lesion", encoder=enc_name, L=L,
                        model_seed=mseed, stage="e1_main", stream_perm_seed=sp,
                        selection_seed=0, control_type="maintenance",
                        n_base_index=len(cb_e1), n_queries=len(bt), n_classes=2,
                        f1_macro=round(f1_e1, 4), kept_n=int(len(kept_arr)),
                        kept_frac_pct=round(100.0 * len(kept_arr) / len(bs), 2),
                        rejected_pct=round(rej_pct, 2),
                        extra_json=json.dumps(extra_e1),
                        shared_index_vector=True,
                    )
                    # Random controls: matched size/class composition, 5 selection seeds
                    for rs in SELECTION_SEEDS:
                        rng_r = np.random.default_rng(rs + 10000 * sp)
                        idx_r = pick_stratified_indices(ys, kept_stream_classes, rng_r)
                        assert len(idx_r) == len(kept_arr)
                        f1_r = hamming_knn_f1(
                            np.concatenate([bb, bs[idx_r]]),
                            np.concatenate([yb, ys[idx_r]]), bt, yt, K,
                        )
                        e1_ctrl_strat.append(f1_r)
                        save_row(
                            dataset="camelyon16_lesion", encoder=enc_name, L=L,
                            model_seed=mseed, stage="e1_random",
                            stream_perm_seed=sp, selection_seed=rs,
                            control_type="stratified_matched",
                            n_base_index=len(bb) + len(kept_arr),
                            n_queries=len(bt), n_classes=2,
                            f1_macro=round(f1_r, 4), kept_n=int(len(kept_arr)),
                            kept_frac_pct=round(100.0 * len(kept_arr) / len(bs), 2),
                            rejected_pct=round(rej_pct, 2),
                            extra_json=json.dumps(extra_e1),
                            shared_index_vector=True,
                        )
                        rng_u = np.random.default_rng(rs + 10000 * sp)
                        idx_ru = rng_u.choice(len(bs), size=len(kept_arr), replace=False)
                        f1_ru = hamming_knn_f1(
                            np.concatenate([bb, bs[idx_ru]]),
                            np.concatenate([yb, ys[idx_ru]]), bt, yt, K,
                        )
                        e1_ctrl_unstrat.append(f1_ru)
                        save_row(
                            dataset="camelyon16_lesion", encoder=enc_name, L=L,
                            model_seed=mseed, stage="e1_random",
                            stream_perm_seed=sp, selection_seed=rs,
                            control_type="unstratified",
                            n_base_index=len(bb) + len(kept_arr),
                            n_queries=len(bt), n_classes=2,
                            f1_macro=round(f1_ru, 4), kept_n=int(len(kept_arr)),
                            kept_frac_pct=round(100.0 * len(kept_arr) / len(bs), 2),
                            rejected_pct=round(rej_pct, 2),
                            extra_json=json.dumps(extra_e1),
                            shared_index_vector=True,
                        )
                # E1 add_all reference (all stream retained)
                cb_all = np.concatenate([bb, bs])
                yb_all = np.concatenate([yb, ys])
                f1_addall = hamming_knn_f1(cb_all, yb_all, bt, yt, K)
                f1_addall_val = hamming_knn_f1(cb_all, yb_all, bv, yv, K)
                save_row(
                    dataset="camelyon16_lesion", encoder=enc_name, L=L,
                    model_seed=mseed, stage="e1_add_all", stream_perm_seed=0,
                    selection_seed=0, control_type="none",
                    n_base_index=len(cb_all), n_queries=len(bt), n_classes=2,
                    f1_macro=round(f1_addall, 4), kept_n=int(len(bs)),
                    kept_frac_pct=100.0, rejected_pct=0.0,
                    extra_json=json.dumps({"f1_val": round(f1_addall_val, 4)}),
                    shared_index_vector=True,
                )
                print(
                    f"   E2 rand strat={np.mean(e2_strat):.4f}±{np.std(e2_strat):.4f} "
                    f"unstrat={np.mean(e2_unstrat):.4f}±{np.std(e2_unstrat):.4f}", flush=True
                )
                print(
                    f"   E1 rej={np.mean(e1_rej):.2f}% F1={np.mean(e1_main_f1):.4f}±{np.std(e1_main_f1):.4f} "
                    f"add_all={f1_addall:.4f} rand_strat={np.mean(e1_ctrl_strat):.4f}±{np.std(e1_ctrl_strat):.4f} "
                    f"rand_unstrat={np.mean(e1_ctrl_unstrat):.4f}±{np.std(e1_ctrl_unstrat):.4f}",
                    flush=True,
                )
                manifest["configs"].append({
                    "encoder": enc_name, "L": L, "model_seed": mseed,
                    "encode_s": round(enc_s, 2),
                    "n_unique_codes": st["n_unique_codes"],
                    "n_unique_code_label": st["n_unique_code_label"],
                    "n_codes_mixed_label": st["n_codes_mixed_label"],
                    "top1_bucket": st["top1_bucket"],
                    "f1_full": round(f1_full, 4),
                    "f1_val": round(f1_full_val, 4),
                    "e2_kept_n": kept_n,
                    "e2_kept_frac_pct": round(kept_frac, 2),
                    "e2_kept_class_counts": kept_class_counts,
                    "e2_f1": round(f1_e2, 4),
                    "e2_rand_strat_mean": round(float(np.mean(e2_strat)), 4),
                    "e2_rand_strat_std": round(float(np.std(e2_strat)), 4),
                    "e2_rand_unstrat_mean": round(float(np.mean(e2_unstrat)), 4),
                    "e2_rand_unstrat_std": round(float(np.std(e2_unstrat)), 4),
                    "e1_rej_pct_mean": round(float(np.mean(e1_rej)), 2),
                    "e1_f1_mean": round(float(np.mean(e1_main_f1)), 4),
                    "e1_f1_std": round(float(np.std(e1_main_f1)), 4),
                    "e1_f1_add_all": round(f1_addall, 4),
                    "e1_rand_strat_mean": round(float(np.mean(e1_ctrl_strat)), 4),
                    "e1_rand_strat_std": round(float(np.std(e1_ctrl_strat)), 4),
                    "e1_rand_unstrat_mean": round(float(np.mean(e1_ctrl_unstrat)), 4),
                    "e1_rand_unstrat_std": round(float(np.std(e1_ctrl_unstrat)), 4),
                })

    with open(WORK / "manifest_m5_lesion_experiment.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    df_out = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df_out)} cols={list(df_out.columns)}", flush=True)
    print(f"Saved {WORK/'manifest_m5_lesion_experiment.json'}", flush=True)
    print(f"Elapsed {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
