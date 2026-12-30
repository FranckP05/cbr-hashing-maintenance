import sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides, build_split_matrices
from config.seeds import SPLIT_SEED
from indexes.hecbr_index import _popcount64
from benchmark.metrics import cbr_predict, macro_f1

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

def hamming_knn_predict(cb, yb, ce, y_eval, L, k=10):
    """Fast exact Hamming k-NN prediction."""
    preds = np.empty(len(ce), dtype=np.int64)
    if L <= 64:
        for i in range(len(ce)):
            hd = _popcount64(np.bitwise_xor(cb, ce[i]))
            idx = np.argpartition(hd, k - 1)[:k]
            vals, cnts = np.unique(yb[idx], return_counts=True)
            preds[i] = vals[np.argmax(cnts)]
    else:
        c0, c1 = cb[:, 0], cb[:, 1]
        for i in range(len(ce)):
            hd = _popcount64(np.bitwise_xor(c0, ce[i, 0])) + _popcount64(np.bitwise_xor(c1, ce[i, 1]))
            idx = np.argpartition(hd, k - 1)[:k]
            vals, cnts = np.unique(yb[idx], return_counts=True)
            preds[i] = vals[np.argmax(cnts)]
    return macro_f1(y_eval, preds)

def fit_itq(X_train, n_bits, n_iter=50, seed=42):
    mu = X_train.mean(axis=0, keepdims=True)
    Xc = X_train - mu
    # PCA via covariance eigendecomposition (d=512 is tiny!)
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
    # Cosine similarity on L2-normalized X_train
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
            a = perm[s*batch:(s+1)*batch]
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
            opt.zero_grad(); loss.backward(); opt.step()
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
        # Unique (code, label) without float64 cast!
        dt = np.dtype([("c", np.uint64), ("y", np.int64)])
        pairs = np.empty(len(pk), dtype=dt)
        pairs["c"] = pk; pairs["y"] = y
        u_pairs, first_pair_idx = np.unique(pairs, return_index=True)
    else:
        dt_c = np.dtype([("c0", np.uint64), ("c1", np.uint64)])
        c_arr = np.empty(len(pk), dtype=dt_c)
        c_arr["c0"] = pk[:, 0]; c_arr["c1"] = pk[:, 1]
        vals, cnts = np.unique(c_arr, return_counts=True)
        dt = np.dtype([("c0", np.uint64), ("c1", np.uint64), ("y", np.int64)])
        pairs = np.empty(len(pk), dtype=dt)
        pairs["c0"] = pk[:, 0]; pairs["c1"] = pk[:, 1]; pairs["y"] = y
        u_pairs, first_pair_idx = np.unique(pairs, return_index=True)
    pr = cnts / len(bits)
    h_joint = -float(np.sum(pr * np.log2(pr)))
    return pk, {
        "n_unique_codes": len(vals),
        "n_unique_code_label": len(u_pairs),
        "p1_min": float(p.min()), "p1_max": float(p.max()),
        "mean_bit_H": float(h.mean()), "sum_bit_H": float(h.sum()),
        "H_joint": h_joint,
        "top1_bucket": int(cnts.max()),
        "singleton_pct": float(100.0 * (cnts == 1).sum() / len(cnts)),
    }, first_pair_idx

def to_hash_key_tuple(pk, idx, y_val, L):
    if L <= 64:
        return (int(pk[idx]), int(y_val))
    return (int(pk[idx, 0]), int(pk[idx, 1]), int(y_val))

def run_e1_and_traceability(pk_base, y_base, pk_stream, y_stream, pk_eval, y_eval, L, X_base=None, X_stream=None):
    # Map (code, label) -> first representative index in base (for traceability)
    rep_map = {}
    for i in range(len(pk_base)):
        k = (int(pk_base[i]), int(y_base[i])) if L <= 64 else (int(pk_base[i, 0]), int(pk_base[i, 1]), int(y_base[i]))
        if k not in rep_map:
            rep_map[k] = i

    f1_seeds, f1_rand_seeds = [], []
    rej_pct = None
    disc_pairs = []
    for sd_idx, s in enumerate([42, 7, 123]):
        order = np.random.default_rng(s).permutation(len(pk_stream))
        seen = dict(rep_map)
        kept = []
        n_rej = 0
        for j in order:
            k = (int(pk_stream[j]), int(y_stream[j])) if L <= 64 else (int(pk_stream[j, 0]), int(pk_stream[j, 1]), int(y_stream[j]))
            if k in seen:
                n_rej += 1
                if sd_idx == 0 and X_base is not None and seen[k] < len(X_base) and len(disc_pairs) < 5000:
                    disc_pairs.append((j, seen[k]))
            else:
                seen[k] = len(pk_base) + j
                kept.append(j)
        rej_pct = 100.0 * n_rej / len(pk_stream)
        kept_arr = np.array(kept, dtype=np.int64)
        cb_all = np.concatenate([pk_base, pk_stream[kept_arr]])
        yb_all = np.concatenate([y_base, y_stream[kept_arr]])
        f1_seeds.append(hamming_knn_predict(cb_all, yb_all, pk_eval, y_eval, L, 10))
        # Random same size
        rk = np.random.default_rng(s + 100).choice(len(pk_stream), size=len(kept_arr), replace=False)
        cb_r = np.concatenate([pk_base, pk_stream[rk]])
        yb_r = np.concatenate([y_base, y_stream[rk]])
        f1_rand_seeds.append(hamming_knn_predict(cb_r, yb_r, pk_eval, y_eval, L, 10))

    trace = {}
    if X_base is not None and len(disc_pairs) > 0:
        dp = np.array(disc_pairs)
        Xd = X_stream[dp[:, 0]]
        Xr = X_base[dp[:, 1]]
        l2_disc = np.linalg.norm(Xd - Xr, axis=1)
        cos_disc = (Xd * Xr).sum(1)
        # Random same-label pairs from base
        rng_t = np.random.default_rng(99)
        l2_rand, cos_rand = [], []
        for cls in [0, 1]:
            ci = np.flatnonzero(y_base == cls)
            a = rng_t.choice(ci, size=2500, replace=True)
            b = rng_t.choice(ci, size=2500, replace=True)
            l2_rand.append(np.linalg.norm(X_base[a] - X_base[b], axis=1))
            cos_rand.append((X_base[a] * X_base[b]).sum(1))
        l2_r = np.concatenate(l2_rand)
        cos_r = np.concatenate(cos_rand)
        trace = {
            "l2_disc_mean": float(l2_disc.mean()), "l2_disc_med": float(np.median(l2_disc)),
            "l2_rand_mean": float(l2_r.mean()), "l2_rand_med": float(np.median(l2_r)),
            "cos_disc_mean": float(cos_disc.mean()), "cos_rand_mean": float(cos_r.mean()),
        }
    return rej_pct, float(np.mean(f1_seeds)), float(np.std(f1_seeds)), float(np.mean(f1_rand_seeds)), float(np.std(f1_rand_seeds)), trace

def main():
    t_start = time.perf_counter()
    print(">>> Loading Camelyon16 cache...", flush=True)
    sd, sl = load_slides()
    sids = sorted(sl.keys())
    b0, bv, bt = split_slides(sids, sl, seed=SPLIT_SEED)
    sizes = {sid: sd[sid].shape[0] for sid in b0 + bv}
    X_full, y_full, _, _, X_test, y_test = build_split_matrices(
        base_ids=b0 + bv, val_ids=[], test_ids=bt,
        slide_data=sd, slide_labels=sl, normalize_l2=True
    )
    del sd
    rng_cap = np.random.default_rng(SPLIT_SEED + 11)
    keep = rng_cap.choice(X_full.shape[0], size=1_000_000, replace=False)
    X_base = np.ascontiguousarray(X_full[keep], dtype=np.float32)
    y_base = y_full[keep]

    # Stream 100k from val_ids NOT in keep
    full_ids = b0 + bv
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
    chosen = np.concatenate([rng_q.choice(ip, 150, replace=False), rng_q.choice(ineg, 150, replace=False)])
    rng_q.shuffle(chosen)
    X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
    y_eval = y_test[chosen]
    del X_test, y_test

    # Train sample strictly from X_base (0% overlap with stream!)
    X_train = X_base[np.random.default_rng(0).choice(len(X_base), size=20_000, replace=False)]
    print(f">>> Data ready in {time.perf_counter()-t_start:.1f}s | base={len(X_base)} stream={len(X_stream)} eval={len(X_eval)}", flush=True)

    rows = []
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

            f1_full = hamming_knn_predict(pk_b, y_base, pk_e, y_eval, L, 10)
            # E2 (r=0, grouped by (code, label))
            f1_e2 = hamming_knn_predict(pk_b[first_pair_idx], y_base[first_pair_idx], pk_e, y_eval, L, 10)
            rand_e2_idx = np.random.default_rng(42).choice(len(pk_b), size=len(first_pair_idx), replace=False)
            f1_e2_rand = hamming_knn_predict(pk_b[rand_e2_idx], y_base[rand_e2_idx], pk_e, y_eval, L, 10)

            # E1 + traceability (traceability only for L=64)
            Xb_tr = X_base if L == 64 else None
            Xs_tr = X_stream if L == 64 else None
            e1_rej, e1_f1, e1_std, e1_rf1, e1_rstd, trace = run_e1_and_traceability(
                pk_b, y_base, pk_s, y_stream, pk_e, y_eval, L, Xb_tr, Xs_tr
            )

            row = {
                "encoder": enc_name, "L": L, "train_enc_s": round(enc_s, 1),
                **st_b,
                "f1_full": round(f1_full, 4),
                "e1_rej_pct": round(e1_rej, 2), "e1_f1": round(e1_f1, 4), "e1_f1_std": round(e1_std, 4),
                "e1_rand_f1": round(e1_rf1, 4),
                "e2_kept": len(first_pair_idx), "e2_red_pct": round(100*(1 - len(first_pair_idx)/len(pk_b)), 2),
                "e2_f1": round(f1_e2, 4), "e2_rand_f1": round(f1_e2_rand, 4),
            }
            rows.append(row)
            print(f"[{enc_name:9s} L={L:3d}] uniq={st_b['n_unique_codes']:7d} H_joint={st_b['H_joint']:5.2f} sumH={st_b['sum_bit_H']:5.2f} top1={st_b['top1_bucket']:6d} | F1={f1_full:.4f} | E1_rej={e1_rej:5.1f}% F1={e1_f1:.4f} (rand={e1_rf1:.4f}) | E2_red={row['e2_red_pct']:5.1f}% F1={f1_e2:.4f} (rand={f1_e2_rand:.4f})", flush=True)
            if trace:
                print(f"   TRACEABILITY (L=64): L2_discarded_vs_rep={trace['l2_disc_mean']:.4f} (med {trace['l2_disc_med']:.4f}) vs rand_same_label={trace['l2_rand_mean']:.4f} (med {trace['l2_rand_med']:.4f}) | cos={trace['cos_disc_mean']:.4f} vs {trace['cos_rand_mean']:.4f}", flush=True)

            # Redundancy injection test on L=64
            if L == 64:
                base_set = set((int(pk_b[i]), int(y_base[i])) for i in range(len(pk_b)))
                for dup_rate in [0.0, 0.2, 0.4, 0.6]:
                    n_tot = 20_000
                    n_dup = int(dup_rate * n_tot)
                    n_fresh = n_tot - n_dup
                    # Fresh from stream[0:n_fresh], exact dups from base
                    rng_inj = np.random.default_rng(123)
                    dup_idx = rng_inj.choice(len(pk_b), size=n_dup, replace=False)
                    pk_inj = np.concatenate([pk_s[:n_fresh], pk_b[dup_idx]])
                    y_inj = np.concatenate([y_stream[:n_fresh], y_base[dup_idx]])
                    seen_inj = set(base_set)
                    rej = 0
                    for j in range(n_tot):
                        k = (int(pk_inj[j]), int(y_inj[j]))
                        if k in seen_inj:
                            rej += 1
                        else:
                            seen_inj.add(k)
                    print(f"   REDUNDANCY INJECTION ({enc_name} L=64, dup_rate={int(100*dup_rate)}%): E1_rej={100*rej/n_tot:.2f}%", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("/teamspace/studios/this_studio/rev_experiments/results_01_itq_lengths.csv", index=False)
    print("Saved results_01_itq_lengths.csv", flush=True)

if __name__ == "__main__":
    main()
