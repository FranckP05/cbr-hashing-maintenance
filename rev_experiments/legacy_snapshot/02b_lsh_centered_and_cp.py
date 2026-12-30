import sys, time
import numpy as np
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides, build_split_matrices
from config.seeds import SPLIT_SEED
from indexes.cross_polytope import CrossPolytopeLSH
from benchmark.metrics import cbr_predict, macro_f1, mean_recall_at_k

sd, sl = load_slides()
sids = sorted(sl.keys())
b0, bv, bt = split_slides(sids, sl, seed=SPLIT_SEED)
X_full, y_full, _, _, X_test, y_test = build_split_matrices(
    base_ids=b0 + bv, val_ids=[], test_ids=bt,
    slide_data=sd, slide_labels=sl, normalize_l2=True
)
del sd
rng_cap = np.random.default_rng(SPLIT_SEED + 11)
keep = rng_cap.choice(X_full.shape[0], size=1_000_000, replace=False)
X_base = np.ascontiguousarray(X_full[keep], dtype=np.float32)
y_base = y_full[keep]
del X_full, y_full

# 100 stratified queries (50/50) for fast sweep
rng_q = np.random.default_rng(SPLIT_SEED + 7)
ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
chosen = np.concatenate([rng_q.choice(ip, 50, replace=False), rng_q.choice(ineg, 50, replace=False)])
rng_q.shuffle(chosen)
X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
y_eval = y_test[chosen]
del X_test, y_test

# Ground truth on uncentered L2-normalized
S = X_eval @ X_base.T
gt_idx = np.argpartition(-S, 10, axis=1)[:, :10]
for i in range(len(X_eval)):
    gt_idx[i] = gt_idx[i][np.argsort(-S[i, gt_idx[i]])]
del S

# Centered base/eval for SimHash (so angles are around 90 deg instead of positive orthant)
mu = X_base.mean(axis=0, keepdims=True)
Xb_c = X_base - mu
Xb_c /= (np.linalg.norm(Xb_c, axis=1, keepdims=True) + 1e-8)
Xe_c = X_eval - mu
Xe_c /= (np.linalg.norm(Xe_c, axis=1, keepdims=True) + 1e-8)
S_c = Xe_c @ Xb_c.T
gt_c = np.argpartition(-S_c, 10, axis=1)[:, :10]
for i in range(len(Xe_c)):
    gt_c[i] = gt_c[i][np.argsort(-S_c[i, gt_c[i]])]
del S_c

def run_simhash_centered(K, L, seed=11):
    rng = np.random.default_rng(seed)
    projs = [rng.standard_normal((K, 512)).astype(np.float32) for _ in range(L)]
    powers = (1 << np.arange(K, dtype=np.int64))
    orders, lookups = [], []
    for t in range(L):
        keys = np.empty(len(Xb_c), dtype=np.int64)
        for s in range(0, len(Xb_c), 250_000):
            e = min(s + 250_000, len(Xb_c))
            keys[s:e] = ((Xb_c[s:e] @ projs[t].T) >= 0).astype(np.int64) @ powers
        ord_t = np.argsort(keys, kind="mergesort").astype(np.int32)
        sk = keys[ord_t]
        uk, st, cnt = np.unique(sk, return_index=True, return_counts=True)
        orders.append(ord_t)
        lookups.append({int(k): (int(a), int(b)) for k, a, b in zip(uk, st, cnt)})
    lats, all_idx, cfracs = [], [], []
    for i in range(len(Xe_c)):
        q = Xe_c[i]
        tq = time.perf_counter()
        cands = []
        for t in range(L):
            key = int((((q @ projs[t].T) >= 0).astype(np.int64) @ powers))
            ent = lookups[t].get(key)
            if ent is not None:
                a, b = ent
                cands.append(orders[t][a:a+b])
        if not cands:
            lats.append((time.perf_counter() - tq) * 1000.0)
            all_idx.append(np.empty(0, dtype=np.int64)); cfracs.append(0.0); continue
        cand = cands[0] if len(cands) == 1 else np.unique(np.concatenate(cands))
        cfracs.append(len(cand) / len(Xb_c))
        dots = Xb_c[cand] @ q
        ke = min(10, len(cand))
        o = np.argsort(-dots) if ke >= len(cand) else np.argpartition(-dots, ke)[:ke]
        o = o[np.argsort(-dots[o])]
        all_idx.append(cand[o].astype(np.int64))
        lats.append((time.perf_counter() - tq) * 1000.0)
    rec = mean_recall_at_k(all_idx, gt_c, 10)
    f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
    print(f"SimHash-Centered K={K:2d} L={L:2d}: lat_med={np.median(lats):6.2f}ms | cand_frac={np.mean(cfracs):.4f} | Recall@10={rec:.4f} | F1={f1:.4f}", flush=True)

for K, L in [(8, 5), (12, 5), (12, 20), (16, 10), (16, 40), (20, 40)]:
    run_simhash_centered(K, L)

# Uncapped Cross-Polytope sweep (max_candidates=2_000_000)
for K, L, P in [(1, 5, 1), (2, 10, 4), (2, 10, 16), (2, 20, 16)]:
    cp = CrossPolytopeLSH(num_hashes=K, num_tables=L, num_rotations=2, num_probes=P, hash_seed=11)
    cp.build(X_base)
    lats, all_idx, cfracs = [], [], []
    for i in range(len(X_eval)):
        tq = time.perf_counter()
        idx, _, nc = cp.query(X_eval[i], 10, max_candidates=2_000_000)
        lats.append((time.perf_counter() - tq) * 1000.0)
        all_idx.append(idx)
        cfracs.append(nc / len(X_base))
    rec = mean_recall_at_k(all_idx, gt_idx, 10)
    f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
    print(f"CrossPolytope-Uncapped K={K} L={L:2d} P={P:2d}: build={cp.build_time_s:.1f}s | lat_med={np.median(lats):6.2f}ms | cand_frac={np.mean(cfracs):.4f} | Recall@10={rec:.4f} | F1={f1:.4f}", flush=True)
