import sys, time
import numpy as np
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides, build_split_matrices
from config.seeds import SPLIT_SEED
from benchmark.metrics import cbr_predict, macro_f1, mean_recall_at_k

# Load 1M base + 300 stratified queries (exact same split as hecbr_sota_camelyon)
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

rng_q = np.random.default_rng(SPLIT_SEED + 7)
idx_pos = np.flatnonzero(y_test == 1)
idx_neg = np.flatnonzero(y_test == 0)
chosen = np.concatenate([rng_q.choice(idx_pos, 150, replace=False), rng_q.choice(idx_neg, 150, replace=False)])
rng_q.shuffle(chosen)
X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
y_eval = y_test[chosen]
del X_test, y_test

# Exact L2/Cosine ground truth (batched BLAS)
t0 = time.perf_counter()
S = X_eval @ X_base.T
gt_idx = np.argpartition(-S, 10, axis=1)[:, :10]
for i in range(len(X_eval)):
    gt_idx[i] = gt_idx[i][np.argsort(-S[i, gt_idx[i]])]
del S
# Measure single-query linear scan latency
lin_lats = []
for i in range(len(X_eval)):
    tq = time.perf_counter()
    dots = X_base @ X_eval[i]
    _ = np.argpartition(-dots, 10)[:10]
    lin_lats.append((time.perf_counter() - tq) * 1000.0)
f1_lin = macro_f1(y_eval, cbr_predict(y_base, [gt_idx[i] for i in range(len(X_eval))]))
print(f"LinearScan (1M): lat_med={np.median(lin_lats):.2f}ms | Recall@10=1.0000 | F1={f1_lin:.4f}", flush=True)

# Uncapped SimHash sweep (K, L)
def eval_simhash(K, L, seed=11):
    rng = np.random.default_rng(seed)
    projs = [rng.standard_normal((K, 512)).astype(np.float32) for _ in range(L)]
    powers = (1 << np.arange(K, dtype=np.int64))
    tb = time.perf_counter()
    orders, lookups = [], []
    for t in range(L):
        keys = np.empty(len(X_base), dtype=np.int64)
        for s in range(0, len(X_base), 250_000):
            e = min(s + 250_000, len(X_base))
            keys[s:e] = ((X_base[s:e] @ projs[t].T) >= 0).astype(np.int64) @ powers
        ord_t = np.argsort(keys, kind="mergesort").astype(np.int32)
        sk = keys[ord_t]
        uk, st, cnt = np.unique(sk, return_index=True, return_counts=True)
        orders.append(ord_t)
        lookups.append({int(k): (int(a), int(b)) for k, a, b in zip(uk, st, cnt)})
    build_s = time.perf_counter() - tb

    lats, all_idx, cfracs = [], [], []
    for i in range(len(X_eval)):
        q = X_eval[i]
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
            all_idx.append(np.empty(0, dtype=np.int64))
            cfracs.append(0.0)
            continue
        cand = cands[0] if len(cands) == 1 else np.unique(np.concatenate(cands))
        cfracs.append(len(cand) / len(X_base))
        dots = X_base[cand] @ q
        ke = min(10, len(cand))
        o = np.argsort(-dots) if ke >= len(cand) else np.argpartition(-dots, ke)[:ke]
        o = o[np.argsort(-dots[o])]
        all_idx.append(cand[o].astype(np.int64))
        lats.append((time.perf_counter() - tq) * 1000.0)
    rec = mean_recall_at_k(all_idx, gt_idx, 10)
    f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
    print(f"SimHash K={K:2d} L={L:2d} (uncapped): build={build_s:.1f}s | lat_med={np.median(lats):6.2f}ms | cand_frac={np.mean(cfracs):.4f} | Recall@10={rec:.4f} | F1={f1:.4f}", flush=True)

for K, L in [(8, 5), (8, 20), (12, 5), (12, 20), (12, 40), (16, 10), (16, 40), (20, 40), (24, 40)]:
    eval_simhash(K, L)
