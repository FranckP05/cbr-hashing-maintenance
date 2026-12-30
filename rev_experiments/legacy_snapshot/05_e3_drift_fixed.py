import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from config.paths import HECBR_MODEL_PATH
from config.seeds import SPLIT_SEED
from data.loader import load_slides
from data.splitter import split_slides
from scripts.train_hecbr_v4 import HashNetV3
from indexes.hecbr_index import HeCBRIndex
from benchmark.timing import benchmark_queries, aggregate_latencies
from benchmark.metrics import cbr_predict, macro_f1

def to_u64(b):
    return np.packbits(b.astype(np.uint8), axis=1).view(np.uint64).ravel()

def encode_arr(model, X, mu, sd, bs=8192):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.tensor((X[i:i+bs] - mu) / sd, dtype=torch.float32)
            out.append((model(x) >= 0).numpy())
    return to_u64(np.concatenate(out).astype(np.uint8))

def condense_r0_by_label(codes_u64, y):
    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(codes_u64), dtype=dt)
    pairs["c"] = codes_u64; pairs["y"] = y
    _, first_idx = np.unique(pairs, return_index=True)
    first_idx.sort()
    return codes_u64[first_idx], y[first_idx]

def main():
    sd, sl = load_slides()
    sids = sorted(sl.keys())
    base_ids, val_ids, test_ids = split_slides(sids, sl, seed=SPLIT_SEED)
    trainval_ids = base_ids + val_ids
    sizes = {sid: sd[sid].shape[0] for sid in sids}

    # Strictly disjoint split of the 40 test_ids: 25 slides for wave 5 (drift), 15 slides for eval!
    rng_sp = np.random.default_rng(SPLIT_SEED + 99)
    t_pos = [s for s in test_ids if sl[s] == 1]
    t_neg = [s for s in test_ids if sl[s] == 0]
    rng_sp.shuffle(t_pos); rng_sp.shuffle(t_neg)
    n_p_eval = max(1, round(len(t_pos) * 15 / len(test_ids)))
    n_n_eval = max(1, 15 - n_p_eval)
    eval_slide_ids = sorted(t_pos[:n_p_eval] + t_neg[:n_n_eval])
    drift_slide_ids = sorted(t_pos[n_p_eval:] + t_neg[n_n_eval:])
    assert set(eval_slide_ids).isdisjoint(set(drift_slide_ids))
    print(f"Disjoint test split: drift_slides={len(drift_slide_ids)} eval_slides={len(eval_slide_ids)}", flush=True)

    # Waves 0..4 from trainval_ids (same ordering by size as original E3)
    tv = sorted(range(len(trainval_ids)), key=lambda i: sizes[trainval_ids[i]])
    n_tv = len(tv)
    wave0 = [trainval_ids[i] for i in tv[:n_tv // 6]]
    body = tv[n_tv // 6:]
    steady = [[trainval_ids[i] for i in body[k * len(body) // 4:(k + 1) * len(body) // 4]] for k in range(4)]

    # Anchor mu/sd on wave0
    rng_a = np.random.default_rng(SPLIT_SEED + 5)
    Xa = np.concatenate([sd[s][rng_a.choice(len(sd[s]), size=min(8192, len(sd[s])), replace=False)] for s in wave0]).astype(np.float32)
    mu, sd_ = Xa.mean(0), Xa.std(0) + 1e-6
    del Xa

    ck = torch.load(HECBR_MODEL_PATH, map_location="cpu")
    model = HashNetV3(in_dim=ck.get("in_dim", 512), hidden=ck.get("hidden_dim", 512), bit_length=ck.get("bit_length", 64))
    model.load_state_dict(ck["state_dict"]); model.eval()

    # Encode wave0
    B_init = np.concatenate([encode_arr(model, sd[s], mu, sd_) for s in wave0])
    y_init = np.concatenate([np.full(sizes[s], sl[s], dtype=np.int64) for s in wave0])

    # Encode disjoint eval queries (300 stratified 50/50 from eval_slide_ids)
    B_ev_all = np.concatenate([encode_arr(model, sd[s], mu, sd_) for s in eval_slide_ids])
    y_ev_all = np.concatenate([np.full(sizes[s], sl[s], dtype=np.int64) for s in eval_slide_ids])
    rng_q = np.random.default_rng(SPLIT_SEED + 7)
    chosen = np.concatenate([rng_q.choice(np.flatnonzero(y_ev_all == 1), 150, replace=False),
                             rng_q.choice(np.flatnonzero(y_ev_all == 0), 150, replace=False)])
    rng_q.shuffle(chosen)
    B_eval, y_eval = B_ev_all[chosen], y_ev_all[chosen]

    regimes = {r: [B_init.copy(), y_init.copy()] for r in ["add_all", "retention", "ret_cond"]}
    rng_flow = np.random.default_rng(7)
    wave_lists = steady + [drift_slide_ids]
    budgets = [12500, 12500, 12500, 12500, 50000]

    for w_idx, (w_slides, bud) in enumerate(zip(wave_lists, budgets), 1):
        is_drift = (w_idx == 5)
        tot = sum(sizes[s] for s in w_slides)
        wc, wy = [], []
        assigned = 0
        for s in w_slides:
            if assigned >= bud: break
            sh = min(sizes[s], max(1, int(sizes[s] * bud / tot)), bud - assigned)
            idx = np.sort(rng_flow.choice(sizes[s], size=sh, replace=False))
            wc.append(encode_arr(model, sd[s][idx], mu, sd_))
            wy.append(np.full(sh, sl[s], dtype=np.int64))
            assigned += sh
        wc, wy = np.concatenate(wc), np.concatenate(wy)
        for reg in ["add_all", "retention", "ret_cond"]:
            bc, by = regimes[reg]
            if reg == "add_all":
                bc, by = np.concatenate([bc, wc]), np.concatenate([by, wy])
            else:
                seen = set((int(bc[i]), int(by[i])) for i in range(len(bc)))
                keep_c, keep_y = [], []
                for j in range(len(wc)):
                    k = (int(wc[j]), int(wy[j]))
                    if k not in seen:
                        seen.add(k); keep_c.append(int(wc[j])); keep_y.append(int(wy[j]))
                bc = np.concatenate([bc, np.array(keep_c, dtype=np.uint64)])
                by = np.concatenate([by, np.array(keep_y, dtype=np.int64)])
                if reg == "ret_cond":
                    bc, by = condense_r0_by_label(bc, by)
            regimes[reg] = [bc, by]
            idx_h = HeCBRIndex(64); idx_h.build(bc)
            lats, res = benchmark_queries(idx_h.query, B_eval, 10)
            f1 = macro_f1(y_eval, cbr_predict(by, [r[0] for r in res]))
            print(f"Wave {w_idx} ({DRIFT if is_drift else steady}) | {reg:9s} | base={len(bc):6d} | F1={f1:.4f} | lat={aggregate_latencies(lats)[median_ms]:.2f}ms", flush=True)

if __name__ == "__main__":
    main()
