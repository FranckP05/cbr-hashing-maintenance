"""E3 drift corrigé — split strictement disjoint des 40 lames de test.

- 25 lames « dérive » (vague 5) / 15 lames « évaluation » disjointes.
- Vagues 1..4 « steady » construites sur trainval (jamais test).
- Sauvegarde : results_05_e3_drift_fixed.csv, manifest_05_e3.json,
  logs/05_e3_drift_fixed.log (via tee côté shell).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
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
            x = torch.tensor((X[i:i + bs] - mu) / sd, dtype=torch.float32)
            out.append((model(x) >= 0).numpy())
    return to_u64(np.concatenate(out).astype(np.uint8))


def condense_r0_by_label(codes_u64, y):
    dt = np.dtype([("c", np.uint64), ("y", np.int64)])
    pairs = np.empty(len(codes_u64), dtype=dt)
    pairs["c"] = codes_u64
    pairs["y"] = y
    _, first_idx = np.unique(pairs, return_index=True)
    first_idx.sort()
    return codes_u64[first_idx], y[first_idx]


def counts_by_label(y):
    return int(np.sum(y == 0)), int(np.sum(y == 1))


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    sd, sl = load_slides()
    sids = sorted(sl.keys())
    base_ids, val_ids, test_ids = split_slides(sids, sl, seed=SPLIT_SEED)
    trainval_ids = base_ids + val_ids
    sizes = {sid: int(sd[sid].shape[0]) for sid in sids}

    # Strictly disjoint split of the 40 test_ids: 25 slides for wave 5 (drift),
    # 15 slides for eval. Preserve explicit IDs and label counts.
    rng_sp = np.random.default_rng(SPLIT_SEED + 99)
    t_pos = [s for s in test_ids if sl[s] == 1]
    t_neg = [s for s in test_ids if sl[s] == 0]
    rng_sp.shuffle(t_pos)
    rng_sp.shuffle(t_neg)
    n_p_eval = max(1, round(len(t_pos) * 15 / len(test_ids)))
    n_n_eval = max(1, 15 - n_p_eval)
    eval_slide_ids = sorted(t_pos[:n_p_eval] + t_neg[:n_n_eval])
    drift_slide_ids = sorted(t_pos[n_p_eval:] + t_neg[n_n_eval:])
    assert set(eval_slide_ids).isdisjoint(set(drift_slide_ids))
    assert set(eval_slide_ids).isdisjoint(set(trainval_ids))
    assert set(drift_slide_ids).isdisjoint(set(trainval_ids))
    print(
        f"Disjoint test split: drift_slides={len(drift_slide_ids)} "
        f"(pos={sum(sl[s] for s in drift_slide_ids)}, neg={len(drift_slide_ids) - sum(sl[s] for s in drift_slide_ids)}) "
        f"eval_slides={len(eval_slide_ids)} "
        f"(pos={sum(sl[s] for s in eval_slide_ids)}, neg={len(eval_slide_ids) - sum(sl[s] for s in eval_slide_ids)})",
        flush=True,
    )
    print("Eval slides: " + ", ".join(f"{s}(y={sl[s]},n={sizes[s]})" for s in eval_slide_ids), flush=True)
    print("Drift slides: " + ", ".join(f"{s}(y={sl[s]},n={sizes[s]})" for s in drift_slide_ids), flush=True)

    # Waves 0..4 from trainval_ids (same ordering by size as original E3)
    tv = sorted(range(len(trainval_ids)), key=lambda i: sizes[trainval_ids[i]])
    n_tv = len(tv)
    wave0 = [trainval_ids[i] for i in tv[: n_tv // 6]]
    body = tv[n_tv // 6:]
    steady_waves = [
        [trainval_ids[i] for i in body[k * len(body) // 4 : (k + 1) * len(body) // 4]]
        for k in range(4)
    ]

    # Anchor mu/sd on wave0
    rng_a = np.random.default_rng(SPLIT_SEED + 5)
    Xa = np.concatenate([
        sd[s][rng_a.choice(len(sd[s]), size=min(8192, len(sd[s])), replace=False)]
        for s in wave0
    ]).astype(np.float32)
    mu, sd_ = Xa.mean(0), Xa.std(0) + 1e-6
    del Xa

    ck = torch.load(HECBR_MODEL_PATH, map_location="cpu")
    model = HashNetV3(
        in_dim=ck.get("in_dim", 512),
        hidden=ck.get("hidden_dim", 512),
        bit_length=ck.get("bit_length", 64),
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()

    # Encode wave0
    B_init = np.concatenate([encode_arr(model, sd[s], mu, sd_) for s in wave0])
    y_init = np.concatenate([np.full(sizes[s], sl[s], dtype=np.int64) for s in wave0])
    print(
        f"Wave0: slides={len(wave0)} cases={len(B_init)} "
        f"class0={int((y_init == 0).sum())} class1={int((y_init == 1).sum())}",
        flush=True,
    )

    # Encode disjoint eval queries (300 stratified 50/50 from eval_slide_ids)
    B_ev_all = np.concatenate([encode_arr(model, sd[s], mu, sd_) for s in eval_slide_ids])
    y_ev_all = np.concatenate([np.full(sizes[s], sl[s], dtype=np.int64) for s in eval_slide_ids])
    rng_q = np.random.default_rng(SPLIT_SEED + 7)
    ip = np.flatnonzero(y_ev_all == 1)
    ineg = np.flatnonzero(y_ev_all == 0)
    n_pos_q = min(150, len(ip))
    n_neg_q = min(150, len(ineg))
    assert n_pos_q + n_neg_q > 0
    chosen = np.concatenate([
        rng_q.choice(ip, n_pos_q, replace=False),
        rng_q.choice(ineg, n_neg_q, replace=False),
    ])
    rng_q.shuffle(chosen)
    B_eval, y_eval = B_ev_all[chosen], y_ev_all[chosen]
    print(
        f"Eval queries: n={len(y_eval)} class0={int((y_eval == 0).sum())} "
        f"class1={int((y_eval == 1).sum())} (availability: pos={len(ip)}, neg={len(ineg)})",
        flush=True,
    )

    regimes = {r: [B_init.copy(), y_init.copy()] for r in ["add_all", "retention", "ret_cond"]}
    rng_flow = np.random.default_rng(7)
    wave_lists = steady_waves + [drift_slide_ids]
    budgets = [12500, 12500, 12500, 12500, 50000]
    wave_labels = [f"steady_{k + 1}" for k in range(4)] + ["drift_wave5"]

    assert set(drift_slide_ids).isdisjoint(set(eval_slide_ids))
    all_wave_slides = set(s for w in wave_lists for s in w)
    assert set(eval_slide_ids).isdisjoint(all_wave_slides)

    rows = []
    wave_manifest = []
    csv_path = BASE_DIR / "results_05_e3_drift_fixed.csv"

    for w_idx, (w_slides, bud) in enumerate(zip(wave_lists, budgets), 1):
        is_drift = (w_idx == 5)
        regime_label = "DRIFT" if is_drift else "steady"
        # Explicit assertion: wave 5 is the drift wave and uses only drift slides.
        if is_drift:
            assert sorted(w_slides) == sorted(drift_slide_ids)
        assert set(w_slides).isdisjoint(set(eval_slide_ids))
        tot = sum(sizes[s] for s in w_slides)
        wc, wy = [], []
        assigned = 0
        slide_records = []
        for s in w_slides:
            if assigned >= bud:
                break
            sh = min(sizes[s], max(1, int(sizes[s] * bud / tot)), bud - assigned)
            if sh <= 0:
                continue
            idx = np.sort(rng_flow.choice(sizes[s], size=sh, replace=False))
            wc.append(encode_arr(model, sd[s][idx], mu, sd_))
            wy.append(np.full(sh, sl[s], dtype=np.int64))
            assigned += sh
            slide_records.append({"slide": s, "label": int(sl[s]), "n_cases": int(sizes[s]), "sampled": int(sh)})
        wc = np.concatenate(wc)
        wy = np.concatenate(wy)
        w_c0, w_c1 = counts_by_label(wy)
        print(
            f"Wave {w_idx} ({regime_label}, budget={bud}): slides_used={len(slide_records)} "
            f"sampled_actual={len(wc)} (requested={bud}, class0={w_c0}, class1={w_c1})",
            flush=True,
        )
        wave_manifest.append({
            "wave": w_idx,
            "kind": regime_label,
            "budget_requested": int(bud),
            "sampled_actual": int(len(wc)),
            "sampled_class0": w_c0,
            "sampled_class1": w_c1,
            "n_slides": len(slide_records),
            "slides": slide_records,
        })

        for reg in ["add_all", "retention", "ret_cond"]:
            t_build0 = time.perf_counter()
            bc, by = regimes[reg]
            base0_before = int((by == 0).sum())
            base1_before = int((by == 1).sum())
            new_c0 = new_c1 = 0
            if reg == "add_all":
                bc, by = np.concatenate([bc, wc]), np.concatenate([by, wy])
                new_c0, new_c1 = w_c0, w_c1
            else:
                seen = set((int(bc[i]), int(by[i])) for i in range(len(bc)))
                keep_c, keep_y = [], []
                for j in range(len(wc)):
                    k = (int(wc[j]), int(wy[j]))
                    if k not in seen:
                        seen.add(k)
                        keep_c.append(int(wc[j]))
                        keep_y.append(int(wy[j]))
                        if int(wy[j]) == 0:
                            new_c0 += 1
                        else:
                            new_c1 += 1
                bc = np.concatenate([bc, np.asarray(keep_c, dtype=np.uint64)])
                by = np.concatenate([by, np.asarray(keep_y, dtype=np.int64)])
                if reg == "ret_cond":
                    bc, by = condense_r0_by_label(bc, by)
            regimes[reg] = [bc, by]
            idx_h = HeCBRIndex(64)
            idx_h.build(bc)
            build_s = time.perf_counter() - t_build0
            lats, res = benchmark_queries(idx_h.query, B_eval, 10)
            preds = cbr_predict(by, [r[0] for r in res])
            f1 = macro_f1(y_eval, preds)
            agg = aggregate_latencies(lats)
            b_c0, b_c1 = counts_by_label(by)
            row = {
                "wave": w_idx,
                "wave_kind": regime_label,
                "is_drift": bool(is_drift),
                "regime": reg,
                "base_n": int(len(bc)),
                "base_class0": b_c0,
                "base_class1": b_c1,
                "base_class0_before": base0_before,
                "base_class1_before": base1_before,
                "wave_budget_requested": int(bud),
                "wave_sampled_n": int(len(wc)),
                "wave_sampled_class0": w_c0,
                "wave_sampled_class1": w_c1,
                "wave_kept_new_n": int(new_c0 + new_c1),
                "wave_kept_new_class0": int(new_c0),
                "wave_kept_new_class1": int(new_c1),
                "eval_n": int(len(y_eval)),
                "eval_class0": int((y_eval == 0).sum()),
                "eval_class1": int((y_eval == 1).sum()),
                "f1_macro": round(float(f1), 4),
                "lat_median_ms": round(agg["median_ms"], 3),
                "lat_mean_ms": round(agg["mean_ms"], 3),
                "lat_p95_ms": round(agg["p95_ms"], 3),
                "build_and_eval_s": round(build_s, 3),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }
            rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(
                f"Wave {w_idx:2d} ({regime_label:6s}) | {reg:9s} | base={len(bc):7d} "
                f"(c0={b_c0}, c1={b_c1}) | new={new_c0 + new_c1:6d} | F1={f1:.4f} | "
                f"lat={agg['median_ms']:.2f}ms",
                flush=True,
            )

    manifest = {
        "script": str(Path(__file__).resolve()),
        "split_seed": int(SPLIT_SEED),
        "rng_test_split_seed": int(SPLIT_SEED + 99),
        "rng_anchor_seed": int(SPLIT_SEED + 5),
        "rng_query_seed": int(SPLIT_SEED + 7),
        "rng_flow_seed": 7,
        "dataset": "Camelyon16 cached 512-D SimCLR features (399 slides, 4886434 patches)",
        "n_slides_total": len(sids),
        "n_base_slides": len(base_ids),
        "n_val_slides": len(val_ids),
        "n_test_slides": len(test_ids),
        "trainval_slides": len(trainval_ids),
        "wave0_slides": len(wave0),
        "wave0_cases": int(len(B_init)),
        "wave0_class0": int((y_init == 0).sum()),
        "wave0_class1": int((y_init == 1).sum()),
        "eval_slide_ids": eval_slide_ids,
        "eval_slide_labels": {s: int(sl[s]) for s in eval_slide_ids},
        "eval_slide_sizes": {s: int(sizes[s]) for s in eval_slide_ids},
        "drift_slide_ids": drift_slide_ids,
        "drift_slide_labels": {s: int(sl[s]) for s in drift_slide_ids},
        "drift_slide_sizes": {s: int(sizes[s]) for s in drift_slide_ids},
        "eval_queries_n": int(len(y_eval)),
        "eval_queries_class0": int((y_eval == 0).sum()),
        "eval_queries_class1": int((y_eval == 1).sum()),
        "budgets_requested": budgets,
        "waves": wave_manifest,
        "checks": {
            "eval_disjoint_from_drift": bool(set(eval_slide_ids).isdisjoint(drift_slide_ids)),
            "eval_disjoint_from_all_waves": bool(set(eval_slide_ids).isdisjoint(all_wave_slides)),
            "wave5_is_drift": bool(wave_lists[4] == drift_slide_ids or sorted(wave_lists[4]) == sorted(drift_slide_ids)),
        },
        "csv": str(csv_path),
    }
    with open(BASE_DIR / "manifest_05_e3.json", "w") as fh:
        json.dump(manifest, fh, indent=2)

    # Relire le CSV depuis le disque (vérification de persistance)
    _ = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(_)} cols={list(_.columns)}", flush=True)
    print(f"Saved {BASE_DIR / 'manifest_05_e3.json'}", flush=True)
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
