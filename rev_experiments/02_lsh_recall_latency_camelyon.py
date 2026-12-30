"""Balayage rappel-latence SimHash NON centré, SANS plafond de candidats.

Protocole unifié :
- 1M base (split seeds identiques), 300 requêtes stratifiées 50/50 ;
- warmup = 3 requêtes exécutées non chronométrées pour CHAQUE méthode ;
- puis une passe chronométrée par requête (perf_counter) sur les 300 requêtes ;
- le scan linéaire exact est chronométré avec le même protocole et le même warmup ;
- SimHash utilise tous les candidats (aucun max_candidates) ;
- une ligne par configuration dans results_02_lsh_simhash.csv.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from data.loader import load_slides
from data.splitter import split_slides, build_split_matrices
from config.seeds import SPLIT_SEED
from benchmark.metrics import cbr_predict, macro_f1, mean_recall_at_k


def lat_stats(lats_ms):
    a = np.asarray(lats_ms, dtype=np.float64)
    return {
        "lat_median_ms": round(float(np.median(a)), 2),
        "lat_mean_ms": round(float(np.mean(a)), 2),
        "lat_p95_ms": round(float(np.percentile(a, 95)), 2),
    }


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    WARMUP = 3
    rows = []
    csv_path = BASE_DIR / "results_02_lsh_simhash.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    sd, sl = load_slides()
    sids = sorted(sl.keys())
    b0, bv, bt = split_slides(sids, sl, seed=SPLIT_SEED)
    X_full, y_full, _, _, X_test, y_test = build_split_matrices(
        base_ids=b0 + bv, val_ids=[], test_ids=bt,
        slide_data=sd, slide_labels=sl, normalize_l2=True,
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
    chosen = np.concatenate([
        rng_q.choice(idx_pos, 150, replace=False),
        rng_q.choice(idx_neg, 150, replace=False),
    ])
    rng_q.shuffle(chosen)
    X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
    y_eval = y_test[chosen]
    del X_test, y_test
    print(
        f"Data ready: base={len(X_base)} eval={len(X_eval)} "
        f"(c0={int((y_eval==0).sum())}, c1={int((y_eval==1).sum())}) warmup={WARMUP}",
        flush=True,
    )

    # Vérité terrain exacte L2/cosinus (produits internes, vecteurs L2-normalisés)
    t0 = time.perf_counter()
    S = X_eval @ X_base.T
    gt_idx = np.argpartition(-S, 10, axis=1)[:, :10]
    for i in range(len(X_eval)):
        gt_idx[i] = gt_idx[i][np.argsort(-S[i, gt_idx[i]])]
    del S
    print(f"Ground truth L2 top-10 built in {time.perf_counter() - t0:.1f}s", flush=True)

    # ---- Scan linéaire exact, protocole unifié ----
    def scan_query(q):
        dots = X_base @ q
        idx = np.argpartition(-dots, 10)[:10]
        idx = idx[np.argsort(-dots[idx])]
        return idx

    for i in range(WARMUP):
        _ = scan_query(X_eval[i])
    lin_lats = []
    lin_idx = []
    for i in range(len(X_eval)):
        tq = time.perf_counter()
        idx = scan_query(X_eval[i])
        lin_lats.append((time.perf_counter() - tq) * 1000.0)
        lin_idx.append(idx)
    f1_lin = macro_f1(y_eval, cbr_predict(y_base, lin_idx))
    row = {
        "method": "LinearScan", "variant": "exact_L2", "K": 0, "L": 0,
        "seed": 0, "n_base": len(X_base), "n_queries": len(X_eval),
        "warmup_queries": WARMUP, "build_s": 0.0, **lat_stats(lin_lats),
        "cand_frac_mean": 1.0, "cand_frac_p95": 1.0,
        "recall10": 1.0, "f1_macro": round(float(f1_lin), 4),
        "max_candidates_limit": "none", "truncated_queries": 0,
        "notes": "timed with same warmup/protocol; query includes full dot product + top-10 argpartition",
    }
    save_row(**row)
    print(
        f"LinearScan (1M): lat_med={row['lat_median_ms']:.2f}ms mean={row['lat_mean_ms']:.2f}ms "
        f"| Recall@10=1.0000 | F1={f1_lin:.4f}",
        flush=True,
    )

    # ---- SimHash non centré, sans plafond ----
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

        def sh_query(q):
            cands = []
            for t in range(L):
                key = int((((q @ projs[t].T) >= 0).astype(np.int64) @ powers))
                ent = lookups[t].get(key)
                if ent is not None:
                    a, b = ent
                    cands.append(orders[t][a:a + b])
            if not cands:
                return np.empty(0, dtype=np.int64), 0
            if len(cands) == 1:
                cand = cands[0]
            else:
                # Union exacte des candidats (même ensemble trié que np.unique,
                # sans concaténation ni tri de L tableaux de grande taille).
                mask = np.zeros(len(X_base), dtype=bool)
                for arr in cands:
                    mask[arr] = True
                cand = np.flatnonzero(mask)
            n_cand = len(cand)
            # Reclassement exact des candidats. Si les candidats couvrent au
            # moins la moitié de la base, le produit dense contigu évite une
            # copie avancée de X_base[cand] ; les mêmes distances exactes sont
            # ensuite restreintes aux seuls candidats.
            if n_cand * 2 >= len(X_base):
                dots = (X_base @ q)[cand]
            else:
                dots = X_base[cand] @ q
            ke = min(10, n_cand)
            if ke >= n_cand:
                o = np.argsort(-dots)
            else:
                o = np.argpartition(-dots, ke)[:ke]
            o = o[np.argsort(-dots[o])]
            return cand[o].astype(np.int64), n_cand

        for i in range(WARMUP):
            _ = sh_query(X_eval[i])
        lats, all_idx, cfracs = [], [], []
        for i in range(len(X_eval)):
            tq = time.perf_counter()
            idx, n_cand = sh_query(X_eval[i])
            lats.append((time.perf_counter() - tq) * 1000.0)
            all_idx.append(idx)
            cfracs.append(n_cand / len(X_base))
        rec = mean_recall_at_k(all_idx, gt_idx, 10)
        f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
        row = {
            "method": "SimHash", "variant": "uncentered", "K": int(K), "L": int(L),
            "seed": int(seed), "n_base": len(X_base), "n_queries": len(X_eval),
            "warmup_queries": WARMUP, "build_s": round(float(build_s), 2),
            **lat_stats(lats),
            "cand_frac_mean": round(float(np.mean(cfracs)), 4),
            "cand_frac_p95": round(float(np.percentile(cfracs, 95)), 4),
            "recall10": round(float(rec), 4), "f1_macro": round(float(f1), 4),
            "max_candidates_limit": "none", "truncated_queries": 0,
            "notes": "SimHash non centré; union exacte des candidats (masque booléen); tous les candidats rerankés exactement L2; aucun plafond; si candidats >=50% base, produit dense contigu puis restriction aux candidats (mêmes distances)",
        }
        save_row(**row)
        print(
            f"SimHash K={K:2d} L={L:2d} (uncapped): build={build_s:.1f}s "
            f"| lat_med={row['lat_median_ms']:6.2f}ms mean={row['lat_mean_ms']:6.2f}ms "
            f"| cand_frac={row['cand_frac_mean']:.4f} | Recall@10={rec:.4f} | F1={f1:.4f}",
            flush=True,
        )

    for K, L in [(8, 5), (8, 20), (12, 5), (12, 20), (12, 40), (16, 10), (16, 40), (20, 40), (24, 40)]:
        eval_simhash(K, L)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "Camelyon16 512-D L2-normalized, 1M base, 300 stratified queries",
        "split_seeds": {"split_seed": int(SPLIT_SEED), "base_seed": int(SPLIT_SEED + 11), "query_seed": int(SPLIT_SEED + 7)},
        "warmup_queries": WARMUP,
        "timing": "une passe chronometree par requete apres warmup; latence mediane/moyenne/p95",
        "variant": "SimHash non centré (hyperplans aléatoires sur vecteurs L2-normalisés non centrés)",
        "max_candidates_limit": "none (tous les candidats retournés par les tables sont rerankés)",
        "candidate_union": "masque booléen exact; identique à np.unique sur la concaténation mais sans tri",
        "rerank_optimization": "si n_candidats >= n_base/2, produit dense X_base@q puis restriction aux candidats (mêmes distances exactes, évite la copie X_base[cand])",
        "K_L_grid": "(8,5),(8,20),(12,5),(12,20),(12,40),(16,10),(16,40),(20,40),(24,40)",
        "rows_csv": str(csv_path),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    with open(BASE_DIR / "manifest_02_lsh_simhash.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Saved {BASE_DIR / 'manifest_02_lsh_simhash.json'}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
