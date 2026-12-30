"""SimHash centré (variante séparée) et Cross-Polytope sans troncature effective.

Protocole unifié (identique à 02) :
- 1M base, 100 requêtes stratifiées 50/50 (comme le balayage rapide antérieur) ;
- warmup = 3 requêtes non chronométrées pour chaque méthode ;
- une passe chronométrée par requête ; scan exact L2 chronométré avec le même
  protocole et le même warmup (non centré pour CP, centré pour la variante centrée) ;
- le centrage est une variante explicitement séparée du protocole original ;
- Cross-Polytope : cap fixé à len(X_base) (1 000 000), soit aucune troncature
  possible ; le nombre de requêtes tronquées est vérifié et sauvegardé.
Sorties : results_02b_lsh_centered_cp.csv, manifest_02b_lsh_centered_cp.json.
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
from indexes.cross_polytope import CrossPolytopeLSH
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
    csv_path = BASE_DIR / "results_02b_lsh_centered_cp.csv"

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
    ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
    chosen = np.concatenate([
        rng_q.choice(ip, 50, replace=False),
        rng_q.choice(ineg, 50, replace=False),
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

    # Vérité terrain L2 non centrée
    S = X_eval @ X_base.T
    gt_idx = np.argpartition(-S, 10, axis=1)[:, :10]
    for i in range(len(X_eval)):
        gt_idx[i] = gt_idx[i][np.argsort(-S[i, gt_idx[i]])]
    del S

    # Centrage (variante séparée)
    mu = X_base.mean(axis=0, keepdims=True)
    Xb_c = (X_base - mu).astype(np.float32)
    Xb_c /= (np.linalg.norm(Xb_c, axis=1, keepdims=True) + 1e-8)
    Xe_c = ((X_eval - mu) / (np.linalg.norm(X_eval - mu, axis=1, keepdims=True) + 1e-8)).astype(np.float32)
    S_c = Xe_c @ Xb_c.T
    gt_c = np.argpartition(-S_c, 10, axis=1)[:, :10]
    for i in range(len(Xe_c)):
        gt_c[i] = gt_c[i][np.argsort(-S_c[i, gt_c[i]])]
    del S_c
    print("Ground truths built (uncentered + centered)", flush=True)

    # ---- Scans linéaires exacts (même protocole) ----
    def timed_scan(Xbase, Xeval, gt, variant, notes):
        idxs, lats = [], []
        def qfn(q):
            dots = Xbase @ q
            idx = np.argpartition(-dots, 10)[:10]
            return idx[np.argsort(-dots[idx])]
        for i in range(WARMUP):
            _ = qfn(Xeval[i])
        for i in range(len(Xeval)):
            tq = time.perf_counter()
            idx = qfn(Xeval[i])
            lats.append((time.perf_counter() - tq) * 1000.0)
            idxs.append(idx)
        f1 = macro_f1(y_eval, cbr_predict(y_base, idxs))
        rec = mean_recall_at_k(idxs, gt, 10)
        row = {
            "method": "LinearScan", "variant": variant, "K": 0, "L": 0, "P": 0,
            "seed": 0, "n_base": len(Xbase), "n_queries": len(Xeval),
            "warmup_queries": WARMUP, "build_s": 0.0, **lat_stats(lats),
            "cand_frac_mean": 1.0, "cand_frac_p95": 1.0,
            "recall10": round(float(rec), 4), "f1_macro": round(float(f1), 4),
            "max_candidates_limit": "none", "truncated_queries": 0,
            "notes": notes,
        }
        save_row(**row)
        print(
            f"LinearScan {variant}: lat_med={row['lat_median_ms']:.2f}ms "
            f"mean={row['lat_mean_ms']:.2f}ms | Recall@10={rec:.4f} | F1={f1:.4f}",
            flush=True,
        )

    timed_scan(X_base, X_eval, gt_idx, "exact_L2_uncentered", "scan exact non centré, même warmup")
    timed_scan(Xb_c, Xe_c, gt_c, "exact_L2_centered", "scan exact centré, même warmup (variante séparée)")

    # ---- SimHash centré (variante séparée) ----
    def run_simhash_centered(K, L, seed=11):
        rng = np.random.default_rng(seed)
        projs = [rng.standard_normal((K, 512)).astype(np.float32) for _ in range(L)]
        powers = (1 << np.arange(K, dtype=np.int64))
        tb = time.perf_counter()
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
                mask = np.zeros(len(Xb_c), dtype=bool)
                for arr in cands:
                    mask[arr] = True
                cand = np.flatnonzero(mask)
            n_cand = len(cand)
            dots = Xb_c[cand] @ q
            ke = min(10, n_cand)
            if ke >= n_cand:
                o = np.argsort(-dots)
            else:
                o = np.argpartition(-dots, ke)[:ke]
            o = o[np.argsort(-dots[o])]
            return cand[o].astype(np.int64), n_cand

        for i in range(WARMUP):
            _ = sh_query(Xe_c[i])
        lats, all_idx, cfracs = [], [], []
        for i in range(len(Xe_c)):
            tq = time.perf_counter()
            idx, n_cand = sh_query(Xe_c[i])
            lats.append((time.perf_counter() - tq) * 1000.0)
            all_idx.append(idx)
            cfracs.append(n_cand / len(Xb_c))
        rec = mean_recall_at_k(all_idx, gt_c, 10)
        f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
        row = {
            "method": "SimHash", "variant": "centered_separate_variant",
            "K": int(K), "L": int(L), "P": 0, "seed": int(seed),
            "n_base": len(Xb_c), "n_queries": len(Xe_c), "warmup_queries": WARMUP,
            "build_s": round(float(build_s), 2), **lat_stats(lats),
            "cand_frac_mean": round(float(np.mean(cfracs)), 4),
            "cand_frac_p95": round(float(np.percentile(cfracs, 95)), 4),
            "recall10": round(float(rec), 4), "f1_macro": round(float(f1), 4),
            "max_candidates_limit": "none", "truncated_queries": 0,
            "notes": "variante centrée (mu base, renormalisation L2); recall vs ground truth L2 centré; aucun plafond de candidats; F1 via labels base",
        }
        save_row(**row)
        print(
            f"SimHash-Centered K={K:2d} L={L:2d}: build={build_s:.1f}s "
            f"lat_med={row['lat_median_ms']:6.2f}ms mean={row['lat_mean_ms']:6.2f}ms "
            f"| cand_frac={row['cand_frac_mean']:.4f} | Recall@10={rec:.4f} | F1={f1:.4f}",
            flush=True,
        )

    for K, L in [(8, 5), (12, 5), (12, 20), (16, 10), (16, 40), (20, 40)]:
        run_simhash_centered(K, L)

    # ---- Cross-Polytope : cap = taille de base (aucune troncature possible) ----
    for K, L, P in [(1, 5, 1), (2, 10, 4), (2, 10, 16), (2, 20, 16)]:
        cp = CrossPolytopeLSH(num_hashes=K, num_tables=L, num_rotations=2, num_probes=P, hash_seed=11)
        cp.build(X_base)
        cap = len(X_base)  # toute la base au plus : aucune troncature possible

        def cp_query(q):
            idx, _, nc = cp.query(q, 10, max_candidates=cap)
            return idx, nc

        for i in range(WARMUP):
            _ = cp_query(X_eval[i])
        lats, all_idx, cfracs, ncs = [], [], [], []
        for i in range(len(X_eval)):
            tq = time.perf_counter()
            idx, nc = cp_query(X_eval[i])
            lats.append((time.perf_counter() - tq) * 1000.0)
            all_idx.append(idx)
            cfracs.append(nc / len(X_base))
            ncs.append(nc)
        truncated = int(np.sum(np.array(ncs) > cap))
        assert truncated == 0
        rec = mean_recall_at_k(all_idx, gt_idx, 10)
        f1 = macro_f1(y_eval, cbr_predict(y_base, all_idx))
        row = {
            "method": "CrossPolytope", "variant": "uncentered_no_truncation",
            "K": int(K), "L": int(L), "P": int(P), "seed": 11,
            "n_base": len(X_base), "n_queries": len(X_eval), "warmup_queries": WARMUP,
            "build_s": round(float(cp.build_time_s), 1), **lat_stats(lats),
            "cand_frac_mean": round(float(np.mean(cfracs)), 4),
            "cand_frac_p95": round(float(np.percentile(cfracs, 95)), 4),
            "recall10": round(float(rec), 4), "f1_macro": round(float(f1), 4),
            "max_candidates_limit": int(cap),
            "truncated_queries": truncated,
            "notes": "cap=len(base)=1,000,000: aucune requête ne peut être tronquée (vérifié); API exige un entier; opère sur vecteurs non centrés",
        }
        save_row(**row)
        print(
            f"CrossPolytope K={K} L={L:2d} P={P:2d}: build={cp.build_time_s:.1f}s "
            f"lat_med={row['lat_median_ms']:6.2f}ms mean={row['lat_mean_ms']:6.2f}ms "
            f"| cand_frac={row['cand_frac_mean']:.4f} | Recall@10={rec:.4f} | F1={f1:.4f} "
            f"| truncated={truncated}",
            flush=True,
        )
        del cp

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "Camelyon16 512-D L2-normalized, 1M base, 100 stratified queries",
        "split_seeds": {"split_seed": int(SPLIT_SEED), "base_seed": int(SPLIT_SEED + 11), "query_seed": int(SPLIT_SEED + 7)},
        "warmup_queries": WARMUP,
        "timing": "une passe chronometree par requete apres warmup; mediane/moyenne/p95",
        "centering_variant": "SimHash centré séparé (mu estimé sur la base, renormalisation L2); ne remplace pas la config non centrée",
        "cross_polytope_cap": "max_candidates=len(X_base)=1,000,000; aucune troncature possible; truncated_queries vérifié = 0",
        "limitations": "100 requêtes pour ce balayage rapide; ne pas prétendre à une impossibilité générale de LSH; décrire le domaine exploré",
        "rows_csv": str(csv_path),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    with open(BASE_DIR / "manifest_02b_lsh_centered_cp.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Saved {BASE_DIR / 'manifest_02b_lsh_centered_cp.json'}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
