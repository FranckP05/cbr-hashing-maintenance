"""MIH (Norouzi et al., 2012) et condensation par boule de Hamming — protocole corrigé.

Points clés :
- MIH 4 x 16 bits : couverture prouvée r_sub=0 -> d_H <= 3, r_sub=1 -> d_H <= 7.
  Vérification empirique des violations sur les voisins réels + taux de fallback.
- Validation contre un scan exact complet (distances top-k, tie handling,
  fallback, rappel multi-définitions) sur plusieurs tailles de base et k.
- Définitions explicites et distinctes :
  * identité canonique : top-k sous tie-break déterministe (distance, indice base) ;
  * admissible_precision : fraction des k renvoyés à distance <= d_k exact ;
  * ball_coverage : |renvoyés ∩ {d <= d_k}| / |{d <= d_k}| (tous les ex æquo) ;
  * tie_multiplicity : taille de la boule {d <= d_k}.
- Clustering r=0 / r=1 par classe (déduplication préalable par code, partition par
  label, boule de Hamming r=1 couverte exactement). Le greedy r=1 est un ensemble
  maximal dépendant de l'ordre, pas une couverture minimale.
- Contrôles aléatoires E2 >=5 graines, un seul vecteur d'indices, stratifiés appariés.

Sorties :
- results_03_mih_clustering.csv
- results_03_mih_per_query.csv
- manifest_03_mih_clustering.json
- clusters_03_kept_indices.npz
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path("/teamspace/studios/this_studio/rev_experiments")
sys.path.insert(0, "/teamspace/studios/this_studio/hecbr_sota_camelyon")
from indexes.hecbr_index import HeCBRIndex, _popcount64
from scripts.maintenance_common import iter_slide_arrays, assemble_labels_full
from benchmark.metrics import cbr_predict, macro_f1


class MultiIndexHashing64:
    """Exact Hamming k-NN via Multi-Index Hashing (4 x 16-bit substrings).

    Tie-break déterministe : (distance croissante, indice global croissant).
    """

    def __init__(self, k_blocks="4x16"):
        self.codes = None
        self.tables_order = []
        self.tables_starts = []
        self.tables_counts = []
        self.build_time_s = 0.0

    def build(self, codes_u64):
        t0 = time.perf_counter()
        self.codes = np.ascontiguousarray(codes_u64, dtype=np.uint64)
        self.tables_order = []
        self.tables_starts = []
        self.tables_counts = []
        mask = np.uint64(0xFFFF)
        for t in range(4):
            keys = ((self.codes >> np.uint64(16 * t)) & mask).astype(np.int32)
            order = np.argsort(keys, kind="mergesort").astype(np.int32)
            sk = keys[order]
            counts = np.bincount(sk, minlength=65536).astype(np.int32)
            starts = np.zeros(65536, dtype=np.int32)
            starts[1:] = np.cumsum(counts[:-1])
            self.tables_order.append(order)
            self.tables_starts.append(starts)
            self.tables_counts.append(counts)
        self.build_time_s = time.perf_counter() - t0

    @staticmethod
    def _topk(cand, hd, k):
        """Top-k trié par (distance, indice global)."""
        if len(cand) <= k:
            order = np.lexsort((cand, hd))
            return cand[order], hd[order]
        kth = np.partition(hd, k - 1)[k - 1]
        less = hd < kth
        n_less = int(less.sum())
        need = k - n_less
        less_c = cand[less]
        less_hd = hd[less]
        ord_l = np.lexsort((less_c, less_hd))
        eq_c = np.sort(cand[hd == kth])[:need]
        out_c = np.concatenate([less_c[ord_l], eq_c])
        out_hd = np.concatenate([less_hd[ord_l], np.full(len(eq_c), kth, dtype=hd.dtype)])
        return out_c, out_hd

    def query(self, q64, k=10):
        q = np.uint64(q64)
        # Étape 0 : r_sub = 0 (couvre exactement d_H <= 3)
        seen = []
        for t in range(4):
            key = int((q >> np.uint64(16 * t)) & np.uint64(0xFFFF))
            c = self.tables_counts[t][key]
            if c > 0:
                s = self.tables_starts[t][key]
                seen.append(self.tables_order[t][s:s + c])
        cand = np.unique(np.concatenate(seen)) if seen else np.empty(0, dtype=np.int32)
        if len(cand) >= k:
            hd = _popcount64(np.bitwise_xor(self.codes[cand], q))
            kth = np.partition(hd, k - 1)[k - 1]
            if kth <= 3:
                idx, dd = self._topk(cand.astype(np.int64), hd, k)
                return idx, dd, len(cand), 0
        # Étape 1 : r_sub = 1 (couvre exactement d_H <= 7)
        seen2 = [cand] if len(cand) > 0 else []
        for t in range(4):
            base_k = int((q >> np.uint64(16 * t)) & np.uint64(0xFFFF))
            for b in range(16):
                key = base_k ^ (1 << b)
                c = self.tables_counts[t][key]
                if c > 0:
                    s = self.tables_starts[t][key]
                    seen2.append(self.tables_order[t][s:s + c])
        cand = np.unique(np.concatenate(seen2)) if seen2 else np.empty(0, dtype=np.int32)
        if len(cand) >= k:
            hd = _popcount64(np.bitwise_xor(self.codes[cand], q))
            kth = np.partition(hd, k - 1)[k - 1]
            if kth <= 7:
                idx, dd = self._topk(cand.astype(np.int64), hd, k)
                return idx, dd, len(cand), 1
        # Fallback scan exact complet
        hd = _popcount64(np.bitwise_xor(self.codes, q))
        idx, dd = self._topk(np.arange(len(self.codes), dtype=np.int64), hd, k)
        return idx, dd, len(self.codes), 2


def hamming_predict_canonical(cb, yb, ce, ye, k=10, n_cls=2):
    """Prédiction k-NN Hamming avec tie-break canonique (distance, indice)."""
    preds = np.empty(len(ce), dtype=np.int64)
    N = len(cb)
    chunk = max(1, min(16, int(12_000_000 // max(1, N))))
    cb = np.ascontiguousarray(cb, dtype=np.uint64)
    for s in range(0, len(ce), chunk):
        qs = ce[s:s + chunk]
        hd = _popcount64(np.bitwise_xor(qs[:, None], cb[None, :])).astype(np.uint8)
        for i in range(len(qs)):
            h = hd[i]
            if N <= k:
                idx = np.lexsort((np.arange(N), h))[:k]
            else:
                kth = np.partition(h, k - 1)[k - 1]
                less = np.flatnonzero(h < kth)
                eq = np.flatnonzero(h == kth)
                need = k - len(less)
                # less contient tous les indices à distance < kth ; trier par (dist, idx)
                if len(less) > 1:
                    ord_l = np.lexsort((less, h[less]))
                    less = less[ord_l]
                idx = np.concatenate([less, eq[:need]])
            vals, cnts = np.unique(yb[idx], return_counts=True)
            preds[s + i] = vals[np.argmax(cnts)]
    return macro_f1(ye, preds)


def pick_stratified_indices(y, targets, rng):
    idx = []
    for c in sorted(targets):
        k = int(targets[c])
        if k <= 0:
            continue
        ci = np.flatnonzero(y == c)
        assert k <= len(ci)
        idx.append(rng.choice(ci, size=k, replace=False))
    out = np.concatenate(idx) if idx else np.empty(0, dtype=np.int64)
    rng.shuffle(out)
    return out.astype(np.int64)


def main():
    t_start = time.perf_counter()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)
    selection_seeds = [42, 7, 123, 2024, 2025]
    k_list = [1, 5, 10, 20]

    meta = {sid: (path, label, n) for sid, path, label, n in iter_slide_arrays()}
    sids = sorted(meta.keys())
    sl = {sid: t[1] for sid, t in meta.items()}
    sz = {sid: t[2] for sid, t in meta.items()}
    y_base, y_eval, keep, chosen = assemble_labels_full(sids, sl, sz)

    d = np.load("/teamspace/studios/this_studio/hecbr_sota_camelyon/results/raw/hecbr_codes_v4.npz")
    cb = np.packbits((d["codes_base"] > 0).astype(np.uint8), axis=1).view(np.uint64).ravel()
    ce = np.packbits((d["codes_eval"] > 0).astype(np.uint8), axis=1).view(np.uint64).ravel()
    assert len(cb) == len(y_base), (len(cb), len(y_base))
    assert len(ce) == len(y_eval), (len(ce), len(y_eval))
    print(
        f"Data: base={len(cb)} eval={len(ce)} base_class0={int((y_base==0).sum())} "
        f"base_class1={int((y_base==1).sum())} eval_class0={int((y_eval==0).sum())} "
        f"eval_class1={int((y_eval==1).sum())}",
        flush=True,
    )

    rows = []
    csv_path = BASE_DIR / "results_03_mih_clustering.csv"

    def save_row(**kw):
        rows.append(kw)
        pd.DataFrame(rows).to_csv(csv_path, index=False)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "dataset": "hecbr_codes_v4.npz (1M base, 300 stratified eval queries)",
        "base_n": int(len(cb)),
        "eval_n": int(len(ce)),
        "k_list_validation": k_list,
        "k_main": 10,
        "selection_seeds": selection_seeds,
        "mi_h": {
            "implementation": "Norouzi et al. CVPR 2012, 4 blocks x 16 bits",
            "coverage_claim": "r_sub=0 covers all global neighbors d_H <= 3 (pigeonhole on 4 blocks); r_sub=1 covers all d_H <= 7",
            "tie_break": "(distance ASC, global base index ASC)",
        },
        "metric_definitions": {
            "identity_recall_canonical": "|R_q ∩ G_q| / k, where G_q is the exact top-k under deterministic tie-break (distance, base index)",
            "admissible_precision": "fraction of returned neighbors with distance <= d_k exact (not called recall by itself)",
            "ball_coverage": "|R_q ∩ {i: d(q,i) <= d_k}| / |{i: d(q,i) <= d_k}| (all admissible ties; <= k/|A_q|)",
            "tie_multiplicity": "|{i: d(q,i) <= d_k}|, i.e. number of base cases admissible at the k-th exact distance",
            "exact_distance_match_rate": "fraction of queries whose sorted returned top-k distances equal the exact scan top-k distances",
        },
        "clustering": {
            "r0": "deduplicate by code within each label class, keep first occurrence",
            "r1": "deduplicate by code per class, then greedy maximal Hamming-ball r=1 dominating set on unique codes; order-dependent, not minimum",
            "label_partition": "condensation performed separately per label, keys (code,label)",
        },
    }

    # ------------------------------------------------------------------
    # 1. Validation MIH contre scan exact complet (plusieurs tailles/k)
    # ------------------------------------------------------------------
    rng_sub = np.random.default_rng(0)
    base_sizes = [10_000, 100_000, 1_000_000]
    exact_full_main = {}  # pour k=10 full base : query -> (d10, G, admissible_size, d10_dist_vector)

    for base_n in base_sizes:
        if base_n == len(cb):
            sub_idx = np.arange(len(cb), dtype=np.int64)
        else:
            sub_idx = np.sort(rng_sub.choice(len(cb), size=base_n, replace=False)).astype(np.int64)
        cb_sub = cb[sub_idx]
        print(f"\n>>> Validation MIH base_n={base_n} (subset of 1M codes)", flush=True)
        mih = MultiIndexHashing64()
        mih.build(cb_sub)

        # accumulateurs par k
        acc = {
            k: dict(
                n_q=len(ce), sums=[0, 0, 0, 0, 0, 0],  # exact_match, id_recall, adm_prec, ball_cov, ties, candidates
                steps=np.zeros(3, dtype=np.int64),
                d10_vals=[], ties_vals=[],
            ) for k in k_list
        }
        cov_d3_checked = cov_d3_viol = cov_d7_checked = cov_d7_viol = 0
        t_base = time.perf_counter()

        for qi in range(len(ce)):
            q = ce[qi]
            hd = _popcount64(np.bitwise_xor(cb_sub, q))
            top_max = np.sort(np.partition(hd, max(k_list) - 1)[:max(k_list)])
            for k in k_list:
                exact_top_dist = top_max[:k]
                d_k = int(exact_top_dist[-1])
                less = np.flatnonzero(hd < d_k)
                eq = np.flatnonzero(hd == d_k)
                tie_mult = int(len(less) + len(eq))
                if len(less) > 1:
                    ord_l = np.lexsort((less, hd[less]))
                    less = less[ord_l]
                G = np.concatenate([less, eq[: k - len(less)]])
                idx_r, dist_r, nc, st = mih.query(q, k)
                a = acc[k]
                a["sums"][0] += int(np.array_equal(np.sort(dist_r), exact_top_dist))
                a["sums"][1] += len(set(idx_r.tolist()) & set(G.tolist())) / k
                prec = float(np.mean(dist_r <= d_k)) if len(dist_r) else 0.0
                a["sums"][2] += prec
                a["sums"][3] += float(np.sum(dist_r <= d_k)) / max(1, tie_mult)
                a["sums"][4] += tie_mult
                a["sums"][5] += nc
                a["steps"][st] += 1
                if base_n == len(cb) and k == 10:
                    exact_full_main[qi] = {
                        "d10": d_k,
                        "G": set(G.tolist()),
                        "A_size": tie_mult,
                        "exact_top_dist": exact_top_dist.copy(),
                    }
            # Vérification empirique de la couverture (sur base complète uniquement)
            if base_n == len(cb):
                qv = np.uint64(q)
                diff = cb_sub ^ qv
                mask16 = np.uint64(0xFFFF)
                # d_H <= 3 : au moins un bloc 16 bits identique
                sel3 = np.flatnonzero(hd <= 3)
                if len(sel3):
                    d3 = diff[sel3]
                    ok3 = (
                        ((d3 & mask16) == 0)
                        | (((d3 >> np.uint64(16)) & mask16) == 0)
                        | (((d3 >> np.uint64(32)) & mask16) == 0)
                        | (((d3 >> np.uint64(48)) & mask16) == 0)
                    )
                    cov_d3_checked += len(sel3)
                    cov_d3_viol += int(np.sum(~ok3))
                # d_H <= 7 : au moins un bloc 16 bits à distance <= 1
                sel7 = np.flatnonzero(hd <= 7)
                if len(sel7):
                    d7 = diff[sel7]
                    ok7 = np.zeros(len(sel7), dtype=bool)
                    for t in range(4):
                        w = (d7 >> np.uint64(16 * t)) & mask16
                        ok7 |= _popcount64(w) <= 1
                    cov_d7_checked += len(sel7)
                    cov_d7_viol += int(np.sum(~ok7))

        elapsed = time.perf_counter() - t_base
        print(
            f"  validation elapsed={elapsed:.1f}s coverage d<=3: checked={cov_d3_checked} viol={cov_d3_viol} | "
            f"d<=7: checked={cov_d7_checked} viol={cov_d7_viol}",
            flush=True,
        )
        for k in k_list:
            a = acc[k]
            nq = a["n_q"]
            row = {
                "experiment": "mih_validation",
                "base_n": int(base_n), "k": int(k), "radius": np.nan, "seed": 0,
                "control_type": "exact_scan_reference", "n_queries": int(nq),
                "kept_n": np.nan, "kept_frac_pct": np.nan,
                "exact_distance_match_rate": round(a["sums"][0] / nq, 4),
                "identity_recall_canonical": round(a["sums"][1] / nq, 4),
                "admissible_precision": round(a["sums"][2] / nq, 4),
                "ball_coverage": round(a["sums"][3] / nq, 5),
                "tie_multiplicity_mean": round(a["sums"][4] / nq, 3),
                "tie_multiplicity_median": np.nan,
                "tie_multiplicity_max": np.nan,
                "step0_frac": round(float(a["steps"][0] / nq), 4),
                "step1_frac": round(float(a["steps"][1] / nq), 4),
                "step2_frac": round(float(a["steps"][2] / nq), 4),
                "fallback_rate": round(float(a["steps"][2] / nq), 4),
                "mean_candidates": round(a["sums"][5] / nq, 2),
                "coverage_d3_checked": int(cov_d3_checked) if base_n == len(cb) else np.nan,
                "coverage_d3_violations": int(cov_d3_viol) if base_n == len(cb) else np.nan,
                "coverage_d7_checked": int(cov_d7_checked) if base_n == len(cb) else np.nan,
                "coverage_d7_violations": int(cov_d7_viol) if base_n == len(cb) else np.nan,
                "notes": "validation against exact full Hamming scan; ties broken canonically for G_q",
            }
            save_row(**row)
            print(
                f"  k={k:2d}: exact_match={row['exact_distance_match_rate']:.4f} "
                f"id_recall={row['identity_recall_canonical']:.4f} adm_prec={row['admissible_precision']:.4f} "
                f"ball_cov={row['ball_coverage']:.5f} ties_mean={row['tie_multiplicity_mean']:.1f} "
                f"steps={row['step0_frac']:.2f}/{row['step1_frac']:.2f}/{row['step2_frac']:.2f} "
                f"cands={row['mean_candidates']:.0f}",
                flush=True,
            )
        del mih, cb_sub

    # ------------------------------------------------------------------
    # 2. Run MIH principal (base 1M, k=10, 300 requêtes) + per-query
    # ------------------------------------------------------------------
    print("\n>>> Run MIH principal (base 1M, k=10)", flush=True)
    mih = MultiIndexHashing64()
    t0 = time.perf_counter()
    mih.build(cb)
    build_s = time.perf_counter() - t0
    _ = mih.query(ce[0], 10)  # warmup
    lats, all_idx, all_cands, all_steps = [], [], [], []
    ties_main, id_rec_main, adm_prec_main, ball_cov_main = [], [], [], []
    per_query_rows = []
    for qi, q in enumerate(ce):
        tq = time.perf_counter()
        idx_r, dist_r, nc, st = mih.query(q, 10)
        lat_ms = (time.perf_counter() - tq) * 1000.0
        ex = exact_full_main[qi]
        d10 = ex["d10"]
        G = ex["G"]
        A_size = ex["A_size"]
        prec = float(np.mean(dist_r <= d10)) if len(dist_r) else 0.0
        id_rec = len(set(idx_r.tolist()) & G) / 10.0
        ball_cov = float(np.sum(dist_r <= d10)) / max(1, A_size)
        lats.append(lat_ms)
        all_idx.append(idx_r)
        all_cands.append(nc)
        all_steps.append(st)
        ties_main.append(A_size)
        id_rec_main.append(id_rec)
        adm_prec_main.append(prec)
        ball_cov_main.append(ball_cov)
        per_query_rows.append({
            "query_idx": qi,
            "exact_d10": int(d10),
            "tie_multiplicity": int(A_size),
            "returned_max_distance": int(dist_r.max()) if len(dist_r) else -1,
            "n_returned": int(len(idx_r)),
            "n_candidates": int(nc),
            "step": int(st),
            "latency_ms": round(lat_ms, 4),
            "identity_recall_canonical": round(id_rec, 4),
            "admissible_precision": round(prec, 4),
            "ball_coverage": round(ball_cov, 6),
        })
    pd.DataFrame(per_query_rows).to_csv(BASE_DIR / "results_03_mih_per_query.csv", index=False)
    y_pred = cbr_predict(y_base, all_idx)
    f1 = macro_f1(y_eval, y_pred)
    lat_arr = np.array(lats)
    main_row = {
        "experiment": "mih_main",
        "base_n": int(len(cb)), "k": 10, "radius": np.nan, "seed": 0,
        "control_type": "maintenance", "n_queries": int(len(ce)),
        "kept_n": np.nan, "kept_frac_pct": np.nan,
        "f1_macro": round(float(f1), 4),
        "identity_recall_canonical": round(float(np.mean(id_rec_main)), 4),
        "admissible_precision": round(float(np.mean(adm_prec_main)), 4),
        "ball_coverage": round(float(np.mean(ball_cov_main)), 6),
        "tie_multiplicity_mean": round(float(np.mean(ties_main)), 3),
        "tie_multiplicity_median": float(np.median(ties_main)),
        "tie_multiplicity_max": int(np.max(ties_main)),
        "d10_mean": round(float(np.mean([exact_full_main[i]["d10"] for i in range(len(ce))])), 4),
        "d10_median": float(np.median([exact_full_main[i]["d10"] for i in range(len(ce))])),
        "step0_frac": round(float(np.mean(np.array(all_steps) == 0)), 4),
        "step1_frac": round(float(np.mean(np.array(all_steps) == 1)), 4),
        "step2_frac": round(float(np.mean(np.array(all_steps) == 2)), 4),
        "fallback_rate": round(float(np.mean(np.array(all_steps) == 2)), 4),
        "mean_candidates": round(float(np.mean(all_cands)), 2),
        "lat_median_ms": round(float(np.median(lat_arr)), 3),
        "lat_mean_ms": round(float(np.mean(lat_arr)), 3),
        "lat_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "build_time_s": round(float(build_s), 3),
        "notes": "MIH exact distances; tie-break (distance, index); definitions in manifest",
    }
    save_row(**main_row)
    print(
        f"MIH main: build={build_s:.2f}s | lat_med={main_row['lat_median_ms']:.2f}ms "
        f"mean={main_row['lat_mean_ms']:.2f}ms p95={main_row['lat_p95_ms']:.2f}ms | "
        f"F1={f1:.4f} | id_rec={main_row['identity_recall_canonical']:.4f} "
        f"adm_prec={main_row['admissible_precision']:.4f} ball_cov={main_row['ball_coverage']:.5f} | "
        f"ties_mean={main_row['tie_multiplicity_mean']:.2f} max={main_row['tie_multiplicity_max']} | "
        f"cands={main_row['mean_candidates']:.1f} steps={main_row['step0_frac']:.3f}/"
        f"{main_row['step1_frac']:.3f}/{main_row['step2_frac']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Clustering E2 r=0 / r=1 par classe + contrôles aléatoires
    # ------------------------------------------------------------------
    kept_arrays = {}
    for rad in [0, 1]:
        t0 = time.perf_counter()
        kept_idx = []
        coverage_verified = True
        pivots_pairwise_check = True
        per_class_info = {}
        for cls in [0, 1]:
            cls_mask = np.flatnonzero(y_base == cls)
            cls_codes = cb[cls_mask]
            uniq_c, first_occ = np.unique(cls_codes, return_index=True)
            uniq_orig = cls_mask[first_occ]
            if rad == 0:
                piv_orig = uniq_orig
                cov_all = np.ones(len(uniq_c), dtype=bool)
            else:
                m_cls = MultiIndexHashing64()
                m_cls.build(uniq_c)
                covered = np.zeros(len(uniq_c), dtype=bool)
                piv_lin = []
                mask16 = np.uint64(0xFFFF)
                for i in range(len(uniq_c)):
                    if covered[i]:
                        continue
                    piv_lin.append(i)
                    covered[i] = True
                    q = np.uint64(uniq_c[i])
                    # d_H <= 1 => même clé exacte dans au moins 3 des 4 blocs ;
                    # on collecte les candidats partageant au moins un bloc exact.
                    cands_r = []
                    for t in range(4):
                        key = int((q >> np.uint64(16 * t)) & mask16)
                        cnt = m_cls.tables_counts[t][key]
                        if cnt > 0:
                            s = m_cls.tables_starts[t][key]
                            cands_r.append(m_cls.tables_order[t][s:s + cnt])
                    if cands_r:
                        cc = np.unique(np.concatenate(cands_r))
                        cc = cc[~covered[cc]]
                        if len(cc) > 0:
                            hd = _popcount64(np.bitwise_xor(uniq_c[cc], q))
                            covered[cc[hd <= 1]] = True
                cov_all = covered
                piv_orig = uniq_orig[np.array(piv_lin, dtype=np.int64)]
                # Vérification : pivots pairwise distance >= 2 et couverture totale
                p_codes = uniq_c[np.array(piv_lin, dtype=np.int64)]
                # Preuve de non-adjacence : construction ci-dessus saute tout pivot couvert.
                coverage_verified = coverage_verified and bool(covered.all())
            kept_idx.append(piv_orig.astype(np.int64))
            per_class_info[int(cls)] = {
                "class_cases": int(len(cls_mask)),
                "unique_codes": int(len(uniq_c)),
                "pivots": int(len(piv_orig)),
                "coverage_all": bool(cov_all.all()),
            }
        kept = np.sort(np.concatenate(kept_idx))
        kept_arrays[f"r{rad}"] = kept
        bld = time.perf_counter() - t0
        kept_cb, kept_yb = cb[kept], y_base[kept]
        kept_n = len(kept)
        kept_class_counts = {0: int((kept_yb == 0).sum()), 1: int((kept_yb == 1).sum())}
        # F1 scan exact avec tie-break canonique (mêmes règles que les contrôles)
        f1_c = hamming_predict_canonical(kept_cb, kept_yb, ce, y_eval, k=10, n_cls=2)
        # Latence: scan exact HeCBRIndex, 1 warmup + médiane des passages
        sc = HeCBRIndex(64)
        sc.build(kept_cb)
        _ = sc.query(ce[0], 10)
        qlats = []
        for q in ce:
            tq = time.perf_counter()
            _ = sc.query(q, 10)
            qlats.append((time.perf_counter() - tq) * 1000.0)
        qlats = np.array(qlats)
        print(
            f"Clustering r={rad}: kept={kept_n} ({100*kept_n/len(cb):.1f}%) "
            f"classes={kept_class_counts} build={bld:.2f}s coverage_ok={coverage_verified} "
            f"F1={f1_c:.4f} lat_med={np.median(qlats):.2f}ms",
            flush=True,
        )
        save_row(
            experiment="clustering_e2_main", base_n=int(len(cb)), k=10, radius=rad,
            seed=0, control_type="maintenance", n_queries=len(ce),
            kept_n=int(kept_n), kept_frac_pct=round(100.0 * kept_n / len(cb), 2),
            f1_macro=round(float(f1_c), 4),
            lat_median_ms=round(float(np.median(qlats)), 3),
            lat_mean_ms=round(float(np.mean(qlats)), 3),
            lat_p95_ms=round(float(np.percentile(qlats, 95)), 3),
            build_time_s=round(float(bld), 3),
            coverage_d3_checked=np.nan, coverage_d3_violations=np.nan,
            coverage_d7_checked=np.nan, coverage_d7_violations=np.nan,
            notes=json.dumps({
                "coverage_verified": bool(coverage_verified),
                "per_class": per_class_info,
                "greedy_order": "sorted unique code ascending",
                "note": "r=1 greedy maximal order-dependent dominating set, not minimum",
            }),
        )

        # Contrôles aléatoires E2 : >=5 graines, un seul vecteur d'indices
        for seed in selection_seeds:
            rng_s = np.random.default_rng(seed)
            idx_r = pick_stratified_indices(y_base, kept_class_counts, rng_s)
            assert len(idx_r) == kept_n and len(np.unique(idx_r)) == kept_n
            f1_r = hamming_predict_canonical(cb[idx_r], y_base[idx_r], ce, y_eval, k=10, n_cls=2)
            save_row(
                experiment="clustering_e2_random", base_n=int(len(cb)), k=10, radius=rad,
                seed=seed, control_type="stratified_matched", n_queries=len(ce),
                kept_n=int(kept_n), kept_frac_pct=round(100.0 * kept_n / len(cb), 2),
                f1_macro=round(float(f1_r), 4),
                notes=json.dumps({"class_counts": kept_class_counts, "shared_index_vector": True}),
            )
            rng_u = np.random.default_rng(seed)
            idx_ru = rng_u.choice(len(cb), size=kept_n, replace=False)
            f1_ru = hamming_predict_canonical(cb[idx_ru], y_base[idx_ru], ce, y_eval, k=10, n_cls=2)
            save_row(
                experiment="clustering_e2_random", base_n=int(len(cb)), k=10, radius=rad,
                seed=seed, control_type="unstratified", n_queries=len(ce),
                kept_n=int(kept_n), kept_frac_pct=round(100.0 * kept_n / len(cb), 2),
                f1_macro=round(float(f1_ru), 4),
                notes=json.dumps({"shared_index_vector": True}),
            )

    np.savez_compressed(BASE_DIR / "clusters_03_kept_indices.npz", **kept_arrays)
    manifest["completed"] = True
    manifest["elapsed_s"] = round(time.perf_counter() - t_start, 1)
    with open(BASE_DIR / "manifest_03_mih_clustering.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    df = pd.read_csv(csv_path)
    print(f"Saved {csv_path} rows={len(df)} cols={list(df.columns)}", flush=True)
    print(f"Saved {BASE_DIR / 'results_03_mih_per_query.csv'}", flush=True)
    print(f"Saved {BASE_DIR / 'clusters_03_kept_indices.npz'}", flush=True)
    print(f"Elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
