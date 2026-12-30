"""Analyse 1 — multi-probe HeCBR sur les codes originaux hecbr_codes_v4.npz.

Objectif : reproduire la configuration multi-probe du benchmark (L=8 tables,
m=24 bits/table, rayon r=2, budget 256 buckets/table, graines 11/29/43/67/97,
300 requêtes stratifiées 50/50, k=10) et rapporter des métriques de voisinage
non ambiguës par rapport aux ex æquo exacts :

  * identité canonique : top-k exact sous départage (distance ASC, indice ASC) ;
  * précision admissible : fraction des voisins renvoyés à distance <= d_k exact ;
  * couverture de boule (tie-aware) : |R_q ∩ A_q| / |A_q| avec
    A_q = {i : d_H(q,i) <= d_k} (tous les ex æquo au 10e voisin) ;
  * multiplicité des ex æquo : |A_q| au 10e voisin ;
  * latence (médiane de 5 répétitions après warm-up, comme le benchmark) ;
  * Macro-F1 par vote majoritaire k-NN.

Sorties (dans audit_20261230/) :
  results/results_09_multiprobe_exact_reference.csv
  results/results_09_multiprobe_per_query_seed<seed>.csv
  results/results_09_multiprobe_summary.csv
  results/indices_09_multiprobe_exact_reference.npz
  results/indices_09_multiprobe_seed<seed>.npz
  manifests/manifest_09_multiprobe.json
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path("/teamspace/studios/this_studio")
BASE_DIR = ROOT / "rev_experiments" / "audit_20261230"
RESULTS_DIR = BASE_DIR / "results"
MANIFEST_DIR = BASE_DIR / "manifests"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "hecbr_sota_camelyon"))
from indexes.hecbr_index import HeCBRMultiProbeIndex, _popcount64  # noqa: E402
from scripts.maintenance_common import iter_slide_arrays, assemble_labels_full  # noqa: E402
from benchmark.metrics import cbr_predict, macro_f1  # noqa: E402
from benchmark.timing import benchmark_queries, aggregate_latencies  # noqa: E402

CODES_NPZ = ROOT / "hecbr_sota_camelyon" / "results" / "raw" / "hecbr_codes_v4.npz"
K = 10
SEEDS = [11, 29, 43, 67, 97]
MP_TABLES = 8
MP_BITS_PER_TABLE = 24
MP_RADIUS = 2
MP_BUDGET = 256
TIMING_WARMUP = 1
TIMING_REPEATS = 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def pack_bool_codes(bits: np.ndarray) -> np.ndarray:
    bits = np.ascontiguousarray(bits.astype(np.uint8))
    return np.packbits(bits, axis=1).view(np.uint64).reshape(-1)


def exact_reference(codes_u64: np.ndarray, queries_u64: np.ndarray, k: int = 10):
    """Scan exact Hamming + top-k canonique (distance, indice global)."""
    n_q = len(queries_u64)
    exact_g = np.empty((n_q, k), dtype=np.int64)
    exact_d = np.empty((n_q, k), dtype=np.int64)
    exact_dk = np.empty(n_q, dtype=np.int64)
    tie_mult = np.empty(n_q, dtype=np.int64)
    rows = []
    for qi, q in enumerate(queries_u64):
        hd = _popcount64(np.bitwise_xor(codes_u64, np.uint64(q))).astype(np.int64)
        kth = np.partition(hd, k - 1)[k - 1]
        less = np.flatnonzero(hd < kth)
        eq = np.flatnonzero(hd == kth)
        tie = int(len(less) + len(eq))
        if len(less) > 1:
            ord_l = np.lexsort((less, hd[less]))
            less = less[ord_l]
        else:
            less = less[np.lexsort((less, hd[less]))] if len(less) else less
        g = np.concatenate([less, np.sort(eq)[: k - len(less)]])
        assert len(g) == k
        gd = hd[g]
        exact_g[qi] = g
        exact_d[qi] = gd
        exact_dk[qi] = int(kth)
        tie_mult[qi] = tie
        rows.append({
            "query_idx": qi,
            "exact_d10": int(kth),
            "tie_multiplicity": tie,
            "exact_d10_mean": float(gd.mean()),
            "exact_top10_indices": ";".join(str(int(v)) for v in g),
            "exact_top10_distances": ";".join(str(int(v)) for v in gd),
        })
    return {
        "rows": rows,
        "g": exact_g,
        "d": exact_d,
        "dk": exact_dk,
        "tie": tie_mult,
    }


def main():
    t_start = time.perf_counter()
    print("=== Analyse 1 — multi-probe sur codes originaux ===", flush=True)
    print(f"Date UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Python: {sys.version.split()[0]}, numpy={np.__version__}, pandas={pd.__version__}, sklearn={sklearn.__version__}", flush=True)

    # --- 1. Codes originaux ---
    d = np.load(CODES_NPZ)
    codes_base_bool = d["codes_base"]
    codes_eval_bool = d["codes_eval"]
    assert codes_base_bool.shape == (1_000_000, 64), codes_base_bool.shape
    assert codes_eval_bool.shape == (300, 64), codes_eval_bool.shape
    codes_base = pack_bool_codes(codes_base_bool)
    codes_eval = pack_bool_codes(codes_eval_bool)
    print(f"Codes: base={codes_base.shape} eval={codes_eval.shape} dtype={codes_base.dtype}", flush=True)

    # --- 2. Labels reconstruits par le protocole du benchmark ---
    meta = {sid: (path, label, n) for sid, path, label, n in iter_slide_arrays()}
    sids = sorted(meta.keys())
    sl = {sid: t[1] for sid, t in meta.items()}
    sz = {sid: t[2] for sid, t in meta.items()}
    y_base, y_eval, keep, chosen = assemble_labels_full(sids, sl, sz)
    assert len(codes_base) == len(y_base) == 1_000_000
    assert len(codes_eval) == len(y_eval) == 300
    base_counts = {int(k): int(v) for k, v in zip(*np.unique(y_base, return_counts=True))}
    eval_counts = {int(k): int(v) for k, v in zip(*np.unique(y_eval, return_counts=True))}
    print(f"Labels: base={base_counts}, eval={eval_counts}", flush=True)
    assert base_counts == {0: 538092, 1: 461908}, base_counts
    assert eval_counts == {0: 150, 1: 150}, eval_counts

    # --- 3. Référence exacte et ex æquo ---
    t0 = time.perf_counter()
    ref = exact_reference(codes_base, codes_eval, K)
    ref_elapsed = time.perf_counter() - t0
    print(
        f"Référence exacte: {ref_elapsed:.1f}s | d10 mean={ref['dk'].mean():.3f} "
        f"tie mean={ref['tie'].mean():.3f} median={np.median(ref['tie']):.1f} "
        f"max={ref['tie'].max()}",
        flush=True,
    )

    ref_csv = RESULTS_DIR / "results_09_multiprobe_exact_reference.csv"
    pd.DataFrame(ref["rows"]).to_csv(ref_csv, index=False)
    ref_npz = RESULTS_DIR / "indices_09_multiprobe_exact_reference.npz"
    np.savez_compressed(
        ref_npz,
        exact_top10_indices=ref["g"],
        exact_top10_distances=ref["d"],
        exact_d10=ref["dk"],
        tie_multiplicity=ref["tie"],
        keep=keep.astype(np.int64),
        chosen=chosen.astype(np.int64),
        y_base=y_base.astype(np.int64),
        y_eval=y_eval.astype(np.int64),
    )

    # --- 4. Multi-probe par graine ---
    summary_rows = []
    output_files = [ref_csv, ref_npz]
    for seed in SEEDS:
        print(f"\n>>> Multi-probe seed={seed} (L={MP_TABLES}, m={MP_BITS_PER_TABLE}, r={MP_RADIUS}, budget={MP_BUDGET})", flush=True)
        index = HeCBRMultiProbeIndex(bit_length=64)
        t_build = time.perf_counter()
        index.build(
            codes_base,
            num_tables=MP_TABLES,
            bits_per_table=MP_BITS_PER_TABLE,
            radius=MP_RADIUS,
            hash_seed=seed,
        )
        build_s = time.perf_counter() - t_build

        # Mêmes conditions de chronométrage que le benchmark : warm-up 1 + 5 répétitions.
        latencies_s, results = benchmark_queries(
            lambda q, kk: index.query(q, kk, max_buckets_per_table=MP_BUDGET),
            codes_eval_bool,
            K,
            warmup=TIMING_WARMUP,
            repeats=TIMING_REPEATS,
        )
        lat_stats = aggregate_latencies(latencies_s)

        per_rows = []
        returned_padded = np.full((len(codes_eval), K), -1, dtype=np.int64)
        dist_padded = np.full((len(codes_eval), K), -1, dtype=np.int16)
        all_idx = []
        id_recs, adm_precs, ball_covs, returned_ns, exact_matches = [], [], [], [], []
        for qi, (idx_r, dist_r, nc) in enumerate(results):
            idx_r = np.asarray(idx_r, dtype=np.int64)
            dist_i = np.asarray(dist_r).astype(np.int64)
            nret = int(len(idx_r))
            if nret:
                returned_padded[qi, :nret] = idx_r
                dist_padded[qi, :nret] = dist_i.astype(np.int16)
            all_idx.append(idx_r)
            G = set(int(v) for v in ref["g"][qi])
            dk = int(ref["dk"][qi])
            tie = int(ref["tie"][qi])
            hit_g = len(set(int(v) for v in idx_r.tolist()) & G)
            id_rec = hit_g / float(K)
            prec = float(np.mean(dist_i <= dk)) if nret else 0.0
            cov = float(np.sum(dist_i <= dk)) / float(max(1, tie))
            exact_match = bool(nret == K and np.array_equal(np.sort(dist_i), ref["d"][qi]))
            id_recs.append(id_rec)
            adm_precs.append(prec)
            ball_covs.append(cov)
            returned_ns.append(nret)
            exact_matches.append(exact_match)
            per_rows.append({
                "query_idx": qi,
                "exact_d10": dk,
                "tie_multiplicity": tie,
                "n_returned": nret,
                "n_candidates": int(nc),
                "returned_indices": ";".join(str(int(v)) for v in idx_r),
                "returned_distances": ";".join(str(int(v)) for v in dist_i),
                "identity_recall_canonical": round(id_rec, 6),
                "admissible_precision": round(prec, 6),
                "ball_coverage_tie_aware": round(cov, 8),
                "exact_distance_match": exact_match,
                "latency_ms_repeat_median": round(float(latencies_s[qi] * 1000.0), 4),
                "y_true": int(y_eval[qi]),
            })
        y_pred = cbr_predict(y_base, all_idx)
        f1 = macro_f1(y_eval, y_pred)

        pq_csv = RESULTS_DIR / f"results_09_multiprobe_per_query_seed{seed}.csv"
        pd.DataFrame(per_rows).to_csv(pq_csv, index=False)
        idx_npz = RESULTS_DIR / f"indices_09_multiprobe_seed{seed}.npz"
        np.savez_compressed(
            idx_npz,
            returned_indices=returned_padded,
            returned_distances=dist_padded,
            n_candidates=np.asarray([r[2] for r in results], dtype=np.int64),
            latencies_s=np.asarray(latencies_s, dtype=np.float64),
            y_pred=np.asarray(y_pred, dtype=np.int64),
        )
        output_files.extend([pq_csv, idx_npz])

        row = {
            "experiment": "multiprobe_original_codes",
            "dataset": "hecbr_codes_v4.npz",
            "base_n": int(len(codes_base)),
            "eval_n": int(len(codes_eval)),
            "k": K,
            "seed": seed,
            "hash_seed": seed,
            "num_tables": MP_TABLES,
            "bits_per_table": MP_BITS_PER_TABLE,
            "radius": MP_RADIUS,
            "max_buckets_per_table": MP_BUDGET,
            "build_time_s": round(float(build_s), 3),
            "identity_recall_canonical": round(float(np.mean(id_recs)), 6),
            "admissible_precision": round(float(np.mean(adm_precs)), 6),
            "ball_coverage_tie_aware": round(float(np.mean(ball_covs)), 8),
            "tie_multiplicity_mean": round(float(ref["tie"].mean()), 3),
            "tie_multiplicity_median": float(np.median(ref["tie"])),
            "tie_multiplicity_max": int(ref["tie"].max()),
            "exact_distance_match_rate": round(float(np.mean(exact_matches)), 6),
            "returned_n_mean": round(float(np.mean(returned_ns)), 3),
            "returned_n_min": int(np.min(returned_ns)),
            "returned_n_max": int(np.max(returned_ns)),
            "mean_candidates": round(float(np.mean([r[2] for r in results])), 2),
            "f1_macro": round(float(f1), 6),
            **{k: round(float(v), 4) for k, v in lat_stats.items()},
        }
        summary_rows.append(row)
        print(
            f"seed={seed}: build={build_s:.2f}s | lat_med={lat_stats['median_ms']:.2f}ms "
            f"mean={lat_stats['mean_ms']:.2f} p95={lat_stats['p95_ms']:.2f} | F1={f1:.4f} | "
            f"id_rec={row['identity_recall_canonical']:.4f} adm_prec={row['admissible_precision']:.4f} "
            f"ball_cov={row['ball_coverage_tie_aware']:.5f} | ties_mean={row['tie_multiplicity_mean']:.2f} "
            f"cands={row['mean_candidates']:.0f} ret={row['returned_n_mean']:.2f}",
            flush=True,
        )
        del index
        gc.collect()

    summary_csv = RESULTS_DIR / "results_09_multiprobe_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    output_files.append(summary_csv)

    # --- 5. Manifeste ---
    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "hecbr_codes_v4.npz (codes binaires originaux 64 bits)",
        "codes_npz": str(CODES_NPZ),
        "codes_npz_sha256": sha256_file(CODES_NPZ),
        "labels_protocol": "assemble_labels_full(sids triés, split_slides seed=42, keep rng(SPLIT_SEED+11), test queries rng(SPLIT_SEED+7) stratifiées 50/50); effectifs vérifiés contre manifest_01_camelyon.json",
        "base_n": int(len(codes_base)),
        "eval_n": int(len(codes_eval)),
        "base_class_counts": base_counts,
        "eval_class_counts": eval_counts,
        "k": K,
        "seeds": SEEDS,
        "settings": {
            "index": "HeCBRMultiProbeIndex (indexes/hecbr_index.py)",
            "num_tables": MP_TABLES,
            "bits_per_table": MP_BITS_PER_TABLE,
            "radius": MP_RADIUS,
            "max_buckets_per_table": MP_BUDGET,
            "timing": f"benchmark_queries: warmup={TIMING_WARMUP}, repeats={TIMING_REPEATS}, médiane par requête (comme run_comparative_benchmark.py)",
            "f1_protocol": "vote majoritaire k-NN (cbr_predict) puis macro_f1(y_eval, y_pred) comme le benchmark",
        },
        "metric_definitions": {
            "exact_reference": "scan exact complet des 1M codes; pour chaque requête d_k est la distance exacte du 10e voisin; A_q={i:d_H(q,i)<=d_k}; G_q est le top-10 canonique sous tie-break (distance ASC, indice global ASC)",
            "identity_recall_canonical": "|R_q ∩ G_q| / k (k=10), moyenne sur les 300 requêtes; mesure l'identité des voisins canoniques, pas la couverture des ex æquo",
            "admissible_precision": "fraction des voisins effectivement renvoyés dont la distance exacte est <= d_k; 0 si aucun voisin renvoyé; ce n'est pas un rappel",
            "ball_coverage_tie_aware": "|R_q ∩ A_q| / |A_q|, moyenne sur les 300 requêtes; couvre tous les ex æquo admissibles; <= k/|A_q|",
            "tie_multiplicity": "|A_q| au 10e voisin exact (nombre de cas admissibles à distance <= d_k)",
            "exact_distance_match_rate": "fraction des requêtes dont les k distances renvoyées (triées) égalent exactement les k distances du scan exact",
            "returned_n": "nombre de voisins renvoyés par le multi-probe (<=k si peu de candidats)",
        },
        "reference_exact_elapsed_s": round(ref_elapsed, 2),
        "results": summary_rows,
        "output_files_sha256": {p.name: sha256_file(p) for p in output_files},
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        },
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "completed": True,
    }
    manifest_path = MANIFEST_DIR / "manifest_09_multiprobe.json"
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nSaved {manifest_path} et {len(output_files)} sorties; elapsed={manifest['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
