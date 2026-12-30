"""Vérification ciblée du Recall@10 = 0.992 du run 02b (Camelyon16, L2 continu).

Objectif : reproduire exactement les deux chemins de calcul du run 02b
(1 000 000 cas de base, 100 requêtes, split seed 42, base seed 53, query seed
49, cache SimCLR Camelyon16), puis établir si les requêtes discordantes
s'expliquent par des ex æquo au 10e voisin ou par autre chose (arrondi BLAS,
indexation, divergence de requêtes).

Chemins reproduits à l'identique du script 02b :
  - référence top-10 : S = X_eval @ X_base.T (float32, SGEMM),
    gt_idx = np.argpartition(-S, 10, axis=1)[:, :10], puis tri décroissant
    des similarités de chaque ligne ;
  - scan par requête : dots = X_base @ q (float32, SGEMV),
    idx = np.argpartition(-dots, 10)[:10], puis tri décroissant.

Le top-10 canonique est calculé séparément dans l'espace L2 continu avec des
distances directes float64 sqrt(sum_j(q_j - x_j)^2) et le départage
(distance ASC, indice global ASC). Les similarités sont conservées pour
quantifier l'écart d'arrondi entre SGEMM et SGEMV.

Sorties (dans /teamspace/studios/this_studio/rev_experiments/audit_20261230/) :
  results/results_12_l2_recall10_per_query.csv
  results/results_12_l2_recall10_summary.csv
  results/results_12_l2_recall10_discordant.csv
  results/indices_12_l2_recall10.npz
  manifests/manifest_12_l2_recall10.json
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import json
import os
import pickle
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

ROOT = Path("/teamspace/studios/this_studio")
BASE_DIR = ROOT / "rev_experiments" / "audit_20261230"
RESULTS_DIR = BASE_DIR / "results"
MANIFEST_DIR = BASE_DIR / "manifests"
INDICES_DIR = BASE_DIR / "indices"
for _p in (RESULTS_DIR, MANIFEST_DIR, INDICES_DIR):
    _p.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "hecbr_sota_camelyon"))
from data.loader import load_slides  # noqa: E402
from data.splitter import split_slides, build_split_matrices  # noqa: E402
from config.seeds import SPLIT_SEED  # noqa: E402
from benchmark.metrics import cbr_predict, macro_f1, mean_recall_at_k  # noqa: E402

CACHE_FILE = ROOT / "lsh_camelyon" / "results" / "raw" / "camelyon16_slides_cache.pkl"
SPLITS_01_FILE = ROOT / "rev_experiments" / "splits_01_camelyon.npz"
MANIFEST_01_FILE = ROOT / "rev_experiments" / "manifest_01_camelyon.json"
RESULTS_02B_FILE = ROOT / "rev_experiments" / "results_02b_lsh_centered_cp.csv"
MANIFEST_02B_FILE = ROOT / "rev_experiments" / "manifest_02b_lsh_centered_cp.json"
SCRIPT_02B_FILE = ROOT / "rev_experiments" / "02b_lsh_centered_and_cp.py"

BASE_SEED = SPLIT_SEED + 11   # 53
QUERY_SEED = SPLIT_SEED + 7   # 49
N_BASE = 1_000_000
N_QUERIES = 100
K = 10
TOL_CANDIDATE_D2 = 1e-9       # marge de sélection autour du 10e/11e rang (float64)
TOL_TIE_D2 = 1e-12            # diagnostic de quasi-égalité (non utilisé pour le top-10)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def fmt_floats(values) -> str:
    return ";".join(format(float(v), ".17g") for v in np.asarray(values).ravel())


def fmt_ints(values) -> str:
    return ";".join(str(int(v)) for v in np.asarray(values).ravel())


def l2_from_d2(d2: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.asarray(d2, dtype=np.float64), 0.0))


def direct_d2(Xb64: np.ndarray, indices: np.ndarray, q64: np.ndarray) -> np.ndarray:
    """Distance L2 au carré directe en float64 entre q64 et les lignes indexées."""
    idx = np.asarray(indices, dtype=np.int64)
    diff = Xb64[idx] - q64
    return np.einsum("ij,ij->i", diff, diff, dtype=np.float64)


def main():
    t_start = time.perf_counter()
    print("=== Vérification ciblée Recall@10 = 0.992 — Camelyon16 L2 continu ===", flush=True)
    print(f"Date UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Hostname: {socket.gethostname()}", flush=True)
    print(
        f"Python: {sys.version.split()[0]}, numpy={np.__version__}, "
        f"scipy={scipy.__version__}, pandas={pd.__version__}, sklearn={sklearn.__version__}",
        flush=True,
    )
    print(f"nproc={os.cpu_count()}, env BLAS={ {k: v for k, v in os.environ.items() if any(s in k.upper() for s in ('OMP', 'BLAS', 'MKL', 'NUMEXPR', 'BLIS'))} }", flush=True)
    cfg_buf = io.StringIO()
    with contextlib.redirect_stdout(cfg_buf):
        np.show_config()
    numpy_config_text = cfg_buf.getvalue()
    print(numpy_config_text, flush=True)

    # ------------------------------------------------------------------ Inputs
    print(">>> Hachage et chargement des entrées...", flush=True)
    t0 = time.perf_counter()
    input_hashes = {}
    for path in (
        CACHE_FILE,
        SPLITS_01_FILE,
        MANIFEST_01_FILE,
        RESULTS_02B_FILE,
        MANIFEST_02B_FILE,
        SCRIPT_02B_FILE,
        ROOT / "hecbr_sota_camelyon" / "data" / "loader.py",
        ROOT / "hecbr_sota_camelyon" / "data" / "splitter.py",
        ROOT / "hecbr_sota_camelyon" / "data" / "preprocessing.py",
        ROOT / "hecbr_sota_camelyon" / "config" / "seeds.py",
        ROOT / "hecbr_sota_camelyon" / "benchmark" / "metrics.py",
    ):
        t_h = time.perf_counter()
        h = sha256_file(path)
        input_hashes[str(path)] = {
            "sha256": h,
            "bytes": int(path.stat().st_size),
        }
        print(f"    {path.name}: sha256={h} ({time.perf_counter()-t_h:.1f}s)", flush=True)
    print(f"    hachage des entrées terminé en {time.perf_counter()-t0:.1f}s", flush=True)

    # Référence agrégée attestée du run 02b
    df02b = pd.read_csv(RESULTS_02B_FILE)
    row02b = df02b[
        (df02b["method"] == "LinearScan")
        & (df02b["variant"] == "exact_L2_uncentered")
    ].iloc[0]
    expected_recall10 = float(row02b["recall10"])
    expected_f1 = float(row02b["f1_macro"])
    print(
        f"    02b LinearScan/exact_L2_uncentered: recall10={expected_recall10}, "
        f"f1_macro={expected_f1}, n_base={int(row02b['n_base'])}, n_queries={int(row02b['n_queries'])}",
        flush=True,
    )

    # Chargement du cache exactement comme 02b (load_slides)
    t0 = time.perf_counter()
    slide_data, slide_labels = load_slides()
    print(f"    cache chargé en {time.perf_counter()-t0:.1f}s: {len(slide_data)} lames", flush=True)

    sids = sorted(slide_labels.keys())
    slide_sizes = {sid: int(slide_data[sid].shape[0]) for sid in sids}
    slide_labels_copy = {sid: int(slide_labels[sid]) for sid in sids}
    total_patches = int(sum(slide_sizes.values()))
    print(f"    total patches={total_patches}", flush=True)
    assert len(sids) == 399
    assert total_patches == 4_886_434

    # Split des lames exactement comme 02b
    b0, bv, bt = split_slides(sids, slide_labels, seed=SPLIT_SEED)
    print(f"    split_slides seed={SPLIT_SEED}: base={len(b0)}, val={len(bv)}, test={len(bt)}", flush=True)
    assert (len(b0), len(bv), len(bt)) == (305, 54, 40)

    X_full, y_full, _, _, X_test, y_test = build_split_matrices(
        base_ids=b0 + bv,
        val_ids=[],
        test_ids=bt,
        slide_data=slide_data,
        slide_labels=slide_labels,
        normalize_l2=True,
    )
    del slide_data, slide_labels
    gc.collect()

    # Base 1M : rng(53), exactement comme 02b
    rng_cap = np.random.default_rng(BASE_SEED)
    keep = rng_cap.choice(X_full.shape[0], size=N_BASE, replace=False)
    split_ref = np.load(SPLITS_01_FILE)
    keep_ref = split_ref["keep"]
    keep_matches_splits_01 = bool(np.array_equal(keep, keep_ref))
    print(
        f"    keep: len={len(keep)}, dtype={keep.dtype}, "
        f"identique à splits_01_camelyon.npz['keep']={keep_matches_splits_01}",
        flush=True,
    )
    assert keep_matches_splits_01

    X_base = np.ascontiguousarray(X_full[keep], dtype=np.float32)
    y_base = np.ascontiguousarray(y_full[keep], dtype=np.int64)
    del X_full, y_full
    gc.collect()

    # Requêtes 100 : rng(49), 50 positifs + 50 négatifs, shuffle, exactement comme 02b
    rng_q = np.random.default_rng(QUERY_SEED)
    ip, ineg = np.flatnonzero(y_test == 1), np.flatnonzero(y_test == 0)
    chosen = np.concatenate([
        rng_q.choice(ip, 50, replace=False),
        rng_q.choice(ineg, 50, replace=False),
    ])
    rng_q.shuffle(chosen)
    chosen = np.asarray(chosen, dtype=np.int64)
    X_eval = np.ascontiguousarray(X_test[chosen], dtype=np.float32)
    y_eval = np.ascontiguousarray(y_test[chosen], dtype=np.int64)
    n_test_patches = int(X_test.shape[0])
    del X_test, y_test
    gc.collect()

    # Localisation des requêtes (lame de test + ligne locale) pour la traçabilité
    test_slide_sizes = [slide_sizes[sid] for sid in bt]
    test_offsets = np.concatenate([[0], np.cumsum(test_slide_sizes)]).astype(np.int64)
    assert int(test_offsets[-1]) == n_test_patches
    # X_test contient tous les patches des lames de test dans l'ordre de bt.
    query_slide_ids = []
    query_slide_rows = []
    for idx in chosen:
        pos = int(np.searchsorted(test_offsets, int(idx), side="right") - 1)
        query_slide_ids.append(str(bt[pos]))
        query_slide_rows.append(int(idx - test_offsets[pos]))
    query_slide_ids = np.asarray(query_slide_ids)
    query_slide_rows = np.asarray(query_slide_rows, dtype=np.int64)

    base_counts = {int(k): int(v) for k, v in zip(*np.unique(y_base, return_counts=True))}
    eval_counts = {int(k): int(v) for k, v in zip(*np.unique(y_eval, return_counts=True))}
    print(f"    X_base={X_base.shape} {X_base.dtype} labels={base_counts}", flush=True)
    print(f"    X_eval={X_eval.shape} {X_eval.dtype} labels={eval_counts}", flush=True)
    assert X_base.shape == (N_BASE, 512) and X_base.dtype == np.float32
    assert X_eval.shape == (N_QUERIES, 512) and X_eval.dtype == np.float32
    assert base_counts == {0: 538092, 1: 461908}
    assert eval_counts == {0: 50, 1: 50}

    data_hashes = {
        "keep": sha256_array(keep),
        "chosen_query_indices_in_X_test": sha256_array(chosen),
        "y_base": sha256_array(y_base),
        "y_eval": sha256_array(y_eval),
        "X_base_float32": sha256_array(X_base),
        "X_eval_float32": sha256_array(X_eval),
    }
    print("    hashes données: " + json.dumps(data_hashes), flush=True)

    # ------------------------------------------------------- 1) Référence matrice (SGEMM)
    print(">>> Chemin 1 : référence top-10 par S = X_eval @ X_base.T", flush=True)
    t0 = time.perf_counter()
    S = X_eval @ X_base.T
    gt_idx = np.argpartition(-S, K, axis=1)[:, :K]
    for i in range(len(X_eval)):
        gt_idx[i] = gt_idx[i][np.argsort(-S[i, gt_idx[i]])]
    gt_idx = gt_idx.astype(np.int64, copy=False)
    ref_sims = np.take_along_axis(S, gt_idx, axis=1).astype(np.float32, copy=True)
    print(f"    matrice S={S.shape} {S.dtype}; top-10 référence construit en {time.perf_counter()-t0:.2f}s", flush=True)

    # ------------------------------------------------ 2) Scan par requête (SGEMV)
    print(">>> Chemin 2 : scan exact par requête dots = X_base @ q", flush=True)
    # Les 3 premiers warmups du 02b, sans conséquence sur les résultats
    for wi in range(3):
        _dots_w = X_base @ X_eval[wi]
        _idx_w = np.argpartition(-_dots_w, K)[:K]
        _idx_w = _idx_w[np.argsort(-_dots_w[_idx_w])]
        del _dots_w, _idx_w
    scan_idx = np.empty((N_QUERIES, K), dtype=np.int64)
    scan_sims = np.empty((N_QUERIES, K), dtype=np.float32)
    # Conservé pour comparer SGEMM vs SGEMV sur les mêmes paires (400 Mo)
    scan_dots_all = np.empty((N_QUERIES, N_BASE), dtype=np.float32)
    t0 = time.perf_counter()
    scan_lats = np.empty(N_QUERIES, dtype=np.float64)
    for i in range(N_QUERIES):
        q = X_eval[i]
        tq = time.perf_counter()
        dots = X_base @ q
        scan_lats[i] = (time.perf_counter() - tq) * 1000.0
        scan_dots_all[i] = dots
        idx = np.argpartition(-dots, K)[:K]
        idx = idx[np.argsort(-dots[idx])]
        scan_idx[i] = idx
        scan_sims[i] = dots[idx]
    print(
        f"    scan 100 requêtes en {time.perf_counter()-t0:.2f}s "
        f"(med={np.median(scan_lats):.2f}ms mean={np.mean(scan_lats):.2f}ms)",
        flush=True,
    )

    # Contrôle de reproduction du Recall@10 et du F1 historiques
    scan_idx_list = [scan_idx[i] for i in range(N_QUERIES)]
    ref_idx_list = [gt_idx[i] for i in range(N_QUERIES)]
    recomputed_recall10 = float(mean_recall_at_k(scan_idx_list, gt_idx, K))
    scan_f1 = float(macro_f1(y_eval, cbr_predict(y_base, scan_idx_list)))
    ref_f1 = float(macro_f1(y_eval, cbr_predict(y_base, ref_idx_list)))
    recall_match = bool(round(recomputed_recall10, 4) == expected_recall10)
    f1_match = bool(round(scan_f1, 4) == expected_f1)
    print(
        f"    Recall@10 recalculé={recomputed_recall10:.6f} (02b={expected_recall10}, "
        f"arrondi 4 décimales identique={recall_match})",
        flush=True,
    )
    print(
        f"    Macro-F1 scan recalculé={scan_f1:.6f} (02b={expected_f1}, "
        f"arrondi 4 décimales identique={f1_match}); Macro-F1 référence={ref_f1:.6f}",
        flush=True,
    )

    # Écart d'arrondi global entre SGEMM (S) et SGEMV (scan_dots_all)
    n_diff_values = 0
    max_abs_dot_diff = 0.0
    sum_abs_dot_diff = 0.0
    for i in range(N_QUERIES):
        d = np.abs(S[i] - scan_dots_all[i])
        n_diff_values += int(np.count_nonzero(d != 0))
        max_abs_dot_diff = max(max_abs_dot_diff, float(d.max()))
        sum_abs_dot_diff += float(d.sum(dtype=np.float64))
    total_dot_values = N_QUERIES * N_BASE
    frac_diff_values = n_diff_values / float(total_dot_values)
    mean_abs_dot_diff = sum_abs_dot_diff / float(total_dot_values)
    print(
        f"    SGEMM vs SGEMV: {n_diff_values}/{total_dot_values} valeurs différentes "
        f"({frac_diff_values:.6f}), max|Δdot|={max_abs_dot_diff:.9g}, "
        f"mean|Δdot|={mean_abs_dot_diff:.9g}",
        flush=True,
    )

    # Similarités des deux chemins sur les mêmes indices H et R
    mat_sim_H = ref_sims.astype(np.float32, copy=True)
    scan_sim_H = np.take_along_axis(scan_dots_all, gt_idx, axis=1).astype(np.float32, copy=True)
    mat_sim_R = np.take_along_axis(S, scan_idx, axis=1).astype(np.float32, copy=True)
    scan_sim_R = scan_sims.astype(np.float32, copy=True)

    # Multiplicités au seuil de similarité de chaque chemin (diagnostic)
    ref_sim_eq_d10 = np.empty(N_QUERIES, dtype=np.int64)
    ref_sim_ge_d10 = np.empty(N_QUERIES, dtype=np.int64)
    scan_sim_eq_d10 = np.empty(N_QUERIES, dtype=np.int64)
    scan_sim_ge_d10 = np.empty(N_QUERIES, dtype=np.int64)
    for i in range(N_QUERIES):
        s_ref_10 = S[i, gt_idx[i, K - 1]]
        s_scan_10 = scan_dots_all[i, scan_idx[i, K - 1]]
        ref_sim_eq_d10[i] = int(np.count_nonzero(S[i] == s_ref_10))
        ref_sim_ge_d10[i] = int(np.count_nonzero(S[i] >= s_ref_10))
        scan_sim_eq_d10[i] = int(np.count_nonzero(scan_dots_all[i] == s_scan_10))
        scan_sim_ge_d10[i] = int(np.count_nonzero(scan_dots_all[i] >= s_scan_10))

    # ------------------------------------------------- 3) L2 exact continu (float64)
    print(">>> Calcul du top-10 canonique L2 exact (direct float64) et des ex æquo", flush=True)
    t0 = time.perf_counter()
    Xb64 = np.ascontiguousarray(X_base, dtype=np.float64)
    base_norm2 = np.empty(N_BASE, dtype=np.float64)
    for start in range(0, N_BASE, 100_000):
        end = min(start + 100_000, N_BASE)
        chunk = Xb64[start:end]
        base_norm2[start:end] = np.einsum("ij,ij->i", chunk, chunk, dtype=np.float64)
    print(f"    Xb64 et normes prêtes en {time.perf_counter()-t0:.2f}s", flush=True)

    ref_d2 = np.empty((N_QUERIES, K), dtype=np.float64)
    scan_d2 = np.empty((N_QUERIES, K), dtype=np.float64)
    canon_idx = np.empty((N_QUERIES, K), dtype=np.int64)
    canon_d2 = np.empty((N_QUERIES, K), dtype=np.float64)
    canon_rank11_idx = np.empty(N_QUERIES, dtype=np.int64)
    canon_rank11_d2 = np.empty(N_QUERIES, dtype=np.float64)
    ball_size_exact = np.empty(N_QUERIES, dtype=np.int64)
    n_equal_exact = np.empty(N_QUERIES, dtype=np.int64)
    ball_size_tol = np.empty(N_QUERIES, dtype=np.int64)
    n_equal_tol = np.empty(N_QUERIES, dtype=np.int64)
    canon_cand_n = np.empty(N_QUERIES, dtype=np.int64)
    q_norm2_arr = np.empty(N_QUERIES, dtype=np.float64)

    t0 = time.perf_counter()
    for i in range(N_QUERIES):
        q64 = X_eval[i].astype(np.float64)
        q_norm2 = float(np.dot(q64, q64))
        q_norm2_arr[i] = q_norm2
        dots64 = Xb64 @ q64
        d2_approx = base_norm2 + q_norm2 - 2.0 * dots64

        ref_d2[i] = direct_d2(Xb64, gt_idx[i], q64)
        scan_d2[i] = direct_d2(Xb64, scan_idx[i], q64)

        kth10 = np.partition(d2_approx, K - 1)[K - 1]
        kth11 = np.partition(d2_approx, K)[K]
        threshold = max(float(kth10), float(kth11)) + TOL_CANDIDATE_D2
        cand = np.flatnonzero(d2_approx <= threshold)
        diffc = Xb64[cand] - q64
        d2c = np.einsum("ij,ij->i", diffc, diffc, dtype=np.float64)
        order = np.lexsort((cand, d2c))
        cand_sorted = cand[order]
        d2_sorted = d2c[order]
        assert len(cand_sorted) > K
        canon_idx[i] = cand_sorted[:K]
        canon_d2[i] = d2_sorted[:K]
        canon_rank11_idx[i] = cand_sorted[K]
        canon_rank11_d2[i] = d2_sorted[K]
        d10_sq = d2_sorted[K - 1]
        # Fenêtre candidat = tous les points proches du 10e/11e rang ; les
        # égalités exactes à d10 y sont nécessairement incluses (erreur formule
        # float64 << TOL_CANDIDATE_D2).
        ball_size_exact[i] = int(np.count_nonzero(d2_sorted <= d10_sq))
        n_equal_exact[i] = int(np.count_nonzero(d2_sorted == d10_sq))
        ball_size_tol[i] = int(np.count_nonzero(d2_sorted <= d10_sq + TOL_TIE_D2))
        n_equal_tol[i] = int(np.count_nonzero(np.abs(d2_sorted - d10_sq) <= TOL_TIE_D2))
        canon_cand_n[i] = len(cand_sorted)
        if (i + 1) % 10 == 0 or i == 0:
            print(
                f"    requête {i+1}/{N_QUERIES}: cand={len(cand_sorted)}, "
                f"d10={np.sqrt(d10_sq):.12g}, |A_q|={ball_size_exact[i]}, "
                f"n_eq={n_equal_exact[i]} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
    print(f"    distances exactes calculées en {time.perf_counter()-t0:.2f}s", flush=True)

    del Xb64, base_norm2
    gc.collect()

    # ------------------------------------------------------- Métriques par requête
    ref_l2 = l2_from_d2(ref_d2)
    scan_l2 = l2_from_d2(scan_d2)
    canon_l2 = l2_from_d2(canon_d2)
    rank11_l2 = l2_from_d2(canon_rank11_d2)

    per_rows = []
    for i in range(N_QUERIES):
        H = gt_idx[i]
        R = scan_idx[i]
        G = canon_idx[i]
        set_H, set_R, set_G = set(H.tolist()), set(R.tolist()), set(G.tolist())
        d10_sq = float(canon_d2[i, K - 1])
        d10_l2 = float(canon_l2[i, K - 1])
        n_ball = int(ball_size_exact[i])
        ref_in_ball = ref_d2[i] <= d10_sq
        scan_in_ball = scan_d2[i] <= d10_sq
        n_ref_in = int(np.count_nonzero(ref_in_ball))
        n_scan_in = int(np.count_nonzero(scan_in_ball))

        recall_scan_hist = len(set_R & set_H) / float(K)
        recall_ref_canon = len(set_H & set_G) / float(K)
        recall_scan_canon = len(set_R & set_G) / float(K)

        ref_l2_sorted = np.sort(ref_l2[i])
        scan_l2_sorted = np.sort(scan_l2[i])
        max_abs_l2_diff_profile = float(np.max(np.abs(ref_l2_sorted - scan_l2_sorted)))
        same_exact_l2_profile = bool(np.array_equal(np.sort(ref_d2[i]), np.sort(scan_d2[i])))
        same_exact_l2_bits = bool(np.array_equal(ref_l2_sorted, scan_l2_sorted))

        ref_only = sorted(set_H - set_R)
        scan_only = sorted(set_R - set_H)
        ref_map = {
            int(H[j]): (
                float(ref_l2[i, j]),
                float(ref_d2[i, j]),
                float(mat_sim_H[i, j]),
                float(scan_sim_H[i, j]),
            )
            for j in range(K)
        }
        scan_map = {
            int(R[j]): (
                float(scan_l2[i, j]),
                float(scan_d2[i, j]),
                float(mat_sim_R[i, j]),
                float(scan_sim_R[i, j]),
            )
            for j in range(K)
        }
        ref_only_l2 = [ref_map[idx][0] for idx in ref_only]
        scan_only_l2 = [scan_map[idx][0] for idx in scan_only]
        ref_only_d2 = [ref_map[idx][1] for idx in ref_only]
        scan_only_d2 = [scan_map[idx][1] for idx in scan_only]
        ref_only_mats = [ref_map[idx][2] for idx in ref_only]
        ref_only_scans = [ref_map[idx][3] for idx in ref_only]
        scan_only_mats = [scan_map[idx][2] for idx in scan_only]
        scan_only_scans = [scan_map[idx][3] for idx in scan_only]

        swapped_l2_abs_diff = float("nan")
        if len(ref_only_l2) == 1 and len(scan_only_l2) == 1:
            swapped_l2_abs_diff = abs(ref_only_l2[0] - scan_only_l2[0])
        swapped_all_in_ball = bool(
            all(ref_map[idx][1] <= d10_sq for idx in ref_only)
            and all(scan_map[idx][1] <= d10_sq for idx in scan_only)
        ) if (ref_only or scan_only) else True

        swapped_near_tie = bool(
            len(ref_only_d2) == 1 and len(scan_only_d2) == 1
            and abs(ref_only_d2[0] - scan_only_d2[0]) <= TOL_TIE_D2
        )

        row = {
            "query_idx": i,
            "query_test_idx": int(chosen[i]),
            "query_slide_id": str(query_slide_ids[i]),
            "query_slide_row": int(query_slide_rows[i]),
            "y_true": int(y_eval[i]),
            "query_norm": float(np.sqrt(q_norm2_arr[i])),
            "ref_top10_indices": fmt_ints(H),
            "ref_top10_l2_distances": fmt_floats(ref_l2[i]),
            "ref_top10_matrix_similarities": fmt_floats(mat_sim_H[i]),
            "ref_top10_scan_similarities_same_indices": fmt_floats(scan_sim_H[i]),
            "scan_top10_indices": fmt_ints(R),
            "scan_top10_l2_distances": fmt_floats(scan_l2[i]),
            "scan_top10_scan_similarities": fmt_floats(scan_sim_R[i]),
            "scan_top10_matrix_similarities_same_indices": fmt_floats(mat_sim_R[i]),
            "canonical_top10_indices": fmt_ints(G),
            "canonical_top10_l2_distances": fmt_floats(canon_l2[i]),
            "d10_l2_ref": float(ref_l2[i, K - 1]),
            "d10_l2_scan": float(scan_l2[i, K - 1]),
            "d10_l2_canonical": d10_l2,
            "d10_squared_canonical": d10_sq,
            "d10_similarity_matrix_ref": float(ref_sims[i, K - 1]),
            "d10_similarity_scan": float(scan_sims[i, K - 1]),
            "tie_multiplicity_ball_le_d10": n_ball,
            "n_equal_at_d10_exact": int(n_equal_exact[i]),
            "n_equal_at_d10_within_1e-12": int(n_equal_tol[i]),
            "ball_size_within_1e-12": int(ball_size_tol[i]),
            "canonical_rank11_index": int(canon_rank11_idx[i]),
            "canonical_rank11_l2": float(rank11_l2[i]),
            "canonical_rank10_rank11_margin_l2": float(rank11_l2[i] - d10_l2),
            "canonical_candidate_count": int(canon_cand_n[i]),
            "identity_recall_scan_vs_historical_top10": recall_scan_hist,
            "identity_recall_ref_vs_canonical": recall_ref_canon,
            "identity_recall_scan_vs_canonical": recall_scan_canon,
            "n_ref_in_ball": n_ref_in,
            "n_scan_in_ball": n_scan_in,
            "admissible_precision_ref": n_ref_in / float(K),
            "admissible_precision_scan": n_scan_in / float(K),
            "ball_coverage_ref_tie_aware": n_ref_in / float(max(1, n_ball)),
            "ball_coverage_scan_tie_aware": n_scan_in / float(max(1, n_ball)),
            "ref_sim_eq_d10_count": int(ref_sim_eq_d10[i]),
            "ref_sim_ge_d10_count": int(ref_sim_ge_d10[i]),
            "scan_sim_eq_d10_count": int(scan_sim_eq_d10[i]),
            "scan_sim_ge_d10_count": int(scan_sim_ge_d10[i]),
            "discordant_ref_vs_scan": bool(set_H != set_R),
            "discordant_ref_vs_canonical": bool(set_H != set_G),
            "discordant_scan_vs_canonical": bool(set_R != set_G),
            "same_exact_l2_profile_ref_scan": same_exact_l2_profile,
            "same_exact_l2_bits_ref_scan": same_exact_l2_bits,
            "max_abs_l2_diff_sorted_ref_scan": max_abs_l2_diff_profile,
            "ref_only_indices_vs_scan": fmt_ints(ref_only) if ref_only else "",
            "scan_only_indices_vs_ref": fmt_ints(scan_only) if scan_only else "",
            "ref_only_l2_vs_scan": fmt_floats(ref_only_l2) if ref_only_l2 else "",
            "scan_only_l2_vs_ref": fmt_floats(scan_only_l2) if scan_only_l2 else "",
            "ref_only_matrix_sim": fmt_floats(ref_only_mats) if ref_only_mats else "",
            "ref_only_scan_sim": fmt_floats(ref_only_scans) if ref_only_scans else "",
            "scan_only_matrix_sim": fmt_floats(scan_only_mats) if scan_only_mats else "",
            "scan_only_scan_sim": fmt_floats(scan_only_scans) if scan_only_scans else "",
            "swapped_l2_abs_diff": swapped_l2_abs_diff,
            "swapped_near_tie_1e-12": swapped_near_tie,
            "swapped_all_in_d10_ball": swapped_all_in_ball,
            "max_abs_matrix_vs_scan_sim_on_ref_list": float(np.max(np.abs(mat_sim_H[i] - scan_sim_H[i]))),
            "max_abs_matrix_vs_scan_sim_on_scan_list": float(np.max(np.abs(mat_sim_R[i] - scan_sim_R[i]))),
        }
        per_rows.append(row)

    per_df = pd.DataFrame(per_rows)
    per_csv = RESULTS_DIR / "results_12_l2_recall10_per_query.csv"
    per_df.to_csv(per_csv, index=False)

    disc_mask = (
        per_df["discordant_ref_vs_scan"]
        | per_df["discordant_ref_vs_canonical"]
        | per_df["discordant_scan_vs_canonical"]
    )
    disc_df = per_df[disc_mask].copy()
    disc_csv = RESULTS_DIR / "results_12_l2_recall10_discordant.csv"
    disc_df.to_csv(disc_csv, index=False)

    # --------------------------------------------------------------- Récapitulatif
    ref_hist = per_df["identity_recall_scan_vs_historical_top10"].to_numpy(dtype=float)
    scan_canon = per_df["identity_recall_scan_vs_canonical"].to_numpy(dtype=float)
    ref_canon = per_df["identity_recall_ref_vs_canonical"].to_numpy(dtype=float)
    ref_adm = per_df["admissible_precision_ref"].to_numpy(dtype=float)
    scan_adm = per_df["admissible_precision_scan"].to_numpy(dtype=float)
    ref_cov = per_df["ball_coverage_ref_tie_aware"].to_numpy(dtype=float)
    scan_cov = per_df["ball_coverage_scan_tie_aware"].to_numpy(dtype=float)
    n_disc_ref_scan = int(per_df["discordant_ref_vs_scan"].sum())
    n_disc_ref_canon = int(per_df["discordant_ref_vs_canonical"].sum())
    n_disc_scan_canon = int(per_df["discordant_scan_vs_canonical"].sum())
    disc_ref_scan_df = per_df[per_df["discordant_ref_vs_scan"]]

    summary = {
        "analysis": "verification_ciblee_recall10_l2_camelyon16",
        "dataset": "Camelyon16 cache SimCLR 512-D L2-normalise",
        "n_base": int(N_BASE),
        "n_queries": int(N_QUERIES),
        "k": int(K),
        "split_seed": int(SPLIT_SEED),
        "base_seed": int(BASE_SEED),
        "query_seed": int(QUERY_SEED),
        "historical_recall10_expected_02b": expected_recall10,
        "historical_recall10_recomputed": recomputed_recall10,
        "historical_recall10_rounded4_match": recall_match,
        "historical_f1_expected_02b": expected_f1,
        "historical_f1_scan_recomputed": scan_f1,
        "historical_f1_rounded4_match": f1_match,
        "historical_f1_reference_recomputed": ref_f1,
        "n_discordant_ref_vs_scan": n_disc_ref_scan,
        "n_discordant_ref_vs_canonical": n_disc_ref_canon,
        "n_discordant_scan_vs_canonical": n_disc_scan_canon,
        "n_queries_with_exact_tie_count_gt1": int((per_df["n_equal_at_d10_exact"] > 1).sum()),
        "n_queries_with_ball_gt_10": int((per_df["tie_multiplicity_ball_le_d10"] > K).sum()),
        "mean_tie_multiplicity_ball_le_d10": float(per_df["tie_multiplicity_ball_le_d10"].mean()),
        "median_tie_multiplicity_ball_le_d10": float(per_df["tie_multiplicity_ball_le_d10"].median()),
        "max_tie_multiplicity_ball_le_d10": int(per_df["tie_multiplicity_ball_le_d10"].max()),
        "mean_n_equal_at_d10_exact": float(per_df["n_equal_at_d10_exact"].mean()),
        "max_n_equal_at_d10_exact": int(per_df["n_equal_at_d10_exact"].max()),
        "mean_identity_recall_scan_vs_historical_top10": float(np.mean(ref_hist)),
        "mean_identity_recall_ref_vs_canonical": float(np.mean(ref_canon)),
        "mean_identity_recall_scan_vs_canonical": float(np.mean(scan_canon)),
        "mean_admissible_precision_ref": float(np.mean(ref_adm)),
        "mean_admissible_precision_scan": float(np.mean(scan_adm)),
        "mean_ball_coverage_ref_tie_aware": float(np.mean(ref_cov)),
        "mean_ball_coverage_scan_tie_aware": float(np.mean(scan_cov)),
        "n_discordant_ref_scan_with_same_exact_l2_profile": int(
            disc_ref_scan_df["same_exact_l2_profile_ref_scan"].sum()
        ),
        "n_discordant_ref_scan_with_different_exact_l2_profile": int(
            (~disc_ref_scan_df["same_exact_l2_profile_ref_scan"]).sum()
        ),
        "n_discordant_ref_scan_with_swapped_near_tie_1e-12": int(
            disc_ref_scan_df["swapped_near_tie_1e-12"].sum()
        ),
        "max_abs_matrix_vs_scan_sim_all_values": max_abs_dot_diff,
        "mean_abs_matrix_vs_scan_sim_all_values": mean_abs_dot_diff,
        "fraction_matrix_vs_scan_sim_values_different": frac_diff_values,
        "n_matrix_vs_scan_sim_values_different": n_diff_values,
        "n_matrix_vs_scan_sim_values_total": total_dot_values,
        "scan_latency_ms_median": float(np.median(scan_lats)),
        "scan_latency_ms_mean": float(np.mean(scan_lats)),
    }
    summary_df = pd.DataFrame([summary])
    summary_csv = RESULTS_DIR / "results_12_l2_recall10_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    # ------------------------------------------------------------------- NPZ
    npz_path = INDICES_DIR / "indices_12_l2_recall10.npz"
    np.savez_compressed(
        npz_path,
        query_test_indices=chosen.astype(np.int64),
        query_slide_ids=query_slide_ids.astype(str),
        query_slide_rows=query_slide_rows.astype(np.int64),
        y_eval=y_eval.astype(np.int64),
        ref_top10_indices=gt_idx.astype(np.int64),
        scan_top10_indices=scan_idx.astype(np.int64),
        canonical_top10_indices=canon_idx.astype(np.int64),
        ref_top10_similarity_matrix=mat_sim_H.astype(np.float32),
        ref_top10_similarity_scan=scan_sim_H.astype(np.float32),
        scan_top10_similarity_scan=scan_sim_R.astype(np.float32),
        scan_top10_similarity_matrix=mat_sim_R.astype(np.float32),
        ref_top10_d2=ref_d2,
        scan_top10_d2=scan_d2,
        canonical_top10_d2=canon_d2,
        canonical_rank11_idx=canon_rank11_idx.astype(np.int64),
        canonical_rank11_d2=canon_rank11_d2,
        ball_size_exact=ball_size_exact.astype(np.int64),
        n_equal_exact=n_equal_exact.astype(np.int64),
        ball_size_tol_1e12=ball_size_tol.astype(np.int64),
        n_equal_tol_1e12=n_equal_tol.astype(np.int64),
        canonical_candidate_count=canon_cand_n.astype(np.int64),
        query_norm2=q_norm2_arr,
        scan_latencies_ms=scan_lats,
    )

    # --------------------------------------------------------------- Manifeste
    output_files = [per_csv, summary_csv, disc_csv, npz_path]
    output_hashes = {str(p): {"sha256": sha256_file(p), "bytes": int(p.stat().st_size)} for p in output_files}

    discordant_details = []
    for _, r in disc_df.iterrows():
        discordant_details.append({
            "query_idx": int(r["query_idx"]),
            "query_test_idx": int(r["query_test_idx"]),
            "query_slide_id": str(r["query_slide_id"]),
            "discordant_ref_vs_scan": bool(r["discordant_ref_vs_scan"]),
            "discordant_ref_vs_canonical": bool(r["discordant_ref_vs_canonical"]),
            "discordant_scan_vs_canonical": bool(r["discordant_scan_vs_canonical"]),
            "ref_top10_indices": r["ref_top10_indices"],
            "scan_top10_indices": r["scan_top10_indices"],
            "canonical_top10_indices": r["canonical_top10_indices"],
            "d10_l2_ref": float(r["d10_l2_ref"]),
            "d10_l2_scan": float(r["d10_l2_scan"]),
            "d10_l2_canonical": float(r["d10_l2_canonical"]),
            "d10_squared_canonical": float(r["d10_squared_canonical"]),
            "tie_multiplicity_ball_le_d10": int(r["tie_multiplicity_ball_le_d10"]),
            "n_equal_at_d10_exact": int(r["n_equal_at_d10_exact"]),
            "n_equal_at_d10_within_1e-12": int(r["n_equal_at_d10_within_1e-12"]),
            "same_exact_l2_profile_ref_scan": bool(r["same_exact_l2_profile_ref_scan"]),
            "same_exact_l2_bits_ref_scan": bool(r["same_exact_l2_bits_ref_scan"]),
            "max_abs_l2_diff_sorted_ref_scan": float(r["max_abs_l2_diff_sorted_ref_scan"]),
            "ref_only_indices_vs_scan": r["ref_only_indices_vs_scan"],
            "scan_only_indices_vs_ref": r["scan_only_indices_vs_ref"],
            "ref_only_l2_vs_scan": r["ref_only_l2_vs_scan"],
            "scan_only_l2_vs_ref": r["scan_only_l2_vs_ref"],
            "ref_only_matrix_sim": r["ref_only_matrix_sim"],
            "ref_only_scan_sim": r["ref_only_scan_sim"],
            "scan_only_matrix_sim": r["scan_only_matrix_sim"],
            "scan_only_scan_sim": r["scan_only_scan_sim"],
            "swapped_l2_abs_diff": None if pd.isna(r["swapped_l2_abs_diff"]) else float(r["swapped_l2_abs_diff"]),
            "swapped_near_tie_1e-12": bool(r["swapped_near_tie_1e-12"]),
            "swapped_all_in_d10_ball": bool(r["swapped_all_in_d10_ball"]),
            "identity_recall_scan_vs_historical_top10": float(r["identity_recall_scan_vs_historical_top10"]),
            "identity_recall_ref_vs_canonical": float(r["identity_recall_ref_vs_canonical"]),
            "identity_recall_scan_vs_canonical": float(r["identity_recall_scan_vs_canonical"]),
            "admissible_precision_ref": float(r["admissible_precision_ref"]),
            "admissible_precision_scan": float(r["admissible_precision_scan"]),
            "ball_coverage_ref_tie_aware": float(r["ball_coverage_ref_tie_aware"]),
            "ball_coverage_scan_tie_aware": float(r["ball_coverage_scan_tie_aware"]),
        })

    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "dataset": "Camelyon16 cache SimCLR 512-D, 399 lames, 4 886 434 patches",
        "input_files": input_hashes,
        "input_reference_02b": {
            "caveat": "Le run 02b n'a archivé que les agrégats (Recall@10=0.992, Macro-F1=0.5385), pas les listes top-10 par requête ni les vecteurs de requêtes. Les deux chemins sont donc reconstruits par le code exact de 02b et validés par égalité des agrégats arrondis à 4 décimales.",
            "expected_recall10": expected_recall10,
            "expected_f1_macro": expected_f1,
            "recomputed_recall10": recomputed_recall10,
            "recomputed_scan_f1_macro": scan_f1,
            "recomputed_reference_f1_macro": ref_f1,
            "recall10_rounded4_match": recall_match,
            "f1_rounded4_match": f1_match,
        },
        "protocol": {
            "split_seeds": {"split_seed": SPLIT_SEED, "base_seed": BASE_SEED, "query_seed": QUERY_SEED},
            "slide_split": "split_slides(sorted(slide_labels), slide_labels, seed=42) -> 305 base / 54 val / 40 test; base_ids=b0+bv",
            "features": "build_split_matrices(..., normalize_l2=True): L2 par ligne en float32 sur les patches du cache, ordre des lames et des lignes inchangé",
            "base_selection": "rng(53).choice(X_full.shape[0], 1_000_000, replace=False); X_base = X_full[keep]",
            "query_selection": "rng(49): choice(y_test==1, 50) puis choice(y_test==0, 50), concaténation puis shuffle; X_eval = X_test[chosen]",
            "reference_matrix_path": "S = X_eval @ X_base.T (float32, SGEMM); gt_idx = np.argpartition(-S, 10, axis=1)[:, :10]; chaque ligne triée par np.argsort(-S[i, gt_idx[i]])",
            "scan_path": "pour chaque requête q: dots = X_base @ q (float32, SGEMV); idx = np.argpartition(-dots, 10)[:10]; idx trié par np.argsort(-dots[idx])",
            "warmup_scan": "3 warmups comme 02b, sans effet sur les résultats",
            "canonical_exact_l2": "distance L2 continue directe en float64: d(q,x)=sqrt(sum_j(float64(q_j)-float64(x_j))^2) sur les lignes float32 stockées; top-10 trié par (d ASC, indice global ASC)",
            "candidate_window": "pour chaque requête, distances au carré approchées float64 = ||q||^2 + ||x||^2 - 2 q·x (dgemv float64) pour écarter les points loin du 10e/11e rang (marge 1e-9 en d²), puis distances directes float64 sur la fenêtre; la fenêtre contient au moins 11 points et tous les ex æquo au 10e rang",
            "tie_definitions": {
                "d10_exact": "distance L2 exacte du 10e voisin canonique G_q",
                "ball_Aq": "{i in base: d_exact(q,i) <= d10_exact}; tie_multiplicity_ball_le_d10 = |A_q| (tous les points admissibles au seuil d10)",
                "n_equal_at_d10_exact": "nombre de points de base dont la distance L2 exacte (float64 directe) est égale à d10_exact",
                "n_equal_at_d10_within_1e-12": "diagnostic de quasi-égalité: |d²-d10²| <= 1e-12 (non utilisé pour le top-10 canonique)",
                "path_similarity_ties": "comptages séparés des égalités de similarités float32 SGEMM et SGEMV au 10e rang",
            },
            "metric_definitions": {
                "historical_top10_Hq": "top-10 du chemin matrice de 02b, utilisé comme référence historique pour Recall@10",
                "scan_top10_Rq": "top-10 du scan par requête (retour de LinearScan 02b)",
                "identity_recall_scan_vs_historical_top10": "|R_q ∩ H_q| / 10, moyenne sur les 100 requêtes; c'est le Recall@10 du run 02b",
                "identity_recall_ref_vs_canonical": "|H_q ∩ G_q| / 10",
                "identity_recall_scan_vs_canonical": "|R_q ∩ G_q| / 10",
                "admissible_precision_ref/scan": "fraction des 10 voisins du chemin dont d_exact <= d10_exact (0 si aucun)",
                "ball_coverage_ref/scan_tie_aware": "|chemin_q ∩ A_q| / |A_q|",
                "same_exact_l2_profile_ref_scan": "les multisets triés des 10 distances L2 exactes de H_q et R_q sont égaux bit à bit (float64)",
                "swapped_near_tie_1e-12": "pour un échange 1-pour-1 H_q/R_q, écart des d² exacts des deux indices échangés <= 1e-12",
                "discordant_ref_vs_scan": "ensembles d'indices H_q et R_q différents",
            },
            "rounding_diagnostic": "comparaison élément par élément de S (SGEMM) et du produit par requête X_base@q (SGEMV) sur les 100×1 000 000 paires, et valeurs des similarités des deux chemins pour les indices échangés",
        },
        "data_checks": {
            "n_slides": len(sids),
            "n_patches_total": total_patches,
            "test_slides": list(bt),
            "test_slide_sizes": dict(zip(bt, test_slide_sizes)),
            "base_label_counts": {str(k): v for k, v in base_counts.items()},
            "eval_label_counts": {str(k): v for k, v in eval_counts.items()},
            "keep_matches_splits_01": keep_matches_splits_01,
            "array_hashes_sha256": data_hashes,
        },
        "summary": summary,
        "discordant_details": discordant_details,
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "blas_env": {k: v for k, v in os.environ.items() if any(s in k.upper() for s in ("OMP", "BLAS", "MKL", "NUMEXPR", "BLIS"))},
            "numpy_show_config": numpy_config_text,
        },
        "outputs_sha256": output_hashes,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "completed": True,
    }
    manifest_path = MANIFEST_DIR / "manifest_12_l2_recall10.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"    manifest={manifest_path} sha256={sha256_file(manifest_path)}", flush=True)

    print("\n=== RÉSUMÉ ===", flush=True)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k}: {v:.12g}", flush=True)
        else:
            print(f"{k}: {v}", flush=True)
    print("\n=== REQUÊTES DISCORDANTES ===", flush=True)
    for d in discordant_details:
        print(json.dumps(d, ensure_ascii=False), flush=True)
    print(f"\nSaved {per_csv} rows={len(per_df)}", flush=True)
    print(f"Saved {summary_csv}", flush=True)
    print(f"Saved {disc_csv} rows={len(disc_df)}", flush=True)
    print(f"Saved {npz_path} ({npz_path.stat().st_size} octets)", flush=True)
    print(f"Elapsed total: {time.perf_counter()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
