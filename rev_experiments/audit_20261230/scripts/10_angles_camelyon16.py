"""Analyse 2 — angles SimHash sur Camelyon16 (protocole 07_audit_m3_angles_rho.py).

Le protocole M3 est appliqué aux embeddings Camelyon16 (512-D SimCLR, 399 lames,
4 886 434 patches dans le cache pickle utilisé par le benchmark) :

  - univers : les 4 886 434 patches, concaténés par ordre lexicographique des
    identifiants de lames, lignes dans l'ordre du cache ;
  - tirage sans remise de 20 300 indices avec np.random.default_rng(42).choice ;
    les 300 premiers sont les requêtes, les 20 000 suivants la base (disjoints) ;
  - deux variantes : non centré = L2 par ligne ; centré = soustraction de la
    moyenne globale des 4 886 434 patches puis L2 par ligne ;
  - 1-NN et top-10 par similarité cosinus exacte (produit matriciel Q @ B.T),
    angle moyen des 10 voisins ;
  - paires aléatoires : 20 000 paires uniformes distinctes dans tout le corpus,
    graines 42, 7, 123, 2024, 99, détail par graine sauvegardé ;
  - rho = ln(1 - theta_top10/180) / ln(1 - theta_random/180).

Sorties (dans audit_20261230/) :
  results/results_10_angles_camelyon16.csv
  results/results_10_query_angles.csv
  results/results_10_random_pairs_seed<ps>.csv
  indices/indices_10_sampling.npz
  indices/indices_10_theta_sample.npz  (échantillon des coordonnées moyenne/features)
  manifests/manifest_10_angles_camelyon16.json
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import pickle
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
INDICES_DIR = BASE_DIR / "indices"
for p in (RESULTS_DIR, MANIFEST_DIR, INDICES_DIR):
    p.mkdir(parents=True, exist_ok=True)

CACHE_FILE = ROOT / "lsh_camelyon" / "results" / "raw" / "camelyon16_slides_cache.pkl"

SPLIT_SEED = 42
N_QUERIES = 300
N_BASE = 20000
PAIR_SEEDS = (42, 7, 123, 2024, 99)
N_PAIRS = 20000
K = 10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def angle_deg(cos: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def rho_from_angles(theta_top10_deg: float, theta_random_deg: float) -> float:
    p_top = 1.0 - theta_top10_deg / 180.0
    p_rand = 1.0 - theta_random_deg / 180.0
    return float(np.log(p_top) / np.log(p_rand))


def extract_rows(slide_data, order, offsets, indices):
    """Extrait des lignes (ordre demandé) depuis le dict de tableaux par lame."""
    indices = np.asarray(indices, dtype=np.int64)
    uniq, inv = np.unique(indices, return_inverse=True)
    tmp = np.empty((len(uniq), 512), dtype=np.float32)
    for sid, start, end in zip(order, offsets[:-1], offsets[1:]):
        lo = int(np.searchsorted(uniq, start, side="left"))
        hi = int(np.searchsorted(uniq, end, side="left"))
        if hi > lo:
            local = uniq[lo:hi] - start
            tmp[lo:hi] = slide_data[sid][local]
    return tmp[inv]


def evaluate_variant(X_raw, mean_vec, center: bool, split_idx, pair_indices_by_seed, name="Camelyon16"):
    """Protocole identique à 07_audit_m3_angles_rho.py.evaluate."""
    X = X_raw.astype(np.float32) - mean_vec if center else X_raw.astype(np.float32)
    Xn_sel = l2_normalize(X)

    q_idx, b_idx = split_idx[:N_QUERIES], split_idx[N_QUERIES:]
    Q, B = Xn_sel[:N_QUERIES], Xn_sel[N_QUERIES:]
    S = Q @ B.T
    top_idx = np.argpartition(-S, K - 1, axis=1)[:, :K]
    rows = np.arange(len(Q))[:, None]
    s_top = S[rows, top_idx]
    s_top_sorted = np.sort(s_top, axis=1)[:, ::-1]
    ang_1nn = angle_deg(s_top_sorted[:, 0])
    ang_top10_each = angle_deg(s_top_sorted)
    ang_top10 = float(ang_top10_each.mean())
    ang_top10_mean_cos = float(angle_deg(s_top_sorted.mean(axis=1)).mean())
    ang_1nn_mean = float(ang_1nn.mean())
    per_query_top10_mean = ang_top10_each.mean(axis=1)

    pair_rows = []
    for ps in PAIR_SEEDS:
        a, b, m, pair_sample = pair_indices_by_seed[ps]
        # pair_sample contient déjà les lignes (a[m], b[m]) extraites du cache
        Xa, Xb = pair_sample
        Xa = l2_normalize(Xa - mean_vec if center else Xa)
        Xb = l2_normalize(Xb - mean_vec if center else Xb)
        ang = angle_deg((Xa * Xb).sum(axis=1))
        pair_rows.append({
            "dataset": name,
            "d": int(X_raw.shape[1]),
            "N_total": int(N_total_global),
            "centered": bool(center),
            "split_seed": SPLIT_SEED,
            "pair_seed": int(ps),
            "n_pairs_requested": int(N_PAIRS),
            "n_pairs": int(m.sum()),
            "theta_random_deg": float(ang.mean()),
            "theta_random_std_deg": float(ang.std()),
        })
    dfp = pd.DataFrame(pair_rows)
    rand_mean = float(dfp["theta_random_deg"].mean())
    rho = rho_from_angles(ang_top10, rand_mean)
    rho_per_seed = [rho_from_angles(ang_top10, r) for r in dfp["theta_random_deg"]]
    rho_1nn = rho_from_angles(ang_1nn_mean, rand_mean)

    row = {
        "dataset": name,
        "d": int(X_raw.shape[1]),
        "N_total": int(N_total_global),
        "class_counts": json.dumps(class_counts_global),
        "centered": bool(center),
        "split_seed": SPLIT_SEED,
        "n_queries": N_QUERIES,
        "n_base": N_BASE,
        "disjoint_query_base": True,
        "normalization": "L2 par ligne après centrage global éventuel",
        "theta_1nn_deg": ang_1nn_mean,
        "theta_top10_deg": ang_top10,
        "theta_top10_mean_cos_deg": ang_top10_mean_cos,
        "theta_top10_query_std_deg": float(per_query_top10_mean.std()),
        "theta_random_deg": rand_mean,
        "theta_random_seed_std_deg": float(dfp["theta_random_deg"].std()),
        "p_collision_top10_simhash": float(1.0 - ang_top10 / 180.0),
        "p_collision_random_simhash": float(1.0 - rand_mean / 180.0),
        "rho_top10_random": rho,
        "rho_top10_random_min_seed": float(min(rho_per_seed)),
        "rho_top10_random_max_seed": float(max(rho_per_seed)),
        "rho_1nn_random": rho_1nn,
        "formula_rho": "ln(1 - theta_top10/180) / ln(1 - theta_random/180) = ln(p_top10)/ln(p_random) (SimHash, degrés ou radians/pi)",
    }
    query_rows = []
    for qi in range(len(Q)):
        query_rows.append({
            "dataset": name,
            "centered": bool(center),
            "query_idx": qi,
            "query_global_idx": int(q_idx[qi]),
            "theta_1nn_deg": float(ang_1nn[qi]),
            "theta_top10_mean_deg": float(per_query_top10_mean[qi]),
            "theta_top10_members_deg": ";".join(f"{v:.6f}" for v in ang_top10_each[qi]),
            "top10_base_global_indices": ";".join(str(int(b_idx[j])) for j in top_idx[qi]),
        })
    return row, dfp, query_rows


def main():
    global N_total_global, class_counts_global
    t_start = time.perf_counter()
    print("=== Analyse 2 — angles Camelyon16 (protocole M3 07) ===", flush=True)
    print(f"Date UTC: {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Python: {sys.version.split()[0]}, numpy={np.__version__}, pandas={pd.__version__}, sklearn={sklearn.__version__}", flush=True)

    print(f">>> SHA256 du cache Camelyon16 ({CACHE_FILE.stat().st_size} octets)...", flush=True)
    t0 = time.perf_counter()
    cache_sha = sha256_file(CACHE_FILE)
    print(f"    sha256={cache_sha} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(">>> Chargement du cache pickle (399 lames)...", flush=True)
    t0 = time.perf_counter()
    with open(CACHE_FILE, "rb") as fh:
        slide_data, slide_labels = pickle.load(fh)
    print(f"    chargé en {time.perf_counter()-t0:.1f}s, {len(slide_data)} lames", flush=True)

    order = sorted(slide_data.keys())
    offsets = np.zeros(len(order) + 1, dtype=np.int64)
    sizes = []
    for i, sid in enumerate(order):
        n = int(slide_data[sid].shape[0])
        sizes.append(n)
        offsets[i + 1] = offsets[i] + n
    N_total_global = int(offsets[-1])
    class_counts_global = {
        int(c): int(sum(n for sid, n in zip(order, sizes) if int(slide_labels[sid]) == c))
        for c in sorted(set(int(v) for v in slide_labels.values()))
    }
    print(f"    N_total={N_total_global}, class_counts={class_counts_global}, d={slide_data[order[0]].shape[1]}", flush=True)
    assert len(order) == 399
    assert N_total_global == 4_886_434
    assert class_counts_global == {0: 2637490, 1: 2248944}

    print(">>> Moyenne globale des features (toutes les lignes)...", flush=True)
    t0 = time.perf_counter()
    sum_feat = np.zeros(512, dtype=np.float64)
    n_tot_check = 0
    for sid in order:
        arr = slide_data[sid]
        sum_feat += arr.sum(axis=0, dtype=np.float64)
        n_tot_check += arr.shape[0]
    assert n_tot_check == N_total_global
    mean_vec = (sum_feat / float(N_total_global)).astype(np.float32)
    print(f"    moyenne calculée en {time.perf_counter()-t0:.1f}s | ||mean||={np.linalg.norm(mean_vec):.6f}", flush=True)

    # --- Tirage M3 des 20 300 indices ---
    rng = np.random.default_rng(SPLIT_SEED)
    split_idx = rng.choice(N_total_global, N_QUERIES + N_BASE, replace=False).astype(np.int64)
    print(f">>> Tirage M3: {len(split_idx)} indices sans remise (seed={SPLIT_SEED})", flush=True)
    t0 = time.perf_counter()
    X_split = extract_rows(slide_data, order, offsets, split_idx)
    print(f"    features du split extraites: {X_split.shape} en {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Paires aléatoires (5 graines) : extraire les paires pour chaque graine ---
    pair_raw_by_seed = {}
    pair_indices_by_seed = {}
    for ps in PAIR_SEEDS:
        t0 = time.perf_counter()
        rp = np.random.default_rng(ps)
        a = rp.integers(0, N_total_global, size=N_PAIRS)
        b = rp.integers(0, N_total_global, size=N_PAIRS)
        m = a != b
        a_m, b_m = a[m], b[m]
        Xa = extract_rows(slide_data, order, offsets, a_m)
        Xb = extract_rows(slide_data, order, offsets, b_m)
        pair_raw_by_seed[ps] = (Xa, Xb)
        pair_indices_by_seed[ps] = (a, b, m, None)
        print(f"    paires seed={ps}: n={int(m.sum())} extraites en {time.perf_counter()-t0:.1f}s", flush=True)

    slide_labels_order = np.asarray([int(slide_labels[s]) for s in order], dtype=np.int64)

    # Le cache de 4.89M lignes n'est plus nécessaire : libérer avant les calculs.
    del slide_data, slide_labels
    gc.collect()
    print(">>> Cache libéré; calculs des variantes centré / non centré", flush=True)

    # Adapter pair_indices_by_seed pour evaluate_variant (les features brutes sont déjà extraites)
    pair_ready = {}
    for ps in PAIR_SEEDS:
        a, b, m, _ = pair_indices_by_seed[ps]
        pair_ready[ps] = (a, b, m, pair_raw_by_seed[ps])

    rows, pair_frames, query_frames = [], [], []
    for center in (False, True):
        row, dfp, qrows = evaluate_variant(X_split, mean_vec, center, split_idx, pair_ready)
        rows.append(row)
        pair_frames.append(dfp)
        query_frames.extend(qrows)
        print(
            f"Camelyon16 centered={center}: 1NN={row['theta_1nn_deg']:.2f}° "
            f"top10={row['theta_top10_deg']:.2f}° rand={row['theta_random_deg']:.2f}° "
            f"rho={row['rho_top10_random']:.4f} "
            f"[{row['rho_top10_random_min_seed']:.4f},{row['rho_top10_random_max_seed']:.4f}]",
            flush=True,
        )

    df = pd.DataFrame(rows)
    pairs = pd.concat(pair_frames, ignore_index=True)
    queries = pd.DataFrame(query_frames)

    out_main = RESULTS_DIR / "results_10_angles_camelyon16.csv"
    out_queries = RESULTS_DIR / "results_10_query_angles.csv"
    df.to_csv(out_main, index=False)
    queries.to_csv(out_queries, index=False)

    out_pair_files = []
    for ps in PAIR_SEEDS:
        pf = pairs[pairs["pair_seed"] == ps].copy()
        p = RESULTS_DIR / f"results_10_random_pairs_seed{ps}.csv"
        pf.to_csv(p, index=False)
        out_pair_files.append(p)
    out_pairs_summary = RESULTS_DIR / "results_10_random_pairs_summary.csv"
    pairs.to_csv(out_pairs_summary, index=False)

    # Indices et échantillon de features (moyenne et 512 coordonnées d'un patch de contrôle)
    sampling_npz = INDICES_DIR / "indices_10_sampling.npz"
    np.savez_compressed(
        sampling_npz,
        split_query_idx=split_idx[:N_QUERIES],
        split_base_idx=split_idx[N_QUERIES:],
        **{f"pair_a_seed{ps}": pair_indices_by_seed[ps][0] for ps in PAIR_SEEDS},
        **{f"pair_b_seed{ps}": pair_indices_by_seed[ps][1] for ps in PAIR_SEEDS},
        **{f"pair_mask_seed{ps}": pair_indices_by_seed[ps][2] for ps in PAIR_SEEDS},
        slide_order=np.asarray(order),
        slide_offsets=offsets,
    )
    theta_npz = INDICES_DIR / "indices_10_theta_sample.npz"
    np.savez_compressed(
        theta_npz,
        mean_vec=mean_vec,
        order=np.asarray(order),
        sizes=np.asarray(sizes, dtype=np.int64),
        labels=slide_labels_order,
    )

    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Camelyon16 cached 512-D SimCLR features",
        "cache_file": str(CACHE_FILE),
        "cache_file_sha256": cache_sha,
        "cache_file_bytes": int(CACHE_FILE.stat().st_size),
        "n_slides": 399,
        "N_total": int(N_total_global),
        "d": 512,
        "class_counts_patches": class_counts_global,
        "global_order": "lames triées par identifiant lexicographique; lignes dans l'ordre du cache; indices globaux 0..N_total-1",
        "protocol": {
            "split": "np.random.default_rng(42).choice(N_total, 20300, replace=False); 300 premières requêtes, 20000 suivantes base",
            "centering": "soustraction de la moyenne globale des 4 886 434 patches (float64 puis cast float32) avant L2 ; non centré = L2 seule",
            "neighbors": "cosinus exact via Q @ B.T ; top-10 par argpartition puis tri ; angle moyen des 10 voisins",
            "random_pairs": "20000 paires uniformes (avec remise) dans tout le corpus, positions distinctes ; 5 graines détaillées",
            "rho_formula": "rho = ln(1 - theta_top10/180) / ln(1 - theta_random/180) = ln(p_top10)/ln(p_random)",
            "units": "angles en degrés ; formule homogène en radians avec pi (180° = pi rad)",
        },
        "seeds": {
            "split_seed": SPLIT_SEED,
            "pair_seeds": list(PAIR_SEEDS),
            "rng": "numpy.random.default_rng",
        },
        "parameters": {
            "n_queries": N_QUERIES,
            "n_base": N_BASE,
            "k": K,
            "k_random_pairs": N_PAIRS,
        },
        "variants": ["non_centré", "centré"],
        "results": rows,
        "mean_vec_sha256": sha256_array(mean_vec),
        "sampling_indices_sha256": {
            "split_query_idx": sha256_array(split_idx[:N_QUERIES]),
            "split_base_idx": sha256_array(split_idx[N_QUERIES:]),
            "split_all_idx": sha256_array(split_idx),
            **{f"pair_a_seed{ps}": sha256_array(pair_indices_by_seed[ps][0]) for ps in PAIR_SEEDS},
            **{f"pair_b_seed{ps}": sha256_array(pair_indices_by_seed[ps][1]) for ps in PAIR_SEEDS},
        },
        "output_files_sha256": {
            p.name: sha256_file(p)
            for p in [out_main, out_queries, *out_pair_files, out_pairs_summary, sampling_npz, theta_npz]
        },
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
    manifest_path = MANIFEST_DIR / "manifest_10_angles_camelyon16.json"
    with open(manifest_path, "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"\nSaved {manifest_path}; elapsed={manifest['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
