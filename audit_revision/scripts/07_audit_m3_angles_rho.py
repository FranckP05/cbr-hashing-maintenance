"""M3 — recalcul reproductible des angles et de l'exposant rho (SimHash).

Jeux : Diabetes-130 (d=390, prétraitement exp1) et ChestX-ray14 (d=1024, embeddings).
Protocole reconstruit (aucun script d'origine archivé) :
  - tirage sans remise de 20 300 indices avec np.random.default_rng(42).choice ;
  - 300 requêtes (premiers indices) et 20 000 cas de base (suivants), disjoints ;
  - deux variantes : (a) non centré = L2 normalisation seule ;
    (b) centré = soustraction de la moyenne globale des features puis L2 ;
  - 1-NN et top-10 par similarité cosinus exacte (produit matriciel) ;
    angle moyen top-10 = moyenne des angles des 10 voisins les plus proches ;
  - paires aléatoires : 20 000 paires uniformes distinctes dans le corpus complet,
    moyenne sur les graines 42, 7, 123, 2024, 99 (détail CSV séparé) ;
  - rho = ln(1 - theta_top10/180°) / ln(1 - theta_random/180°),
    identique en radians avec pi (formule de collision SimHash p=1-theta/pi).

Sorties dans --out :
  results_m3_angles_rho.csv, results_m3_random_pair_seeds.csv,
  manifest_m3_angles_rho.json, log via tee côté appelant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path("/home/customizer/Downloads/Research/Hashing/code")
sys.path.insert(0, str(CODE_ROOT / "exp1" / "src"))
from datasets.diabetes130 import load_diabetes130, build_feature_matrix as build_diabetes
from datasets.chestxray14 import load_chestxray14, build_feature_matrix as build_chest


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def angle_deg(cos: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def rho_from_angles(theta_top10_deg: float, theta_random_deg: float) -> float:
    p_top = 1.0 - theta_top10_deg / 180.0
    p_rand = 1.0 - theta_random_deg / 180.0
    return float(np.log(p_top) / np.log(p_rand))


def evaluate(X_raw: np.ndarray, y: np.ndarray, name: str, center: bool,
             split_seed=42, n_queries=300, n_base=20000, pair_seeds=(42, 7, 123, 2024, 99),
             n_pairs=20000):
    mean = X_raw.mean(axis=0, keepdims=True)
    X = X_raw.astype(np.float32) - mean if center else X_raw.astype(np.float32)
    Xn = l2_normalize(X)

    rng = np.random.default_rng(split_seed)
    idx = rng.choice(len(Xn), n_queries + n_base, replace=False)
    q_idx, b_idx = idx[:n_queries], idx[n_queries:]
    Q, B = Xn[q_idx], Xn[b_idx]
    S = Q @ B.T
    k = 10
    top_idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rows = np.arange(len(Q))[:, None]
    s_top = S[rows, top_idx]
    s_top_sorted = np.sort(s_top, axis=1)[:, ::-1]
    ang_1nn = angle_deg(s_top_sorted[:, 0])
    ang_top10_each = angle_deg(s_top_sorted)
    ang_top10 = float(ang_top10_each.mean())
    # variante complémentaire : angle de la similarité moyenne top-10
    ang_top10_mean_cos = float(angle_deg(s_top_sorted.mean(axis=1)).mean())
    ang_1nn_mean = float(ang_1nn.mean())
    # dispersion top10 par requête
    per_query_top10_mean = ang_top10_each.mean(axis=1)

    pair_rows = []
    for ps in pair_seeds:
        rp = np.random.default_rng(ps)
        a = rp.integers(0, len(Xn), size=n_pairs)
        b = rp.integers(0, len(Xn), size=n_pairs)
        m = a != b
        ang = angle_deg((Xn[a[m]] * Xn[b[m]]).sum(axis=1))
        pair_rows.append({"dataset": name, "centered": center, "pair_seed": ps,
                          "n_pairs": int(m.sum()), "theta_random_deg": float(ang.mean()),
                          "theta_random_std_deg": float(ang.std())})
    dfp = pd.DataFrame(pair_rows)
    rand_mean = float(dfp["theta_random_deg"].mean())
    rho = rho_from_angles(ang_top10, rand_mean)
    rho_per_seed = [rho_from_angles(ang_top10, r) for r in dfp["theta_random_deg"]]
    rho_1nn = rho_from_angles(ang_1nn_mean, rand_mean)
    return {
        "dataset": name, "d": int(X_raw.shape[1]), "N_total": int(len(X_raw)),
        "class_counts": json.dumps({int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}),
        "centered": bool(center), "split_seed": split_seed,
        "n_queries": n_queries, "n_base": n_base, "disjoint_query_base": True,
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
    }, dfp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/audit/m3_output")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    datasets = []
    print(">>> Chargement Diabetes-130", flush=True)
    df_d = load_diabetes130()
    Xd, yd, feature_names = build_diabetes(df_d)
    datasets.append(("Diabetes-130", Xd, yd))
    print(f"Diabetes-130 shape={Xd.shape} classes={np.bincount(yd)}", flush=True)

    print(">>> Chargement ChestX-ray14", flush=True)
    df_c = load_chestxray14()
    Xc, yc = build_chest(df_c)
    datasets.append(("ChestX-ray14", Xc, yc))
    print(f"ChestX-ray14 shape={Xc.shape} classes={np.bincount(yc)}", flush=True)

    rows, pair_frames = [], []
    for name, X, y in datasets:
        for center in (False, True):
            row, dfp = evaluate(X, y, name, center)
            rows.append(row)
            pair_frames.append(dfp)
            print(f"{name} centered={center}: 1NN={row['theta_1nn_deg']:.2f}° "
                  f"top10={row['theta_top10_deg']:.2f}° rand={row['theta_random_deg']:.2f}° "
                  f"rho={row['rho_top10_random']:.3f} "
                  f"[{row['rho_top10_random_min_seed']:.3f},{row['rho_top10_random_max_seed']:.3f}]", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "results_m3_angles_rho.csv", index=False)
    pairs = pd.concat(pair_frames, ignore_index=True)
    pairs.to_csv(out / "results_m3_random_pair_seeds.csv", index=False)

    manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "execution_host": "local (données Diabetes/Chest absentes de Lightning)",
        "data_files_sha256": {
            "diabetes_csv": sha256_file(CODE_ROOT / "data/raw/diabetes_130/diabetic_data.csv"),
            "chest_embeddings_parquet": sha256_file(CODE_ROOT / "data/processed/chestxray14_embeddings.parquet"),
            "chest_labels_parquet": sha256_file(CODE_ROOT / "data/processed/chestxray14_labels.parquet"),
        },
        "protocol": {
            "sampling": "np.random.default_rng(42).choice(n_total, 20300, replace=False); first 300 queries, next 20000 base",
            "centering": "soustraction de la moyenne globale des features (toutes lignes) avant L2 ; non centré = L2 seule",
            "neighbors": "cosinus exact via Q @ B.T ; top-10 par argpartition puis tri ; angle moyen des 10 voisins",
            "random_pairs": "20000 paires uniformes distinctes dans tout le corpus, 5 graines rapportées",
            "rho_formula": "rho = ln(1 - theta_top10/180) / ln(1 - theta_random/180) = ln(p_top10)/ln(p_random)",
            "units": "angles en degrés ; formule homogène en radians avec pi (180° = pi rad)",
        },
        "results": rows,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    with open(out / "manifest_m3_angles_rho.json", "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"Saved M3 outputs in {out} ({manifest['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
