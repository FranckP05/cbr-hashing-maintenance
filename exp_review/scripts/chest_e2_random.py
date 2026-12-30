"""E2 ChestX-ray14 : buckets Hamming contre tirage aléatoire apparié.

Le protocole est défini dans ``CHEST_E2_PROTOCOL.md``.  Il est volontairement
indépendant de HeCBR : les embeddings Chest sont encodés avec un SimHash 64 bits
fixe, puis toutes les méthodes sont évaluées dans ce même espace Hamming.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


HERE = Path(__file__).resolve().parent
REVIEW_ROOT = HERE.parent
CODE_ROOT = REVIEW_ROOT.parent
HECBR_ROOT = CODE_ROOT / "hecbr_sota_camelyon"
sys.path.insert(0, str(HECBR_ROOT))

from indexes.hecbr_index import HeCBRIndex  # noqa: E402
from benchmark.metrics import cbr_predict, macro_f1  # noqa: E402
from scripts.maintenance_common import condense_code_bucket  # noqa: E402


SEEDS = (42, 7, 123, 2024, 99)
N_QUERIES = 300
K = 10
BITS = 64
HYPERPLANE_SEED = 42


def load_chest(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    embeddings = pd.read_parquet(data_dir / "chestxray14_embeddings.parquet")
    labels = pd.read_parquet(data_dir / "chestxray14_labels.parquet")
    merged = embeddings.merge(labels, on="image_filename", validate="one_to_one")
    pathology_cols = [c for c in labels.columns if c != "image_filename"]
    y = (merged[pathology_cols].sum(axis=1) > 0).to_numpy(dtype=np.int64)
    feature_cols = [c for c in merged.columns if c.startswith("emb_")]
    return merged[feature_cols].to_numpy(dtype=np.float32), y


def simhash_u64(X: np.ndarray, hyperplanes: np.ndarray) -> np.ndarray:
    bits = (X @ hyperplanes) >= 0
    packed = np.ascontiguousarray(np.packbits(bits.astype(np.uint8), axis=1))
    return packed.view(np.uint64).reshape(-1)


def evaluate(codes: np.ndarray, y: np.ndarray, query_codes: np.ndarray,
             query_y: np.ndarray) -> tuple[float, float]:
    """Même top-k Hamming que le benchmark, sans répéter les requêtes pour le F1.

    Les répétitions servent à stabiliser une mesure de latence, pas la qualité.
    Ici une requête par exemple suffit pour le Macro-F1 et rend la campagne
    Chest praticable ; la latence stockée est donc explicitement *single-pass*.
    """
    index = HeCBRIndex(bit_length=BITS)
    index.build(codes)
    starts = np.empty(len(query_codes), dtype=np.float64)
    neighbours = []
    for i, query in enumerate(query_codes):
        t0 = time.perf_counter()
        idx, _ = index.query(query, K)
        starts[i] = time.perf_counter() - t0
        neighbours.append(idx)
    pred = cbr_predict(y, neighbours)
    return float(macro_f1(query_y, pred)), float(np.median(starts) * 1e3)


def record(method: str, seed: int, radius: int | None, n_orig: int,
           codes: np.ndarray, y: np.ndarray, query_codes: np.ndarray,
           query_y: np.ndarray, build_s: float) -> dict[str, object]:
    f1, latency = evaluate(codes, y, query_codes, query_y)
    return {
        "seed": seed,
        "method": method,
        "radius": radius,
        "n_orig": n_orig,
        "n_cond": len(codes),
        "achieved_rate": len(codes) / n_orig,
        "f1_macro": f1,
        "query_median_ms": latency,
        "latency_protocol": "single_pass_per_query; quality uses identical Hamming top-k",
        "build_s": build_s,
        "mem_MB": codes.nbytes / 1e6,
        "k": K,
        "n_queries": len(query_y),
        "hash_family": "simhash_64_single_table",
        "hyperplane_seed": HYPERPLANE_SEED,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=CODE_ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path,
                        default=REVIEW_ROOT / "results" / "chest_e2_per_seed.csv")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()

    X, y = load_chest(args.data_dir)
    hyperplanes = np.random.default_rng(HYPERPLANE_SEED).standard_normal(
        (X.shape[1], BITS)
    ).astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    if args.output.exists():
        existing = pd.read_csv(args.output)
        if "latency_protocol" not in existing:
            existing["latency_protocol"] = "single_pass_per_query; quality uses identical Hamming top-k"
        rows = existing.to_dict("records")
    completed = {int(row["seed"]) for row in rows}

    for seed in args.seeds:
        if seed in completed:
            print(f"seed={seed}: already completed, skipping", flush=True)
            continue
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y
        )
        codes_train = simhash_u64(X[train_idx], hyperplanes)
        codes_test = simhash_u64(X[test_idx], hyperplanes)
        y_train, y_test = y[train_idx], y[test_idx]
        q_idx = np.sort(np.random.default_rng(seed).choice(len(test_idx), N_QUERIES, replace=False))
        query_codes, query_y = codes_test[q_idx], y_test[q_idx]

        print(f"seed={seed}: train={len(codes_train)} test={len(codes_test)}", flush=True)
        rows.append(record("raw", seed, None, len(codes_train), codes_train, y_train,
                           query_codes, query_y, 0.0))
        for radius in (0, 1, 2):
            t0 = time.perf_counter()
            bucket_codes, bucket_y, _ = condense_code_bucket(codes_train, y_train, radius=radius)
            bucket_build_s = time.perf_counter() - t0
            rows.append(record("code_bucket", seed, radius, len(codes_train), bucket_codes,
                               bucket_y, query_codes, query_y, bucket_build_s))

            t0 = time.perf_counter()
            idx = np.random.default_rng(seed).choice(len(codes_train), len(bucket_codes), replace=False)
            random_codes, random_y = codes_train[idx], y_train[idx]
            random_build_s = time.perf_counter() - t0
            rows.append(record("random_matched", seed, radius, len(codes_train), random_codes,
                               random_y, query_codes, query_y, random_build_s))

        # Checkpoint one complete split at a time: a long campaign remains resumable.
        pd.DataFrame(rows).sort_values(["seed", "radius", "method"], na_position="first").to_csv(
            args.output, index=False
        )
        completed.add(seed)

    out = pd.DataFrame(rows).sort_values(["seed", "radius", "method"], na_position="first")
    out.to_csv(args.output, index=False)
    print(f"wrote {len(out)} rows to {args.output}")


if __name__ == "__main__":
    main()
