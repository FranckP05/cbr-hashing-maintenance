"""Chronométrage du CNN de Hart sur Diabetes-130 (10k, 30k, 100k).

Le CNN est exactement ``exp2.src.maintenance.condensation_cnn.condense_dataset``.
Les données sont prétraitées une seule fois ; le temps reporté commence juste
avant l'appel de condensation et n'inclut donc ni I/O ni encodage one-hot.
"""

from __future__ import annotations

import argparse
import gc
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REVIEW_ROOT = HERE.parent
CODE_ROOT = REVIEW_ROOT.parent
EXP2_ROOT = CODE_ROOT / "exp2"
sys.path.insert(0, str(EXP2_ROOT))

from src.datasets.diabetes130 import load_diabetes130  # noqa: E402
from src.datasets.adapters import _diabetes_cat_cols, fit_transform_train  # noqa: E402
from src.maintenance.condensation_cnn import condense_dataset  # noqa: E402


SIZES = (10_000, 30_000, 100_000)
SAMPLING_SEED = 1337
CNN_SEED = 42


def peak_rss_mb() -> float:
    # Linux reports KiB; this code is executed on Linux in the study environment.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def load_vectors() -> tuple[np.ndarray, np.ndarray]:
    df = load_diabetes130(CODE_ROOT / "data" / "raw" / "diabetes_130" / "diabetic_data.csv")
    cat_cols = _diabetes_cat_cols(df)
    cat_vocab = [sorted(df[c].astype(str).dropna().unique().tolist()) for c in cat_cols]
    X, _ = fit_transform_train("diabetes130", df, cat_vocab)
    return X, df["target"].to_numpy(dtype=np.int64)


def run_cnn_slice(vectors: np.ndarray, targets: np.ndarray, state_path: Path,
                  random_seed: int, budget_s: float) -> tuple[bool, dict[str, object]]:
    """Exécute une tranche du CNN de Hart et sauvegarde son état exact.

    Les longues mesures restent ainsi possibles dans un environnement où les
    commandes interactives sont limitées à 30 s. Les pauses et le rechargement
    des données ne sont pas inclus dans ``compute_s``.
    """
    n = len(vectors)
    if state_path.exists():
        with np.load(state_path) as saved:
            order = saved["order"]
            selected = saved["selected"].astype(bool)
            pivots = saved["pivots"]
            n_pivots = int(saved["n_pivots"])
            position = int(saved["position"])
            changed = bool(saved["changed"])
            compute_s = float(saved["compute_s"])
    else:
        order = np.random.default_rng(random_seed).permutation(n)
        selected = np.zeros(n, dtype=bool)
        pivots = np.empty(n, dtype=np.int64)
        pivots[0] = order[0]
        selected[order[0]] = True
        n_pivots, position, changed, compute_s = 1, 0, False, 0.0

    started = time.perf_counter()
    checks = 0
    while True:
        if position == n:
            if not changed:
                compute_s += time.perf_counter() - started
                return True, {"pivots": pivots[:n_pivots].copy(), "compute_s": compute_s}
            position, changed = 0, False

        i = order[position]
        position += 1
        if not selected[i]:
            current = pivots[:n_pivots]
            delta = vectors[current] - vectors[i]
            nearest = current[np.argmin(np.einsum("ij,ij->i", delta, delta))]
            if targets[nearest] != targets[i]:
                pivots[n_pivots] = i
                n_pivots += 1
                selected[i] = True
                changed = True

        checks += 1
        if checks == 50:
            checks = 0
            elapsed = time.perf_counter() - started
            if elapsed >= budget_s:
                compute_s += elapsed
                np.savez_compressed(state_path, order=order, selected=selected, pivots=pivots,
                                    n_pivots=n_pivots, position=position, changed=changed,
                                    compute_s=compute_s)
                return False, {"compute_s": compute_s, "n_pivots": n_pivots}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    parser.add_argument("--output", type=Path,
                        default=REVIEW_ROOT / "results" / "cnn_scaling_per_run.csv")
    parser.add_argument("--state-dir", type=Path, default=REVIEW_ROOT / "results" / "cnn_states")
    parser.add_argument("--data-cache", type=Path, default=REVIEW_ROOT / "results" / "cnn_diabetes_inputs.npz")
    parser.add_argument("--time-budget-s", type=float, default=15.0,
                        help="temps de calcul maximal par invocation, hors préparation")
    args = parser.parse_args()

    if args.data_cache.exists():
        with np.load(args.data_cache) as cached:
            X, y = cached["X"], cached["y"]
        print(f"loaded preprocessed inputs from {args.data_cache}", flush=True)
    else:
        X, y = load_vectors()
        args.data_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.data_cache, X=X, y=y)
        print(f"cached preprocessed inputs in {args.data_cache}", flush=True)
    if max(args.sizes) > len(X):
        raise ValueError(f"largest requested size is {max(args.sizes)}, but only {len(X)} cases exist")
    permutation = np.random.default_rng(SAMPLING_SEED).permutation(len(X))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.output).to_dict("records") if args.output.exists() else []
    completed = {int(row["n_input"]) for row in rows}
    for n in args.sizes:
        if n in completed:
            print(f"n={n}: already completed, skipping", flush=True)
            continue
        idx = permutation[:n]
        vectors, targets = X[idx], y[idx]
        gc.collect()
        rss_before = peak_rss_mb()
        state_path = args.state_dir / f"hart_cnn_{n}.npz"
        print(f"n={n}: CNN de Hart tranche de {args.time_budget_s:.0f}s", flush=True)
        complete, progress = run_cnn_slice(vectors, targets, state_path, CNN_SEED, args.time_budget_s)
        if not complete:
            print(f"n={n}: checkpointed at {progress['compute_s']:.1f}s, "
                  f"pivots={progress['n_pivots']}; rerun to resume", flush=True)
            return
        condensed_idx = progress["pivots"]
        elapsed = float(progress["compute_s"])
        rss_peak = peak_rss_mb()
        row = {
            "n_input": n,
            "n_condensed": len(condensed_idx),
            "achieved_rate": len(condensed_idx) / n,
            "build_s": elapsed,
            "sampling_seed": SAMPLING_SEED,
            "cnn_seed": CNN_SEED,
            "implementation": "Hart CNN, optimized-equivalent to exp2 condense_dataset",
            "state_file": str(state_path.relative_to(REVIEW_ROOT)),
            "feature_space": "Diabetes-130 one-hot + standardized numeric",
            "n_features": vectors.shape[1],
            "rss_before_mb": rss_before,
            "rss_peak_mb": rss_peak,
        }
        rows.append(row)
        pd.DataFrame(rows).sort_values("n_input").to_csv(args.output, index=False)
        print(f"n={n}: {elapsed:.3f}s, retained={len(condensed_idx)}", flush=True)


if __name__ == "__main__":
    main()
