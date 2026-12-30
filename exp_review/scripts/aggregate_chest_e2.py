"""Agrège et représente les résultats de ``chest_e2_random.py``."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
REVIEW_ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=REVIEW_ROOT / "results" / "chest_e2_per_seed.csv")
    parser.add_argument("--aggregate", type=Path, default=REVIEW_ROOT / "results" / "chest_e2_aggregate.csv")
    parser.add_argument("--figure", type=Path, default=REVIEW_ROOT / "figures" / "chest_e2_random_vs_bucket.png")
    args = parser.parse_args()

    raw = pd.read_csv(args.input)
    keys = ["method", "radius"]
    agg = raw.groupby(keys, dropna=False).agg(
        n_seeds=("seed", "nunique"),
        n_cond_mean=("n_cond", "mean"), n_cond_std=("n_cond", "std"),
        achieved_rate_mean=("achieved_rate", "mean"), achieved_rate_std=("achieved_rate", "std"),
        f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
        query_median_ms_mean=("query_median_ms", "mean"),
        query_median_ms_std=("query_median_ms", "std"), build_s_mean=("build_s", "mean"),
        build_s_std=("build_s", "std"),
    ).reset_index()
    args.aggregate.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.aggregate, index=False)

    fig, (ax_f1, ax_n) = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"raw": "#4c78a8", "random_matched": "#f58518", "code_bucket": "#54a24b"}
    labels = {"raw": "Brute", "random_matched": "Random apparié", "code_bucket": "Bucket Hamming"}
    for method in ("raw", "random_matched", "code_bucket"):
        part = agg[agg.method == method].sort_values("radius", na_position="first")
        x = part.radius.fillna(-1).to_numpy()
        ax_f1.errorbar(x, part.f1_macro_mean, yerr=part.f1_macro_std, marker="o", capsize=3,
                       color=colors[method], label=labels[method])
        ax_n.errorbar(x, part.n_cond_mean, yerr=part.n_cond_std, marker="o", capsize=3,
                      color=colors[method], label=labels[method])
    for ax, ylabel in ((ax_f1, "Macro-F1 (moyenne ± écart-type, 5 graines)"),
                       (ax_n, "Nombre de cas retenus (moyenne ± écart-type)")):
        ax.set_xticks([-1, 0, 1, 2], ["brute", "r=0", "r=1", "r=2"])
        ax.set_xlabel("Méthode / rayon Hamming")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("ChestX-ray14 : random apparié contre condensation par buckets")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180)
    print(f"wrote {args.aggregate} and {args.figure}")


if __name__ == "__main__":
    main()
