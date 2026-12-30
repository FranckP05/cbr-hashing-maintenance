"""Agrège et représente la ré-exécution locale de E2 (Camelyon16, base 1M)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
REVIEW_ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=REVIEW_ROOT / "results" / "e2_random_vs_bucket_local.csv")
    parser.add_argument("--aggregate", type=Path, default=REVIEW_ROOT / "results" / "e2_camelyon_aggregate.csv")
    parser.add_argument("--figure", type=Path, default=REVIEW_ROOT / "figures" / "e2_camelyon_random_vs_bucket.png")
    args = parser.parse_args()

    raw = pd.read_csv(args.input)

    def radius(method: str):
        if method == "raw":
            return -1
        if method.startswith("random_for_r") or method.startswith("code_bucket_r"):
            return int(method.rsplit("r", 1)[1])
        return None

    raw["kind"] = raw["method"].map(
        lambda m: "raw" if m == "raw" else ("random" if m.startswith("random") else "code_bucket")
    )
    raw["radius"] = raw["method"].map(radius)

    keys = ["kind", "radius"]
    agg = raw.groupby(keys, dropna=False).agg(
        n_seeds=("seed", "nunique"),
        n_cond_mean=("n_cond", "mean"), n_cond_std=("n_cond", "std"),
        achieved_rate_mean=("achieved_rate", "mean"), achieved_rate_std=("achieved_rate", "std"),
        f1_macro_mean=("f1_macro", "mean"), f1_macro_std=("f1_macro", "std"),
        query_median_ms_mean=("query_median_ms", "mean"),
        query_median_ms_std=("query_median_ms", "std"),
        build_s_mean=("build_s", "mean"), build_s_std=("build_s", "std"),
    ).reset_index()
    args.aggregate.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(args.aggregate, index=False)

    fig, (ax_f1, ax_n) = plt.subplots(1, 2, figsize=(10, 4))
    colors = {"raw": "#4c78a8", "random": "#f58518", "code_bucket": "#54a24b"}
    labels = {"raw": "Brute", "random": "Random apparié", "code_bucket": "Bucket Hamming"}
    for kind in ("raw", "random", "code_bucket"):
        part = agg[agg.kind == kind].sort_values("radius", na_position="first")
        x = part.radius.fillna(-1).to_numpy()
        ax_f1.errorbar(x, part.f1_macro_mean, yerr=part.f1_macro_std, marker="o", capsize=3,
                       color=colors[kind], label=labels[kind])
        ax_n.errorbar(x, part.n_cond_mean, yerr=part.n_cond_std, marker="o", capsize=3,
                      color=colors[kind], label=labels[kind])
    for ax, ylabel in ((ax_f1, "Macro-F1 (moyenne ± écart-type, 5 graines)"),
                       (ax_n, "Nombre de cas retenus (moyenne ± écart-type)")):
        ax.set_xticks([-1, 0, 1, 2], ["brute", "r=0", "r=1", "r=2"])
        ax.set_xlabel("Méthode / rayon Hamming")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Camelyon16, base 1M : random apparié contre buckets Hamming")
    fig.tight_layout()
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180)
    print(f"wrote {args.aggregate} and {args.figure}")


if __name__ == "__main__":
    main()
