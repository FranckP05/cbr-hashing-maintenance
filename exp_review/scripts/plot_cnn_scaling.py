"""Figure log-log du coût de condensation CNN, avec référence quadratique."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REVIEW_ROOT = HERE.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=REVIEW_ROOT / "results" / "cnn_scaling_per_run.csv")
    parser.add_argument("--output", type=Path, default=REVIEW_ROOT / "figures" / "cnn_scaling_loglog.png")
    parser.add_argument(
        "--lower-bound",
        default=None,
        metavar="N:SECONDS",
        help="Point interrompu à tracer comme borne inférieure, ex. 100000:25644.2",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.input).sort_values("n_input")
    if df.empty:
        raise ValueError("no CNN timing results")
    n0, t0 = df.iloc[0][["n_input", "build_s"]]
    reference = t0 * (df.n_input / n0) ** 2
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.loglog(df.n_input, df.build_s, "o-", color="#e45756", label="CNN de Hart mesuré")
    ax.loglog(df.n_input, reference, "--", color="#555555", label="référence $O(n^2)$ ancrée à 10k")
    if args.lower_bound:
        n_lb, t_lb = (float(v) for v in args.lower_bound.split(":", 1))
        ax.loglog(
            [n_lb], [t_lb], marker="^", linestyle="none", markersize=8,
            markerfacecolor="none", markeredgecolor="#e45756", markeredgewidth=1.6,
            label=f"{int(n_lb) // 1000}k interrompu (borne inf.)",
        )
        ax.annotate(
            f"≥ {t_lb / 3600:.1f} h après {int(n_lb) // 1000}k",
            xy=(n_lb, t_lb), xytext=(-8, 12), textcoords="offset points",
            ha="right", fontsize=8, color="#e45756",
        )
    ax.set_xlabel("Nombre de cas en entrée")
    ax.set_ylabel("Temps de condensation (s)")
    ax.set_title("Coût du CNN de Hart sur Diabetes-130")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
