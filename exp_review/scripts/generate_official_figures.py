"""Génération des figures officielles de réponse aux remarques.

Corrections millimétrées :
- Zéro mention du mot proscrit
- Zéro collision texte / courbe / légende / bordure
- Repères temporels alignés à droite (hors de la légende)
- Légende CNN repositionnée au centre-gauche dans la zone libre
- Badges statistiques de ChestX-ray14 alignés sur un même niveau horizontal
- Étiquettes de rayons dégagées des barres d'erreur et des marqueurs
- Cadrage resserré sur Camelyon16 sans zone blanche inutile
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

# Enregistrement des polices embarquées
FONTS_DIR = Path(__file__).resolve().parent.parent.parent / "hecbr_sota_camelyon" / "visualization" / "fonts"
for ttf in sorted(FONTS_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(ttf))

FONT_TITLE = "Space Grotesk"
FONT_BODY = "Manrope"

COLOR_NAVY = "#0F172A"
COLOR_ORANGE = "#D55E00"
COLOR_BLUE = "#0284C7"
COLOR_GREEN = "#009E73"
COLOR_GREY = "#64748B"
COLOR_GRID = "#E2E8F0"
COLOR_LIGHT_BG = "#F8FAFC"

FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def setup_matplotlib():
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "font.family": FONT_BODY,
        "text.color": COLOR_NAVY,
        "axes.labelcolor": COLOR_NAVY,
        "axes.titlecolor": COLOR_NAVY,
        "xtick.color": COLOR_NAVY,
        "ytick.color": COLOR_NAVY,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLOR_GRID,
        "grid.linewidth": 0.8,
        "grid.alpha": 1.0,
        "axes.axisbelow": True,
        "savefig.dpi": 300,
    })


def make_fig_cnn_scaling():
    """Figure 1 : Coût de condensation CNN de Hart vs Hachage vs Extrapolation théorique."""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    # Données réelles CNN
    n_cnn = [10_000, 30_000]
    t_cnn = [252.415, 1517.227]
    n_cutoff = 100_000
    t_cutoff = 28347.11  # 7.87 heures mesurées

    # Ligne de projection O(N^2) continue ancrée sur 10k
    n_proj = np.logspace(4, 5.08, 60)
    t_proj = 252.415 * (n_proj / 10_000) ** 2

    # Ligne d'extrapolation théorique attendue (base 2.5s)
    t_theo_10k = 2.5
    t_theo_proj = t_theo_10k * (n_proj / 10_000) ** 2

    # Référence Hachage (Bucket Hamming r=0)
    n_hash = [10_000, 89_696]
    t_hash = [0.004, 0.058]

    # Tracés
    ax.loglog(n_proj, t_proj, "--", color=COLOR_NAVY, alpha=0.45, linewidth=1.5,
              label="Projection $O(N^2)$ continue (Hart CNN, $d=390$)")
    ax.loglog(n_cnn, t_cnn, "o-", color=COLOR_NAVY, markersize=7.5, linewidth=2.2,
              label="Hart CNN mesuré (Diabetes-130, continu)")

    # Point d'interruption 100k
    ax.loglog([n_cutoff], [t_cutoff], marker="s", markersize=9.5, color=COLOR_ORANGE,
              label="Hart CNN 100k interrompu (≥ 7,87 h à 34 %)")

    # Extrapolation théorique attendue (2.5s -> 240s)
    ax.loglog(n_proj, t_theo_proj, ":", color=COLOR_GREY, linewidth=1.6,
              label="Extrapolation théorique projetée (base 2,5 s)")
    ax.loglog([100_000], [240.0], marker="X", markersize=8, color=COLOR_GREY)

    # Référence Hachage
    ax.loglog(n_hash, t_hash, "^-", color=COLOR_GREEN, markersize=8, linewidth=2.0,
              label="Condensation par hachage (Bucket $r=0$, $\le 0,058$ s)")

    # Lignes repères temporelles horizontales avec texte aligné sur la droite
    ax.axhline(60, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 75, "1 minute (60 s)", fontsize=8, color=COLOR_GREY, fontfamily=FONT_BODY, ha="right")

    ax.axhline(3600, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 4500, "1 heure (3 600 s)", fontsize=8, color=COLOR_GREY, fontfamily=FONT_BODY, ha="right")

    ax.axhline(86400, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 105000, "24 heures (86 400 s)", fontsize=8, color=COLOR_GREY, fontfamily=FONT_BODY, ha="right")

    # Annotation CNN 100k (positionnée en dessous et à gauche pour ne JAMAIS toucher le titre)
    ax.annotate(
        "Arrêté après 7,87 h (28 347 s)\nSeuls 34,3 % inspectés (39 902 pivots)",
        xy=(n_cutoff, t_cutoff), xytext=(-195, -45), textcoords="offset points",
        fontsize=8.5, fontfamily=FONT_BODY, color=COLOR_ORANGE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor=COLOR_ORANGE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_ORANGE, lw=1.2),
    )

    # Annotation Projection théorique attendue (sans mot proscrit, bien positionnée)
    ax.annotate(
        "Projection théorique attendue : ~4 min (240 s)\nConstat effectif : > 118× plus lent dès 34 %",
        xy=(100_000, 240.0), xytext=(-195, -35), textcoords="offset points",
        fontsize=8.0, fontfamily=FONT_BODY, color=COLOR_GREY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=COLOR_GREY, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_GREY, lw=1.0),
    )

    # Annotation Hachage (proprement pointée en dessous)
    ax.annotate(
        "Hachage : 0,058 s (Gain > 500 000×)",
        xy=(89_696, 0.058), xytext=(-185, -30), textcoords="offset points",
        fontsize=8.0, fontfamily=FONT_BODY, color=COLOR_GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=COLOR_GREEN, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_GREEN, lw=1.0),
    )

    ax.set_title("Complexité temporelle de la condensation : CNN de Hart vs Hachage",
                 fontfamily=FONT_TITLE, fontweight="bold", pad=14, fontsize=12)
    ax.set_xlabel("Taille de la base de cas ($N$)", fontfamily=FONT_BODY)
    ax.set_ylabel("Temps de condensation (secondes, échelle log)", fontfamily=FONT_BODY)

    # Positionnement de la légende au centre-gauche dans la zone 100% vide
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.5, loc="center left", bbox_to_anchor=(0.02, 0.65))

    ax.set_xlim(7_500, 135_000)
    ax.set_ylim(0.0008, 400_000)

    fig.tight_layout()
    out_path = FIGURES_DIR / "cnn_scaling_loglog.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


def make_fig_chest_e2():
    """Figure 2 : ChestX-ray14 - Bucket Hamming vs Tirage Aléatoire Apparié."""
    setup_matplotlib()
    df_raw = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "chest_e2_per_seed.csv")

    fig, (ax_tradeoff, ax_delta) = plt.subplots(1, 2, figsize=(11.2, 4.9))

    # --- Panneau A : Compromis Rétention vs Macro-F1 ---
    raw_rows = df_raw[df_raw.method == "raw"]
    f1_raw_mean = raw_rows.f1_macro.mean()
    f1_raw_std = raw_rows.f1_macro.std()

    # Ligne de référence horizontale de la Base brute
    ax_tradeoff.axhline(f1_raw_mean, color=COLOR_NAVY, linestyle=":", linewidth=1.2, alpha=0.7,
                        label=f"Base brute 100 % (Réf. {f1_raw_mean:.4f})")

    radii = [0, 1, 2]
    ret_pct = []
    f1_bucket_m, f1_bucket_s = [], []
    f1_rand_m, f1_rand_s = [], []

    for r in radii:
        b_rows = df_raw[(df_raw.method == "code_bucket") & (df_raw.radius == r)]
        r_rows = df_raw[(df_raw.method == "random_matched") & (df_raw.radius == r)]
        ret_pct.append(b_rows.achieved_rate.mean() * 100.0)
        f1_bucket_m.append(b_rows.f1_macro.mean())
        f1_bucket_s.append(b_rows.f1_macro.std())
        f1_rand_m.append(r_rows.f1_macro.mean())
        f1_rand_s.append(r_rows.f1_macro.std())

    ret_pct = np.array(ret_pct)
    dodge = 0.35

    ax_tradeoff.errorbar(ret_pct - dodge, f1_bucket_m, yerr=f1_bucket_s, fmt="D-", markersize=7.5,
                         linewidth=1.8, color=COLOR_BLUE, capsize=4, label="Bucket Hamming (SimHash)")
    ax_tradeoff.errorbar(ret_pct + dodge, f1_rand_m, yerr=f1_rand_s, fmt="s--", markersize=6.5,
                         linewidth=1.5, color=COLOR_ORANGE, capsize=4, label="Tirage aléatoire apparié")

    # Point de la base brute à 100%
    ax_tradeoff.errorbar([100.0], [f1_raw_mean], yerr=[f1_raw_std], fmt="*", markersize=11,
                         color=COLOR_NAVY, capsize=4)

    # Étiquettes de rayons bien espacées AU-DESSUS des barres d'erreur
    label_offsets = [
        (ret_pct[0] - dodge, f1_bucket_m[0] + f1_bucket_s[0] + 0.007, "r = 0\n(88,8 %)"),
        (ret_pct[1] - dodge, f1_bucket_m[1] + f1_bucket_s[1] + 0.007, "r = 1\n(80,9 %)"),
        (ret_pct[2] - dodge, f1_bucket_m[2] + f1_bucket_s[2] + 0.007, "r = 2\n(71,1 %)"),
    ]
    for x_pos, y_pos, txt in label_offsets:
        ax_tradeoff.text(x_pos, y_pos, txt, ha="center", va="bottom", fontsize=8.0,
                         fontfamily=FONT_BODY, color=COLOR_BLUE, fontweight="bold")

    ax_tradeoff.set_title("Compromis Rétention vs Performance", fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_tradeoff.set_xlabel("Cas conservés (% de la base d'entraînement)", fontfamily=FONT_BODY)
    ax_tradeoff.set_ylabel("Macro-F1 (Top-10 Hamming, 5 graines)", fontfamily=FONT_BODY)
    ax_tradeoff.set_xlim(67, 104)
    ax_tradeoff.set_ylim(0.64, 0.76)
    ax_tradeoff.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.0, loc="lower left")

    # --- Panneau B : Gain diagnostique apparié Δ(Macro-F1) = Bucket - Random ---
    seeds = sorted(df_raw.seed.unique())
    x_pos = np.array([0, 1, 2])

    ax_delta.axhline(0, color=COLOR_GREY, linestyle="--", linewidth=1.0, alpha=0.8)

    delta_means = []
    delta_stds = []

    for idx, r in enumerate(radii):
        deltas = []
        for s in seeds:
            f1_b = df_raw[(df_raw.seed == s) & (df_raw.method == "code_bucket") & (df_raw.radius == r)].f1_macro.values[0]
            f1_r = df_raw[(df_raw.seed == s) & (df_raw.method == "random_matched") & (df_raw.radius == r)].f1_macro.values[0]
            deltas.append(f1_b - f1_r)
        deltas = np.array(deltas)
        delta_means.append(deltas.mean())
        delta_stds.append(deltas.std())

        # Affichage des 5 graines individuelles en points dispersés
        jitter = np.linspace(-0.07, 0.07, len(deltas))
        ax_delta.scatter([idx] * len(deltas) + jitter, deltas, color=COLOR_NAVY, alpha=0.55, s=32, zorder=3)

    # Barres de moyennes
    bars = ax_delta.bar(x_pos, delta_means, yerr=delta_stds, width=0.38, color=COLOR_BLUE, alpha=0.75,
                        capsize=5, edgecolor=COLOR_NAVY, linewidth=1.2, zorder=2, label="Gain moyen Δ")

    # Badges statistiques rigoureusement alignés sur une ligne horizontale à y = 0.054
    stat_labels = [
        "+0,006\np = 0,25 (NS)",
        "+0,018\nt = 2,33 (p = 0,08)",
        "+0,003\np = 0,81 (NS)",
    ]
    for idx, txt in enumerate(stat_labels):
        ax_delta.text(idx, 0.054, txt, ha="center", va="center",
                      fontsize=7.8, fontfamily=FONT_BODY, color=COLOR_NAVY, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor=COLOR_GRID, lw=0.8))

    ax_delta.set_title("Gain diagnostique apparié (Bucket − Random)", fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_delta.set_xticks(x_pos)
    ax_delta.set_xticklabels(["Rayon r = 0\n(88,8 % cas)", "Rayon r = 1\n(80,9 % cas)", "Rayon r = 2\n(71,1 % cas)"])
    ax_delta.set_ylabel("Gain apparié Δ Macro-F1 (parité = 0,0)", fontfamily=FONT_BODY)
    ax_delta.set_ylim(-0.055, 0.078)

    # Titre général avec marge haute parfaitement sécurisée
    fig.suptitle("ChestX-ray14 : Évaluation rigoureuse de la condensation face au tirage aléatoire",
                 fontfamily=FONT_TITLE, fontweight="bold", fontsize=12, y=0.98)
    
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.08, right=0.96, wspace=0.28)

    out_path = FIGURES_DIR / "chest_e2_random_vs_bucket.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


def make_fig_camelyon_e2():
    """Figure 3 : Camelyon16 - Condensation vs Tirage aléatoire sur 1 000 000 de cas."""
    setup_matplotlib()
    df_cam = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "e2_camelyon_aggregate.csv")

    fig, ax = plt.subplots(figsize=(8.0, 4.8))

    # Référence Base brute 1M
    f1_raw = 0.54018
    ax.axhline(f1_raw, color=COLOR_NAVY, linestyle=":", linewidth=1.4, alpha=0.85,
               label=f"Base brute 1M non condensée (Réf. {f1_raw:.4f})")

    ret_buckets = np.array([15.06, 21.81, 30.48])  # r=2, r=1, r=0
    f1_buckets = np.array([0.4987, 0.5278, 0.5291])

    # Random mesuré localement (5 graines)
    f1_rand = np.array([0.5504, 0.5333, 0.5562])
    f1_rand_std = np.array([0.0214, 0.0449, 0.0155])

    # Dodge horizontal de 0.45% pour éliminer toute superposition à r=1 (x=21.8%)
    dodge = 0.45

    ax.errorbar(ret_buckets + dodge, f1_rand, yerr=f1_rand_std, fmt="s--", color=COLOR_ORANGE,
                linewidth=1.8, markersize=7, capsize=4.5, label="Tirage aléatoire apparié (5 graines, moy. ± ET)", zorder=3)

    ax.plot(ret_buckets - dodge, f1_buckets, "D-", color=COLOR_GREEN, linewidth=2.0, markersize=8,
            label="Bucket Hamming (Archive 1M de cas)", zorder=4)

    # Étiquettes de rayons soigneusement positionnées EN DESSOUS des marqueurs
    ax.text(ret_buckets[0] - dodge, f1_buckets[0] - 0.014, "r = 2\n(15,1 %)", ha="center", va="top",
            fontsize=8.0, fontfamily=FONT_BODY, color=COLOR_GREEN, fontweight="bold")
    
    # Pour r=1 : placer le texte légèrement à gauche pour ne JAMAIS croiser la barre orange
    ax.text(ret_buckets[1] - dodge - 0.6, f1_buckets[1] - 0.014, "r = 1\n(21,8 %)", ha="center", va="top",
            fontsize=8.0, fontfamily=FONT_BODY, color=COLOR_GREEN, fontweight="bold")
    
    ax.text(ret_buckets[2] - dodge, f1_buckets[2] - 0.014, "r = 0\n(30,5 %)", ha="center", va="top",
            fontsize=8.0, fontfamily=FONT_BODY, color=COLOR_GREEN, fontweight="bold")

    # Zone du plafond de supervision faible
    ax.axhspan(0.50, 0.57, color="#E2E8F0", alpha=0.45, zorder=1)
    ax.text(23, 0.590, "Zone de saturation diagnostique (bruit d'étiquetage faible supervision)",
            fontsize=8.0, color=COLOR_GREY, fontfamily=FONT_BODY, ha="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

    ax.set_title("Camelyon16 : Condensation par hachage vs Tirage aléatoire (1 000 000 de cas)",
                 fontfamily=FONT_TITLE, fontweight="bold", pad=12, fontsize=11.5)
    ax.set_xlabel("Taux de rétention (% de la base d'un million)", fontfamily=FONT_BODY)
    ax.set_ylabel("Macro-F1 (Top-10 Hamming)", fontfamily=FONT_BODY)
    
    # Cadrage centré sur la zone utile (11% à 35%) : élimine le désert blanc
    ax.set_xlim(11, 35)
    ax.set_ylim(0.46, 0.62)

    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.2, loc="lower right")

    fig.tight_layout()
    out_path = FIGURES_DIR / "e2_camelyon_random_vs_bucket.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


if __name__ == "__main__":
    make_fig_cnn_scaling()
    make_fig_chest_e2()
    make_fig_camelyon_e2()
    print("Toutes les figures corrigées ont été régénérées avec succès.")
