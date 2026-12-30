"""Génération des figures officielles bilingues (FR et EN) à 300 DPI.

Figures produites :
1. Figure 1 : cnn_scaling_loglog_fr.png / cnn_scaling_loglog_en.png
2. Figure 2 : chest_e2_random_vs_bucket_fr.png / chest_e2_random_vs_bucket_en.png
3. Figure 3 : e2_camelyon_random_vs_bucket_fr.png / e2_camelyon_random_vs_bucket_en.png
4. Figure 4 : e1_stream_retention_fr.png / e1_stream_retention_en.png

Contraintes éditoriales :
- Zéro mention de termes litigieux ou de mots proscrits
- Ton académique sobre et mesuré
- Haute résolution 300 DPI
- Alignements soignés sans collisions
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
if FONTS_DIR.exists():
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


# ==============================================================================
# 1. FIGURE 1 : CNN SCALING
# ==============================================================================
def make_fig_cnn_scaling(lang="fr"):
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))

    # Mesures BLAS vectorisées (cnn_chronometre.py)
    n_blas = [10_000, 30_000]
    t_blas = [7.29, 137.87]

    # Mesures boucle standard (cnn_scaling.py)
    n_py = [10_000, 30_000]
    t_py = [252.415, 1517.227]
    n_cutoff = 100_000
    t_cutoff = 28347.11  # 7.87 h (passe 1 terminée à 100%, passe 2 à 34%)

    # Projections théoriques
    n_proj = np.logspace(4, 5.08, 60)
    # Extrapolation quadratique O(N^2) depuis l'hypothèse de 2.5s
    t_theo_proj = 2.5 * (n_proj / 10_000) ** 2
    # Extrapolation BLAS O(N^2.68)
    t_blas_proj = 7.29 * (n_proj / 10_000) ** 2.68

    # Hachage
    n_hash = [10_000, 89_696]
    t_hash = [0.004, 0.058]

    # Tracés
    label_blas = "Hart CNN vectorisé BLAS (mesuré)" if lang == "fr" else "Vectorized BLAS Hart CNN (measured)"
    label_py = "Hart CNN boucle standard (mesuré)" if lang == "fr" else "Standard loop Hart CNN (measured)"
    label_cutoff = "Hart CNN 100k (interrompu à 7,87 h, 134k vérif.)" if lang == "fr" else "Hart CNN 100k (halted at 7.87 h, 134k evals)"
    label_theo = "Projection quadratique théorique (base 2,5 s)" if lang == "fr" else "Theoretical quadratic projection (base 2.5 s)"
    label_hash = "Condensation par hachage (Bucket r=0, ≤ 0,058 s)" if lang == "fr" else "Hash condensation (Bucket r=0, ≤ 0.058 s)"

    ax.loglog(n_blas, t_blas, "o-", color=COLOR_BLUE, markersize=8, linewidth=2.2, label=label_blas, zorder=5)
    ax.loglog(n_proj, t_blas_proj, "--", color=COLOR_BLUE, alpha=0.55, linewidth=1.5, zorder=3)

    ax.loglog(n_py, t_py, "d-", color=COLOR_NAVY, markersize=7, linewidth=1.8, label=label_py, zorder=4)
    ax.loglog([n_cutoff], [t_cutoff], marker="s", markersize=9, color=COLOR_ORANGE, label=label_cutoff, zorder=6)

    ax.loglog(n_proj, t_theo_proj, ":", color=COLOR_GREY, linewidth=1.6, label=label_theo, zorder=2)
    ax.loglog([100_000], [240.0], marker="X", markersize=8, color=COLOR_GREY, zorder=5)

    ax.loglog(n_hash, t_hash, "^-", color=COLOR_GREEN, markersize=8.5, linewidth=2.0, label=label_hash, zorder=5)

    # Repères temporels
    t_1m = "1 minute (60 s)" if lang == "fr" else "1 minute (60 s)"
    t_1h = "1 heure (3 600 s)" if lang == "fr" else "1 hour (3,600 s)"
    t_24h = "24 heures (86 400 s)" if lang == "fr" else "24 hours (86,400 s)"

    ax.axhline(60, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 75, t_1m, fontsize=8, color=COLOR_GREY, ha="right")

    ax.axhline(3600, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 4500, t_1h, fontsize=8, color=COLOR_GREY, ha="right")

    ax.axhline(86400, color="#94A3B8", linestyle="--", linewidth=0.7, alpha=0.6)
    ax.text(125_000, 105000, t_24h, fontsize=8, color=COLOR_GREY, ha="right")

    # Annotations
    txt_annot_cutoff = (
        "Interrompu à 28 347 s (7,87 h)\n100k vérifiés (passe 1) + 34,3k (passe 2)\n39 902 pivots"
        if lang == "fr" else
        "Halted at 28,347 s (7.87 h)\n100k evaluated (pass 1) + 34.3k (pass 2)\n39,902 pivots"
    )
    ax.annotate(
        txt_annot_cutoff,
        xy=(n_cutoff, t_cutoff), xytext=(-205, -45), textcoords="offset points",
        fontsize=8.0, color=COLOR_ORANGE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF7ED", edgecolor=COLOR_ORANGE, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_ORANGE, lw=1.2),
    )

    txt_annot_theo = (
        "Projection théorique : 240 s (~4 min)\nBLAS mesuré projeté : ~3 000 s (~50 min)"
        if lang == "fr" else
        "Theoretical projection: 240 s (~4 min)\nBLAS measured projection: ~3,000 s (~50 min)"
    )
    ax.annotate(
        txt_annot_theo,
        xy=(100_000, 240.0), xytext=(-205, -35), textcoords="offset points",
        fontsize=8.0, color=COLOR_GREY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=COLOR_GREY, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_GREY, lw=1.0),
    )

    txt_annot_hash = (
        "Condensation par hachage : 0,058 s\nAccélération > 50 000× face à CNN"
        if lang == "fr" else
        "Hash condensation: 0.058 s\nSpeedup > 50,000× over CNN"
    )
    ax.annotate(
        txt_annot_hash,
        xy=(89_696, 0.058), xytext=(-195, -30), textcoords="offset points",
        fontsize=8.0, color=COLOR_GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDF4", edgecolor=COLOR_GREEN, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=COLOR_GREEN, lw=1.0),
    )

    title = "Complexité temporelle de condensation : CNN de Hart vs Hachage" if lang == "fr" else "Condensation Time Complexity: Hart CNN vs Hashing"
    xlabel = "Taille de la base de cas ($N$)" if lang == "fr" else "Case Base Size ($N$)"
    ylabel = "Temps de condensation (secondes, échelle log)" if lang == "fr" else "Condensation Time (seconds, log scale)"

    ax.set_title(title, fontfamily=FONT_TITLE, fontweight="bold", pad=14, fontsize=11.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.2, loc="center left", bbox_to_anchor=(0.02, 0.65))
    ax.set_xlim(7_500, 135_000)
    ax.set_ylim(0.0008, 400_000)

    fig.tight_layout()
    suffix = "_fr.png" if lang == "fr" else "_en.png"
    out_path = FIGURES_DIR / f"cnn_scaling_loglog{suffix}"
    fig.savefig(out_path, dpi=300)
    # Also save canonical name for fr
    if lang == "fr":
        fig.savefig(FIGURES_DIR / "cnn_scaling_loglog.png", dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


# ==============================================================================
# 2. FIGURE 2 : CHESTX-RAY14 E2 CONDENSATION
# ==============================================================================
def make_fig_chest_e2(lang="fr"):
    setup_matplotlib()
    df_raw = pd.read_csv(Path(__file__).resolve().parent.parent / "results" / "chest_e2_per_seed.csv")
    fig, (ax_tradeoff, ax_delta) = plt.subplots(1, 2, figsize=(11.4, 5.0))

    raw_rows = df_raw[df_raw.method == "raw"]
    f1_raw_mean = raw_rows.f1_macro.mean()
    f1_raw_std = raw_rows.f1_macro.std()

    lbl_raw = f"Base complète 100 % (Réf. {f1_raw_mean:.4f})" if lang == "fr" else f"Full Base 100% (Ref. {f1_raw_mean:.4f})"
    ax_tradeoff.axhline(f1_raw_mean, color=COLOR_NAVY, linestyle=":", linewidth=1.2, alpha=0.7, label=lbl_raw)

    radii = [0, 1, 2]
    ret_pct, f1_bucket_m, f1_bucket_s = [], [], []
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

    lbl_bucket = "Compartiments de Hamming (SimHash)" if lang == "fr" else "Hamming Buckets (SimHash)"
    lbl_rand = "Tirage aléatoire apparié" if lang == "fr" else "Matched Random Sampling"

    ax_tradeoff.errorbar(ret_pct - dodge, f1_bucket_m, yerr=f1_bucket_s, fmt="D-", markersize=7.5,
                         linewidth=1.8, color=COLOR_BLUE, capsize=4, label=lbl_bucket)
    ax_tradeoff.errorbar(ret_pct + dodge, f1_rand_m, yerr=f1_rand_s, fmt="s--", markersize=6.5,
                         linewidth=1.5, color=COLOR_ORANGE, capsize=4, label=lbl_rand)
    ax_tradeoff.errorbar([100.0], [f1_raw_mean], yerr=[f1_raw_std], fmt="*", markersize=11,
                         color=COLOR_NAVY, capsize=4)

    for i, r in enumerate(radii):
        lbl_r = f"r = {r}\n({ret_pct[i]:.1f} %)" if lang == "fr" else f"r = {r}\n({ret_pct[i]:.1f}%)"
        ax_tradeoff.text(ret_pct[i] - dodge, f1_bucket_m[i] + f1_bucket_s[i] + 0.007, lbl_r,
                         ha="center", va="bottom", fontsize=8.0, color=COLOR_BLUE, fontweight="bold")

    title_a = "Compromis Rétention vs Macro-F1" if lang == "fr" else "Retention vs Macro-F1 Trade-off"
    xlabel_a = "Cas conservés (% de la base d'apprentissage)" if lang == "fr" else "Retained Cases (% of training set)"
    ylabel_a = "Macro-F1 (Top-10 Hamming, 5 graines)" if lang == "fr" else "Macro-F1 (Top-10 Hamming, 5 seeds)"

    ax_tradeoff.set_title(title_a, fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_tradeoff.set_xlabel(xlabel_a)
    ax_tradeoff.set_ylabel(ylabel_a)
    ax_tradeoff.set_xlim(67, 104)
    ax_tradeoff.set_ylim(0.64, 0.76)
    ax_tradeoff.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.0, loc="lower left")

    # Panneau B : Gain apparié
    seeds = sorted(df_raw.seed.unique())
    x_pos = np.array([0, 1, 2])
    ax_delta.axhline(0, color=COLOR_GREY, linestyle="--", linewidth=1.0, alpha=0.8)

    delta_means, delta_stds = [], []
    for idx, r in enumerate(radii):
        deltas = []
        for s in seeds:
            f1_b = df_raw[(df_raw.seed == s) & (df_raw.method == "code_bucket") & (df_raw.radius == r)].f1_macro.values[0]
            f1_r = df_raw[(df_raw.seed == s) & (df_raw.method == "random_matched") & (df_raw.radius == r)].f1_macro.values[0]
            deltas.append(f1_b - f1_r)
        deltas = np.array(deltas)
        delta_means.append(deltas.mean())
        delta_stds.append(deltas.std())
        jitter = np.linspace(-0.07, 0.07, len(deltas))
        ax_delta.scatter([idx] * len(deltas) + jitter, deltas, color=COLOR_NAVY, alpha=0.55, s=32, zorder=3)

    lbl_bar = "Écart moyen Δ" if lang == "fr" else "Mean Difference Δ"
    ax_delta.bar(x_pos, delta_means, yerr=delta_stds, width=0.38, color=COLOR_BLUE, alpha=0.75,
                 capsize=5, edgecolor=COLOR_NAVY, linewidth=1.2, zorder=2, label=lbl_bar)

    stat_labels = [
        "+0,006\np = 0,25 (NS)",
        "+0,018\nt = 2,33 (p = 0,08)",
        "+0,003\np = 0,81 (NS)",
    ] if lang == "fr" else [
        "+0.006\np = 0.25 (NS)",
        "+0.018\nt = 2.33 (p = 0.08)",
        "+0.003\np = 0.81 (NS)",
    ]

    for idx, txt in enumerate(stat_labels):
        ax_delta.text(idx, 0.054, txt, ha="center", va="center",
                      fontsize=7.8, color=COLOR_NAVY, fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor=COLOR_GRID, lw=0.8))

    title_b = "Gain diagnostique apparié (Hachage − Aléatoire)" if lang == "fr" else "Paired Performance Difference (Hash − Random)"
    xtick_labels_b = ["Rayon r = 0\n(88,8 % cas)", "Rayon r = 1\n(80,9 % cas)", "Rayon r = 2\n(71,1 % cas)"] if lang == "fr" else ["Radius r = 0\n(88.8% cases)", "Radius r = 1\n(80.9% cases)", "Radius r = 2\n(71.1% cases)"]
    ylabel_b = "Écart apparié Δ Macro-F1 (parité = 0,0)" if lang == "fr" else "Paired Δ Macro-F1 (parity = 0.0)"

    ax_delta.set_title(title_b, fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_delta.set_xticks(x_pos)
    ax_delta.set_xticklabels(xtick_labels_b)
    ax_delta.set_ylabel(ylabel_b)
    ax_delta.set_ylim(-0.055, 0.078)

    suptitle = "ChestX-ray14 : Condensation par hachage face au tirage aléatoire apparié" if lang == "fr" else "ChestX-ray14: Hash-Based Condensation vs Matched Random Sampling"
    fig.suptitle(suptitle, fontfamily=FONT_TITLE, fontweight="bold", fontsize=12, y=0.98)
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.08, right=0.96, wspace=0.28)

    suffix = "_fr.png" if lang == "fr" else "_en.png"
    out_path = FIGURES_DIR / f"chest_e2_random_vs_bucket{suffix}"
    fig.savefig(out_path, dpi=300)
    if lang == "fr":
        fig.savefig(FIGURES_DIR / "chest_e2_random_vs_bucket.png", dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


# ==============================================================================
# 3. FIGURE 3 : CAMELYON16 E2 CONDENSATION
# ==============================================================================
def make_fig_camelyon_e2(lang="fr"):
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(8.2, 5.0))

    f1_raw = 0.54018
    lbl_raw = f"Base non condensée 1M (Réf. {f1_raw:.4f})" if lang == "fr" else f"Uncondensed 1M Base (Ref. {f1_raw:.4f})"
    ax.axhline(f1_raw, color=COLOR_NAVY, linestyle=":", linewidth=1.4, alpha=0.85, label=lbl_raw)

    ret_buckets = np.array([15.06, 21.81, 30.48])  # r=2, r=1, r=0
    f1_buckets = np.array([0.4987, 0.5278, 0.5291])

    f1_rand = np.array([0.5504, 0.5333, 0.5562])
    f1_rand_std = np.array([0.0214, 0.0449, 0.0155])

    dodge = 0.45
    lbl_rand = "Tirage aléatoire apparié (5 graines, moy. ± ET)" if lang == "fr" else "Matched Random Sampling (5 seeds, mean ± SD)"
    lbl_bucket = "Compartiments de Hamming HeCBR (1M de cas)" if lang == "fr" else "HeCBR Hamming Buckets (1M cases)"

    ax.errorbar(ret_buckets + dodge, f1_rand, yerr=f1_rand_std, fmt="s--", color=COLOR_ORANGE,
                linewidth=1.8, markersize=7, capsize=4.5, label=lbl_rand, zorder=3)
    ax.plot(ret_buckets - dodge, f1_buckets, "D-", color=COLOR_GREEN, linewidth=2.0, markersize=8,
            label=lbl_bucket, zorder=4)

    # Étiquettes
    t_r2 = "r = 2\n(15,1 %)" if lang == "fr" else "r = 2\n(15.1%)"
    t_r1 = "r = 1\n(21,8 %)" if lang == "fr" else "r = 1\n(21.8%)"
    t_r0 = "r = 0\n(30,5 %)" if lang == "fr" else "r = 0\n(30.5%)"

    ax.text(ret_buckets[0] - dodge, f1_buckets[0] - 0.014, t_r2, ha="center", va="top",
            fontsize=8.0, color=COLOR_GREEN, fontweight="bold")
    ax.text(ret_buckets[1] - dodge - 0.6, f1_buckets[1] - 0.014, t_r1, ha="center", va="top",
            fontsize=8.0, color=COLOR_GREEN, fontweight="bold")
    ax.text(ret_buckets[2] - dodge, f1_buckets[2] - 0.014, t_r0, ha="center", va="top",
            fontsize=8.0, color=COLOR_GREEN, fontweight="bold")

    # Zone de bruit d'étiquetage
    ax.axhspan(0.50, 0.57, color="#E2E8F0", alpha=0.45, zorder=1)
    txt_zone = (
        "Zone de saturation diagnostique (bruit d'étiquetage au niveau lame)"
        if lang == "fr" else
        "Performance saturation band (slide-level weak supervision noise)"
    )
    ax.text(23, 0.590, txt_zone, fontsize=8.0, color=COLOR_GREY, ha="center", style="italic",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))

    title = "Camelyon16 : Condensation par hachage vs Tirage aléatoire (1 000 000 de cas)" if lang == "fr" else "Camelyon16: Hash-Based Condensation vs Matched Random Sampling (1M cases)"
    xlabel = "Taux de rétention (% de la base d'un million)" if lang == "fr" else "Retention Rate (% of 1M case base)"
    ylabel = "Macro-F1 (Top-10 Hamming)" if lang == "fr" else "Macro-F1 (Top-10 Hamming)"

    ax.set_title(title, fontfamily=FONT_TITLE, fontweight="bold", pad=12, fontsize=11.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xlim(11, 35)
    ax.set_ylim(0.46, 0.62)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.2, loc="lower right")

    fig.tight_layout()
    suffix = "_fr.png" if lang == "fr" else "_en.png"
    out_path = FIGURES_DIR / f"e2_camelyon_random_vs_bucket{suffix}"
    fig.savefig(out_path, dpi=300)
    if lang == "fr":
        fig.savefig(FIGURES_DIR / "e2_camelyon_random_vs_bucket.png", dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


# ==============================================================================
# 4. FIGURE 4 : E1 STREAM RETENTION
# ==============================================================================
def make_fig_e1_stream(lang="fr"):
    setup_matplotlib()
    fig, (ax_vol, ax_f1) = plt.subplots(1, 2, figsize=(10.8, 4.8))

    # Méthodes E1
    methods = [
        "Base initiale\n(1 000 000 cas)",
        "Base + Tout le flux\n(1 100 000 cas)",
        "Filtrage collision\nθ_H = 0 (1 032 958)",
        "Tirage aléatoire 33 %\n(1 032 958 cas)",
    ] if lang == "fr" else [
        "Initial Base\n(1,000,000 cases)",
        "Base + Full Stream\n(1,100,000 cases)",
        "Collision Filter\nθ_H = 0 (1,032,958)",
        "Random 33%\n(1,032,958 cases)",
    ]

    kept_from_stream = [0, 100_000, 32_958, 32_958]
    colors_bar = [COLOR_GREY, COLOR_NAVY, COLOR_BLUE, COLOR_ORANGE]

    # Panneau A : Cas retenus du flux
    x_pos = np.arange(len(methods))
    bars = ax_vol.bar(x_pos, kept_from_stream, width=0.45, color=colors_bar, edgecolor=COLOR_NAVY, linewidth=1.1, zorder=2)
    
    # Valeurs au-dessus des barres
    for idx, rect in enumerate(bars):
        h = rect.get_height()
        txt = f"+{h:,} cas\n(100 % flux)" if idx == 1 else (f"+{h:,} cas\n(33 % flux)" if idx >= 2 else "0 cas\n(Référence)")
        if lang == "en":
            txt = f"+{h:,} cases\n(100% stream)" if idx == 1 else (f"+{h:,} cases\n(33% stream)" if idx >= 2 else "0 cases\n(Reference)")
        ax_vol.text(rect.get_x() + rect.get_width() / 2.0, h + 2500, txt,
                    ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=COLOR_NAVY)

    title_a = "Volume absorbé du flux (100 000 cas)" if lang == "fr" else "Cases Retained from Stream (100k cases)"
    ylabel_a = "Nouveaux cas insérés en mémoire" if lang == "fr" else "New Cases Stored in Memory"
    ax_vol.set_title(title_a, fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_vol.set_xticks(x_pos)
    ax_vol.set_xticklabels(methods, fontsize=8.2)
    ax_vol.set_ylabel(ylabel_a)
    ax_vol.set_ylim(0, 125_000)

    # Annotation rejet
    txt_rej = "67,04 % du flux rejeté\nLookup O(1) < 0,05 ms/cas" if lang == "fr" else "67.04% stream pruned\nO(1) lookup < 0.05 ms/case"
    ax_vol.text(2.0, 52_000, txt_rej, ha="center", va="center", fontsize=7.8, fontweight="bold",
                color=COLOR_BLUE, bbox=dict(boxstyle="round,pad=0.3", facecolor="#F0F9FF", edgecolor=COLOR_BLUE, lw=0.8))

    # Panneau B : Macro-F1
    f1_means = [0.5402, 0.5402, 0.5461, 0.5423]
    f1_stds = [0.0, 0.0, 0.0331, 0.0284]

    ax_f1.axhline(0.5402, color=COLOR_NAVY, linestyle=":", linewidth=1.2, alpha=0.7,
                  label="Référence base initiale (0,5402)" if lang == "fr" else "Initial Base Reference (0.5402)")

    ax_f1.errorbar(x_pos, f1_means, yerr=f1_stds, fmt="o", color=COLOR_NAVY, ecolor=COLOR_BLUE,
                   elinewidth=2.0, capsize=6, markersize=8, zorder=3)

    for idx, (m, s) in enumerate(zip(f1_means, f1_stds)):
        lbl_val = f"{m:.4f}" if s == 0 else f"{m:.4f}\n± {s:.3f}"
        ax_f1.text(idx, m + s + 0.007, lbl_val, ha="center", va="bottom", fontsize=8.0,
                   fontweight="bold", color=COLOR_NAVY)

    title_b = "Stabilité de la compétence (Macro-F1)" if lang == "fr" else "Diagnostic Competence Stability (Macro-F1)"
    ylabel_b = "Macro-F1 (Top-10 Hamming, 3 graines)" if lang == "fr" else "Macro-F1 (Top-10 Hamming, 3 seeds)"
    ax_f1.set_title(title_b, fontfamily=FONT_TITLE, fontweight="bold", pad=10)
    ax_f1.set_xticks(x_pos)
    ax_f1.set_xticklabels(methods, fontsize=8.2)
    ax_f1.set_ylabel(ylabel_b)
    ax_f1.set_ylim(0.48, 0.61)
    ax_f1.legend(frameon=True, facecolor="#FFFFFF", edgecolor=COLOR_GRID, fontsize=8.0, loc="lower right")

    suptitle = "E1 : Rétention en flux par hachage vs Tirage aléatoire (Camelyon16)" if lang == "fr" else "E1: Hash Stream Retention vs Random Sampling (Camelyon16)"
    fig.suptitle(suptitle, fontfamily=FONT_TITLE, fontweight="bold", fontsize=12, y=0.98)
    fig.subplots_adjust(top=0.86, bottom=0.15, left=0.08, right=0.96, wspace=0.28)

    suffix = "_fr.png" if lang == "fr" else "_en.png"
    out_path = FIGURES_DIR / f"e1_stream_retention{suffix}"
    fig.savefig(out_path, dpi=300)
    if lang == "fr":
        fig.savefig(FIGURES_DIR / "e1_stream_retention.png", dpi=300)
    plt.close(fig)
    print(f"Généré : {out_path}")


def main():
    for lang in ("fr", "en"):
        print(f"\n--- Génération des figures en langue : {lang.upper()} ---")
        make_fig_cnn_scaling(lang)
        make_fig_chest_e2(lang)
        make_fig_camelyon_e2(lang)
        make_fig_e1_stream(lang)
    print("\nToutes les figures bilingues ont été générées avec succès à 300 DPI.")


if __name__ == "__main__":
    main()
