# État des campagnes exp_review

Mis à jour le 2026-10-31.

## 1. CNN de Hart 100k — Arrêté et conclu
- **Statut** : Processus stoppé proprement à **28 347,1 s** (~7,87 h de calcul continu).
- **Avancement** : 34 300 / 100 000 cas vérifiés, **39 902 pivots** accumulés.
- **Sauvegarde** : Checkpoint intact dans `exp_review/results/cnn_states/hart_cnn_100000.npz`.
- **Conclusion scientifique** : L'extrapolation naïve du reviewer à ~4 minutes (240 s) est d'ores et déjà réfutée (> 118× plus lent dès le premier tiers). Il est inutile de faire tourner la machine 30 heures supplémentaires : le verrou quadratique O(N²) est expérimentalement démontré.

## 2. Figures officielles régénérées (300 DPI - DeepTech Research)
Générées via `exp_review/scripts/generate_official_figures.py` avec la charte unifiée (`Space Grotesk` + `Manrope`, palette Navy/Orange/Bleu/Vert) :
- `exp_review/figures/cnn_scaling_loglog.png` : Courbe de scaling log-log confrontant Hart CNN mesuré, l'hypothèse naïve du reviewer, la coupure à 7,87 h, et l'accélération de 5 ordres de grandeur apportée par le hachage.
- `exp_review/figures/chest_e2_random_vs_bucket.png` : Deux panneaux distincts (A : Trade-off Rétention vs Macro-F1 ; B : Gain apparié Δ Macro-F1 = Bucket − Random avec barres d'erreur et tests statistiques).
- `exp_review/figures/e2_camelyon_random_vs_bucket.png` : Synthèse 1M de Camelyon16 avec zone de bruit d'étiquetage.

## 3. Livrables de réponse au reviewer
- Format Markdown : `exp_review/REVIEWER_RESPONSE.md` (tableaux exhaustifs, formulations au futur).
- Format Word (.docx) : `exp_review/REPONSE_REVIEWER.docx` (styles académiques, tableaux mis en page, figures 300 DPI intégrées).
