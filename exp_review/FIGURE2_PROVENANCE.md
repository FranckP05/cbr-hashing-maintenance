# Provenance de la Figure 2

## Fichiers sources

- Figure : `figures/fig2_scaling.png`.
- Label LaTeX : `fig:scaling_curves`.
- Script de génération : `exp2/src/visualization/fig_scaling.py`.
- Données : `exp2/results/20260811_183845_kaggle/scaling_timing_quality.csv`.
- Protocole de mesure : `exp2/src/scaling/scaling_harness.py`.
- Configuration des tailles : `exp2/config/scaling.py`.

La figure est générée par `build_figure(..., metric="query_ms", ...)`. Elle trace le temps de requête, pas le temps de construction. Le temps de construction est produit séparément par le même script sous le nom `FIG-R4_scaling_temps_construction.png`.

## Séries et tailles

La figure contient deux panneaux et trois méthodes par panneau.

- Panneaux : `diabetes130` et `chestxray14`.
- Méthodes : `kdtree`, `linear`, `lsh`.
- `k = 10` uniquement.
- Tailles : 10 000, 50 000 et `max(train)`.
- Diabetes-130 : `max(train) = 81 412`.
- ChestX-ray14 : `max(train) = 89 696`.

Le point étiqueté `full` sur l'axe des abscisses est donc la taille du train du split, pas la taille totale du dataset. ChestX-ray14 contient 112 120 lignes au total, et Diabetes-130 en contient davantage avant le split.

Les bases sont les premiers `n` cas du train du split, pas un sous-échantillon aléatoire. Les 300 requêtes Chest et les 500 requêtes Diabetes sont les mêmes que dans le reste de `exp2`, échantillonnées par graine.

## Agrégation

La chaîne exacte est la suivante.

1. `time_queries` mesure chaque requête avec un warm-up de 1 et trois répétitions, puis prend la médiane par requête et la médiane sur le lot.
2. `scaling_timing_quality.csv` contient une ligne par dataset, graine, taille, méthode et `k`.
3. `aggregate()` moyenne `query_ms` sur les valeurs de `k`. Ici il n'y a que `k = 10`, donc cette étape ne change rien.
4. `panel_data()` moyenne sur les six graines et calcule l'écart-type inter-graines.
5. Les barres d'erreur de la figure sont ces écarts-types inter-graines.
6. Les pentes sont des régressions linéaires de `log10(query_ms)` contre `log10(base_size)` sur les moyennes six graines.

Les six graines sont `42, 7, 123, 2024, 99, 1337`. La graine `1337` est incluse dans cette figure, même si elle est réservée à l'échantillonnage dans d'autres expériences.

## Valeurs tracées

Temps de requête en millisecondes, moyenne six graines et écart-type inter-graines.

### Diabetes-130

| Taille | KD-Tree | Linéaire | LSH | Rappel LSH@10 |
|---:|---:|---:|---:|---:|
| 10 000 | 8,843 ± 0,129 | 3,614 ± 0,086 | 6,575 ± 0,117 | 0,9525 ± 0,0046 |
| 50 000 | 45,912 ± 0,457 | 19,766 ± 0,250 | 33,411 ± 3,366 | 0,9748 ± 0,0039 |
| 81 412 | 67,892 ± 0,278 | 32,133 ± 0,426 | 60,424 ± 5,782 | 0,9799 ± 0,0024 |

### ChestX-ray14

| Taille | KD-Tree | Linéaire | LSH | Rappel LSH@10 |
|---:|---:|---:|---:|---:|
| 10 000 | 18,599 ± 0,560 | 7,896 ± 0,143 | 14,325 ± 0,374 | 0,9727 ± 0,0055 |
| 50 000 | 68,069 ± 1,386 | 38,261 ± 0,538 | 66,093 ± 1,355 | 0,9906 ± 0,0032 |
| 89 696 | 107,597 ± 4,206 | 68,187 ± 0,406 | 118,277 ± 2,586 | 0,9939 ± 0,0017 |

Le rappel reporté est `exact_recall_at_k`, c'est-à-dire le rappel des vrais voisins L2 exacts, pas un rappel de label. KD-Tree et linéaire sont à 1,000 par construction, aux ex aequo près.

## Pentes calculées

Régression log-log sur les trois points moyens de chaque courbe.

| Dataset | KD-Tree | Linéaire | LSH |
|---|---:|---:|---:|
| Diabetes-130 | 0,9848 | 1,0455 | 1,0459 |
| ChestX-ray14 | 0,8014 | 0,9823 | 0,9596 |

Ces valeurs sont celles des courbes agrégées, donc celles qui correspondent visuellement aux droites de la figure. Un calcul par graine suivi d'une moyenne des pentes donnerait de légers écarts, mais ne changerait pas l'interprétation.

## Conséquence pour la réponse au reviewer

La Figure 2 ne montre pas des pentes de 0,4 à 0,8. Elle montre des pentes de 0,80 à 1,05. Les pentes LSH sont proches de 1, avec 1,0459 pour Diabetes-130 et 0,9596 pour ChestX-ray14. Le seul point proche de 0,8 est le KD-Tree Chest à 0,8014, qui reste au-dessus de la borne basse de 0,4.

Il ne faut donc pas rattacher la plage 0,4 à 0,8 à la Figure 2. Si cette plage est utilisée dans le manuscrit, elle doit être rattachée à d'autres variantes, d'autres plages de tailles et d'autres niveaux de rappel, avec les chiffres correspondants. La Figure 2 elle-même ne permet pas de défendre une croissance sous-linéaire nette du LSH.

De plus, le temps LSH de cette figure inclut la collecte des candidats et le reranking exact. Il ne mesure pas seulement le nombre de candidats inspectés. Une pente proche de 1 est donc cohérente avec une fraction de candidats qui ne diminue pas assez vite, et ne prouve pas à elle seule un comportement asymptotiquement sous-linéaire.

## Commande de reproduction

Depuis la racine du dépôt :

```bash
./venv/bin/python -m exp2.src.visualization.fig_scaling \
  --csv exp2/results/20260811_183845_kaggle/scaling_timing_quality.csv \
  --outdir exp_review/figures
```

Le script écrit `FIG-R3_scaling_temps_requete.png` et `FIG-R4_scaling_temps_construction.png`. La figure de l'article, `figures/fig2_scaling.png`, correspond au panneau de requête `FIG-R3`.
