# Protocole E2 ChestX-ray14 avec tirage aléatoire

## Statut

Note de protocole, non un résultat final. Aucun code binaire ChestX-ray14 n'est encore stocké dans le dépôt. Les vérifications ci-dessous ont été faites en mémoire, sans écrire de fichier de codes.

## Objectif

Répondre à la demande conditionnelle du reviewer : refaire E2 avec un tirage aléatoire sur ChestX-ray14, avec un Macro-F1 de référence autour de 0,67.

La comparaison principale doit rester interne à ChestX-ray14. Elle oppose, à taille de base appariée, un tirage aléatoire aux condensations par bucket de Hamming. Elle ne doit pas être présentée comme une comparaison directe entre les codes SimHash de Chest et les codes HeCBR de Diabetes-130.

## Données et cible

- Embeddings : `data/processed/chestxray14_embeddings.parquet`, 112 120 lignes et 1 024 dimensions `emb_0` à `emb_1023`.
- Labels : `data/processed/chestxray14_labels.parquet`, 112 120 lignes et 14 pathologies binaires.
- Jointure : `image_filename`.
- Cible : `target = 1` si au moins une des 14 pathologies est présente, `0` sinon. C'est la définition de `exp2/src/datasets/chestxray14.py`.

Cette cible binaire est celle qui produit le Macro-F1 de référence de `exp2`. Le reviewer parle de 0,67 pour cette référence, pas d'un Macro-F1 multiclasse sur les 14 pathologies.

## Split et graines

Reprendre exactement le split de `exp2/src/datasets/adapters.py` :

- `train_test_split(test_size=0.2, random_state=seed, stratify=y)`.
- Cinq graines principales : `42, 7, 123, 2024, 99`.
- `1337` reste réservée à l'échantillonnage et n'est pas une graine principale. Elle peut être reportée séparément pour vérifier la cohérence avec les six graines de `exp2`.

Avec la graine 42, le split donne 89 696 cas d'entraînement et 22 424 cas de test.

Les requêtes sont échantillonnées dans le test avec la même logique que `sample_queries` :

- 300 requêtes par graine ;
- `np.random.default_rng(seed).choice(n_test, size=300, replace=False)`, puis tri des indices ;
- `k = 10`.

## Codes 64 bits Chest

Famille retenue : SimHash, c'est-à-dire LSH à hyperplans gaussiens aléatoires, avec un code binaire de 64 bits et une seule table.

Recette exacte, pour chaque graine de split :

```python
W = np.random.default_rng(42).standard_normal((1024, 64)).astype(np.float32)
bits = (X_train @ W) >= 0
codes = np.ascontiguousarray(np.packbits(bits.astype(np.uint8), axis=1))
codes_u64 = codes.view(np.uint64).reshape(-1)
```

Points à documenter dans le script final :

- la graine des hyperplans est fixe, `42`, indépendante de la graine de split ;
- les 64 hyperplans sont indépendants et forment une seule table, pas quatre tables de 16 bits ;
- le seuil est `>= 0`, comme dans `lsh_camelyon/indexes/simhash.py` ; `exp2` utilise `> 0`, ce qui ne change que les projections exactement nulles ;
- le packing doit être cohérent avec `to_u64` de `hecbr_sota_camelyon/scripts/maintenance_common.py` ;
- les codes sont générés sur le train uniquement, puis appliqués au test.

Cette famille est non supervisée et data-independent. Elle ne remplace pas HeCBR et ne doit pas être présentée comme une variante apprise. Elle permet seulement de construire un espace de codes 64 bits reproductible pour la maintenance.

## Condensation et tirage aléatoire apparié

Pour chaque graine de split :

1. Calculer les codes 64 bits du train complet.
2. Construire les buckets `r = 0`, `r = 1` et `r = 2` avec `condense_code_bucket`.
3. Relever la taille naturelle `n_r` de chaque bucket.
4. Pour chaque `r`, tirer exactement `n_r` cas du train complet sans remise, avec `np.random.default_rng(seed).choice(len(codes), size=n_r, replace=False)`.
5. Évaluer sur les mêmes 300 requêtes : base brute, random apparié, bucket `r`.

Les tailles exactes de Diabetes-130, 304 824, 218 081 et 150 577, ne sont pas transposables à ChestX-ray14 : le train complet ne contient que 89 696 cas. Le tirage aléatoire doit donc être apparié aux tailles naturelles des buckets Chest, pas aux tailles Diabetes.

## Évaluation

Pour rester comparable à E2 Diabetes-130, évaluer dans l'espace des codes avec :

- distance de Hamming exacte ;
- `k = 10` ;
- vote majoritaire non pondéré, via `eval_f1_hamming` et `cbr_predict` ;
- Macro-F1 sur les 300 requêtes ;
- latence médiane de requête et taille mémoire des codes.

La référence continue de `exp2` est calculée autrement : split identique, mais distance L2, vote pondéré par la distance, et agrégation sur `k = 1, 5, 10`. Les valeurs absolues ne sont donc pas interchangeables. La comparaison random contre bucket doit rester dans le même espace de codes et le même vote.

## Référence Macro-F1 et unité d'analyse

Le 0,6677 souvent cité pour ChestX-ray14 est la moyenne de six graines de la moyenne par graine sur `k = 1, 5, 10`, pour le balayage linéaire continu avec vote pondéré. Ce n'est pas un Macro-F1 à `k = 10`.

Valeurs vérifiées dans `exp2/results/20260811_183845_kaggle/benchmark_timing_quality.csv` :

- six graines, agrégat sur `k = 1, 5, 10` : `0,66773` ;
- cinq graines principales, même agrégat : `0,66555` ;
- six graines, `k = 10` seulement : `0,70511` ;
- cinq graines principales, `k = 10` seulement : `0,70303`.

Il faut donc écrire explicitement dans la réponse au reviewer que le 0,67 est un agrégat sur plusieurs `k`, et que le chiffre Hamming de E2 Chest ne doit pas être comparé directement à cette valeur. La référence continue sert de contexte, pas de cible à retrouver à l'identique.

## Contrôle de faisabilité déjà effectué

Contrôle ponctuel, graine 42, hyperplans de graine 42, aucune écriture de fichier :

- train : 89 696 cas ;
- codes 64 bits uniques : 79 675, soit 88,8 % du train ;
- buckets `r = 1` : 72 568 cas, soit 80,9 % ;
- buckets `r = 2` : 63 735 cas, soit 71,1 % ;
- Macro-F1 Hamming à `k = 10`, vote majoritaire non pondéré, 300 requêtes : `0,7159` ;
- accuracy Hamming : `0,7200`.

Pour comparaison, la graine 42 en continu donne `0,7447` à `k = 10`, et l'agrégat six graines sur `k = 1, 5, 10` donne `0,6677`.

Ce contrôle montre deux choses. Les codes SimHash conservent une compétence non triviale. Mais la réduction naturelle des buckets est beaucoup plus faible que sur Diabetes-130, environ 11 à 29 % contre 69,5 %. Il ne faut donc pas annoncer un taux de compression de 69,5 % sur Chest.

Si une réduction plus agressive est nécessaire, une variante avec moins de bits peut être testée, mais elle doit être présentée comme une variante distincte, pas comme la recette 64 bits principale.

## Sorties attendues

- `exp_review/results/chest_e2_per_seed.csv` : une ligne par graine et par stratégie.
- `exp_review/results/chest_e2_aggregate.csv` : moyenne et écart-type inter-graines.
- `exp_review/figures/chest_e2_random_vs_bucket.png` : tailles et Macro-F1.
- `exp_review/scripts/chest_e2_random.py` : script reproductible.

L'écart-type doit être calculé sur les cinq graines principales, pas sur les répétitions de requêtes ni sur les valeurs de `k`.

## Critères d'arrêt

- Si le Macro-F1 Hamming s'effondre ou si les buckets sont trop petits pour permettre un tirage apparié, documenter le problème et ne pas forcer la comparaison.
- Si les tailles naturelles sont très proches du train complet, le tirage aléatoire et la base brute seront presque identiques. C'est une information à reporter, pas un motif pour changer silencieusement de protocole.
- Ne pas remplacer les tailles appariées par les tailles Diabetes.
- Ne pas comparer directement le Macro-F1 Hamming Chest au 0,6677 continu sans le préciser.
