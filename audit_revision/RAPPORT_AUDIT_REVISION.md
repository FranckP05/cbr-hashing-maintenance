# Rapport d'audit reproductible — M1, M3, M5 et sources (24 décembre 2026)

Périmètre : révision *Coupling Hashing with Case-Base Maintenance*. Tous les nouveaux calculs et contrôles sont archivés sous `audit_revision/` (copie locale) et `rev_experiments/` (Lightning). **Aucun manuscrit `.tex`/`.pdf` ni fichier de bibliographie n'a été modifié.** Les conclusions restent limitées aux quatre jeux médicaux (Heart Disease, Diabetes-130, ChestX-ray14, Camelyon16) ; MNIST et Covertype sont des compléments internes à ne pas intégrer aux conclusions du papier ni à la réponse aux reviewers.

## 1. M1 — codes binaires originaux (`hecbr_codes_v4.npz`)

**Résultat (vérifié directement sur Lightning, recalcul exact).** Le NPZ original ne contient que `codes_base`/`codes_eval` (booléens) sans labels ; labels reconstruits depuis le cache Camelyon16 et le split papier (seed 42), avec `keep`/`chosen` identiques à `splits_01_camelyon.npz`. Comptage `(code, label)` par dtype structuré `[('c','<u8'),('y','<i8')]`, sans conversion `uint64 → float`.

- `codes_base` (1 000 000 × 64) : labels `538 092 / 461 908` ; `304 824` codes uniques ; `377 852` paires `(code,label)` uniques ; `73 028` codes mixtes (moyenne de pureté majoritaire 0,6075 ; médiane 0,6 ; min 0,5 ; max 0,9976) ; `p1 ∈ [0,456506, 0,528638]` ; `ΣH_bit = 63,958063` ; `H_code = 15,878634` ; **`H_(code,label) = 16,524697`** ; bucket max `32 637` ; top-5 buckets `51 620` cas ; `66,2802 %` de buckets singletons.
- `codes_eval` (300 × 64) : `150/150` ; `293` codes uniques ; `295` paires ; `2` codes mixtes (pureté 0,5) ; `p1 ∈ [0,436667, 0,556667]` ; `ΣH_bit = 63,889425` ; `H_code = 8,179636` ; `H_(code,label) = 8,192969` ; bucket max `3` ; top-5 buckets `11` cas ; `97,9522 %` singletons.
- **Important terminologique** : la colonne historique `H_joint` vaut en réalité `H_code` (entropie de la distribution des codes), pas l'entropie jointe de la paire `(code,label)`.
- **Comparaison au ré-entraînement `results_01_itq_lengths.csv` (HashNetFlex/HashNetV3 64 bits, autre protocole)** : `303 808` codes, `375 715` paires, `71 907` codes mixtes, `H_code = 15,793046`, `ΣH_bit = 63,937621`, `p1 ∈ [0,458009, 0,540340]`, bucket max `36 264`, singletons `66,7201 %`. Les deux jeux de chiffres ne doivent pas être mélangés : les nombres historiques du manuscrit (`304 824`, `H≈15,88`, bucket max `32 637`) sont corrects pour le NPZ original ; le CSV neuf correspond à un autre entraînement. Le CSV legacy `RAPPORT.md` ligne 243 (`302037/374863/32798`) est divergent/obsolète.

**Artefacts et commande.**
- Script : `audit_revision/scripts/06_audit_m1_original_codes.py` (SHA-256 `14121976…`).
- Sorties : `audit_revision/results/results_m1_original_codes_audit.csv`, `audit_revision/manifests/manifest_m1_original_codes_audit.json`, `audit_revision/logs/06_audit_m1_original_codes.log`.
- Commande (Lightning) : `/home/zeus/miniconda3/envs/cloudspace/bin/python rev_experiments/06_audit_m1_original_codes.py 2>&1 | tee rev_experiments/logs/06_audit_m1_original_codes.log` (38,6 s).
- Données : `hecbr_codes_v4.npz` SHA-256 `cb21d071…` ; `splits_01_camelyon.npz` SHA-256 `c19f4976…`.

**Statut : vérifié directement.** Limite : le NPZ ne contient pas les labels ; leur reconstruction dépend du cache/split, mais `keep`/`chosen` et les effectifs de labels concordent exactement.

## 2. M3 — angles et exposant `rho` (Diabetes-130, ChestX-ray14)

**Protocole reconstruit, faute de script archivé.** Aucun script/CSV/log d'angle n'existait dans l'archive. Protocole reconstruit et documenté dans le script : tirage sans remise de 20 300 indices par `np.random.default_rng(42).choice(n_total, 20300, replace=False)` ; 300 requêtes puis 20 000 cas de base disjoints ; normalisation L2 par ligne après centrage global éventuel ; 1-NN et top-10 par cosinus exact ; moyenne top-10 sur les 10 voisins ; paires aléatoires uniformes distinctes (20 000 par graine, 5 graines : 42, 7, 123, 2024, 99). Formule SimHash : `p(collision) = 1 - θ/180°` (ou `1 - θ_rad/π`), donc

`ρ = ln(1 - θ_top10/180) / ln(1 - θ_random/180) = ln(p_top10)/ln(p_random)`.

**Résultats recalculés** (moyenne sur 5 graines pour l'aléatoire ; plage entre graines de `rho`) :

| Jeu | Variante | θ 1-NN | θ top-10 | θ aléatoire | ρ [min–max] | p_top10 / p_random |
|---|---|---:|---:|---:|---:|---:|
| Diabetes-130 (d=390) | non centré | 27,028° | 30,101° | 51,459° ± 0,031° | 0,5435 [0,5431–0,5440] | 0,83277 / 0,71412 |
| Diabetes-130 (d=390) | centré | 45,096° | 50,282° | 89,951° ± 0,074° | 0,4730 [0,4724–0,4735] | 0,72065 / 0,50027 |
| ChestX-ray14 (d=1024) | non centré | 16,582° | 19,070° | 50,607° ± 0,070° | 0,3392 [0,3383–0,3399] | 0,89406 / 0,71885 |
| ChestX-ray14 (d=1024) | centré | 27,661° | 31,851° | 89,739° ± 0,127° | 0,2821 [0,2812–0,2826] | 0,82305 / 0,50145 |

Les paires aléatoires expliquent l'essentiel des petits écarts avec les valeurs de travail antérieures (Diabetes non centré 51,8° / rho 0,539 ; Chest non centré 50,4° / 0,341 ; Chest centré 89,7° ; rho 0,339/0,341). Les θ 1-NN/top-10 et les variantes centrées sont reproduits à ≤0,05° près.

**Artefacts et commande.**
- Script : `audit_revision/scripts/07_audit_m3_angles_rho.py` (SHA-256 `404596a6…`; exécuté localement, données absentes de Lightning).
- Sorties : `audit_revision/results/results_m3_angles_rho.csv`, `results_m3_random_pair_seeds.csv`, `audit_revision/manifests/manifest_m3_angles_rho.json`, `audit_revision/logs/07_audit_m3_angles_rho.log`.
- Commande locale : `/home/customizer/Downloads/Research/Hashing/code/venv/bin/python <script> --out /tmp/opencode/audit/m3_output 2>&1 | tee /tmp/opencode/audit/m3_angles.log` (25,4 s).
- Données et SHA-256 (dans le manifeste) : `diabetic_data.csv` `0689e7ec…`, `chestxray14_embeddings.parquet` `a37888cb…`, `chestxray14_labels.parquet` `3763cb01…`.

**Statut : partiellement vérifié / recalcul reproductible.** Les angles et `rho` sont recalculés et reproductibles avec le protocole reconstruit ; le protocole exact d'origine n'est pas archivé, donc les valeurs historiques ne sont pas « reproduites à l'identique » mais remplacées par ces valeurs documentées. Les données locales n'ont pas été recopiées sur Lightning.

## 3. M5 — expérience lésionnelle CAMELYON16

**Audit indépendant final : 42 contrôles, 0 échec (`all_checks_ok=True`), 118,2 s.** Le script relit directement sur Lightning les XML, WSI, masques officiels, masques de tissu, features NPZ, splits NPZ, manifeste de patches et CSV M5.

**Points vérifiés directement.**
- **Lames/splits** : 14 lames exhaustivement annotées, rôles `base=[test_026,test_073,test_114,tumor_058]` (960 patches), `stream=[test_040,tumor_078]` (480), `val=[test_016,tumor_031]` (480), `test=[test_002,test_027,test_108,tumor_011,tumor_064,tumor_102]` (1 373 = 720 négatifs / 653 positifs) ; rôles disjoints, inclus dans `split_slides(seed=42)`, aucune fuite de lame test.
- **Patches** : 3 293 lignes, `row_index` séquentiel, `patch_id` unique, grille 448 px niveau 0 → 224 px niveau 1, grille alignée/non chevauchante, manifeste/features/splits alignés (`X` : `(3293,512) float32`, finie, `y`/`row_index` exacts).
- **Annotations/labels** : 14 WSI/XML/masques/tissus présents ; couverture XML/tissu recalculée (écart max `5,0e-5`) ; règle positive `Tumor − Exclusion ≥ 0,50` et négative `Exclusion=0 + tissu ≥ 0,50` : 0 erreur sur les 3 293 patches ; IoU XML vs masque officiel recalculé identique au manifeste, plage `0,9863` (`tumor_031`) à `0,9984` (`tumor_058`).
- **Features** : ré-extraction indépendante de 5 patches (rôles différents) → cosinus `1.000000`, `max_abs = 0.00000`.
- **CSV M5** : 1 226 lignes ; 18 configurations ITQ/HashNetV3 × L={32,48,64} × seeds {42,7,123} ; contrôles E1/E2 appariés en taille (E2 : `kept_n = n_base_index` ; E1 : `n_base_index = 960 + kept_n`, 10 tirages aléatoires par permutation de flux) ; `shared_index_vector=True` partout. Les NaN concernent uniquement `kept_n`, `kept_frac_pct`, `rejected_pct` pour les 20 lignes `full` (18) et `continuous_knn10`/`continuous_logreg` (2), ce qui est attendu. 900 lignes `e1_random`, 180 `e2_random`, 90 `e1_main` (3 seeds × 5 permutations × 2 encodeurs × 3 L), 18 `full`/`e2_main`/`e1_add_all`.
- **Absence de fuite** : inspecté dans le code : `StandardScaler.fit` et encodeurs ajustés sur la base (`base` seulement) ; test jamais utilisé pour l'ajustement ni le choix.
- **Résultats (moyennes sur 3 graines modèle ; valeurs du CSV vérifiées)** : 10-NN continu F1 test `0,9227`, logreg `0,9096`. ITQ 32/48/64 : F1_full `0,8915/0,8980/0,9023`, F1_E2 `0,9108/0,9081/0,9076`, conservés E2 `81,49/91,25/94,86 %`, rejet E1 `17,15/6,46/3,40 %`. HashNetV3 32/48/64 : F1_full `0,8448/0,8577/0,8553`, F1_E2 `0,8314/0,8599/0,8625`, conservés `38,23/48,61/52,01 %`, rejet E1 `57,22/45,49/36,74 %`. Les contrôles aléatoires stratifiés appariés donnent des F1 comparables (pas de supériorité propre de la maintenance par codes).
- **Protocole HashNetV3 M5 vs `train_hecbr_v4.py`** : même architecture `HashNetFlex`/`HashNetV3` (3×512 BN+ReLU, tanh, sortie 512→L) et même perte ranking + decenter + quantification, mais **variante de protocole** : features ResNet18 ImageNet gelé 512-D sur 3 293 patches/14 lames (vs cache SimCLR 512-D, 399 lames/4 886 434 patches) ; entraînement sur 960 patches base/4 lames (vs M=20 000 trainval) ; paires sur features standardisées **sans** L2 (vs cache L2-normalisé) ; 80 époques / batch 128 / lr 1e-3 (vs 20 / 1024 / 2e-4) ; L∈{32,48,64} / seeds {42,7,123} (vs L=64 / seed 0) ; usage lésionnel E1/E2 sur test 1 373 patches (vs benchmark glissé-lame 1M/300). Tableau complet : `audit_revision/results/results_audit_m5_comparison.csv`.

**Artefacts et commande.**
- Script : `audit_revision/scripts/08_audit_m5.py` (SHA-256 `96cc2dfe…`).
- Sorties : `audit_revision/results/results_audit_m5.csv`, `results_audit_m5_comparison.csv`, `results_audit_m5_iou.csv`, `audit_revision/manifests/manifest_audit_m5.json`, `audit_revision/logs/08_audit_m5.log`.
- Commande (Lightning, `PYTHONPATH` requis pour `openslide`) : `PYTHONPATH=/teamspace/studios/this_studio/rev_experiments/pydeps /home/zeus/miniconda3/envs/cloudspace/bin/python rev_experiments/08_audit_m5.py 2>&1 | tee rev_experiments/logs/08_audit_m5.log`.
- Données déterminantes : `m5_lesion_patch_manifest.csv` `0cdbf5ab…` ; `features_m5_lesion.npz` `8b596f4f…` ; `splits_m5_lesion.npz` `f16148be…` ; `results_m5_camelyon_lesion.csv` `e1814ade…` ; manifests M5 `2afd025d…` / `2b1daba0…` / `f3a5a3b1…` ; scripts M5 `869f7405…` / `933cb098…` / `9c177e46…`.

**Statut : vérifié directement pour les données, labels, splits, features, CSV et protocole ; non reproduit pour l'entraînement.** Les codes binaires M5 et les 18 entraînements ne sont pas archivés/ré-entraînés ; l'audit repose sur les sorties et le code inspecté. Limites : 14/399 lames, 3 293 patches équilibrés artificiellement, un seul extracteur gelé ResNet18.

## 4. Sources bibliographiques (M6)

Détail complet dans `audit_revision/sources/README_SOURCES_VERIFICATION.md` et `sources_verification.json` (métadonnées dans `sources/metadata/`).

- **Arnaiz-González et al. (2016)** — *Knowledge-Based Systems* 107:83–95, DOI `10.1016/j.knosys.2016.05.056`. **Partiellement vérifié** : métadonnées Crossref/OpenAlex/Semantic Scholar, résumé (instance selection linéaire par LSH jusqu'à 1 M d'instances), code officiel GitHub `alvarag/LSH-IS` (`InstanceSelectionLSH.java`, variantes LSH-IS-S/LSH-IS-F, tables euclidiennes AND-OR). PDF éditeur/ScienceDirect et ResearchGate bloqués (403) : numéros de pages internes/sections non consultés directement, à ne pas citer.
- **Manku, Jain & Das Sarma (2007)** — *WWW 2007*, pp. 141–150, DOI `10.1145/1242572.1242592`. **Vérifié directement (PDF intégral)** : SimHash (Charikar), empreintes 64 bits et k=3 pour 8 B de pages, tables triées par permutations/préfixes de `p_i` bits, compression, requêtes batch MapReduce. Différences : pas de codes appris, pas de top-k exact avec ex æquo, pas de maintenance de base de cas ni de rétention/condensation.
- **Norouzi, Punjani & Fleet (2012)** — *IEEE CVPR 2012*, pp. 3108–3115, DOI `10.1109/CVPR.2012.6248043`. **Vérifié directement (PDF intégral)** : multi-index hashing, partition en `m` sous-chaînes disjointes, proposition de Pigeonhole, recherche exacte par tables + vérification, K-NN par rayon adaptatif ; §3.1–3.3 p.3110–3111 (`s ≈ log2 n`, coût `O(b n^{H(r/b)}/log2 n)`, stockage `O(nb + mn log2 n)`), §4 p.3111–3112, Table 1 p.3113. Différences : structure de recherche exacte pour codes fixés, sans apprentissage des codes ni maintenance CBR ; notre index multi-sondes de préfixes (m=16) est comparé empiriquement à un MIH 4×16.

## 5. Tableau final de synthèse

| Point | Statut | Base de la conclusion |
|---|---|---|
| **M1** — codes originaux 64 bits | **Vérifié directement** | Recalcul exact sur `hecbr_codes_v4.npz` et `splits_01_camelyon.npz` ; labels reconstruits vérifiés par effectifs/`keep`/`chosen`. Distinction claire original (304 824 codes / 377 852 paires) vs ré-entraînement CSV (303 808 / 375 715). |
| **M3** — angles et `rho` Diabetes/Chest | **Partiellement vérifié** | Recalcul reproductible complet et archivé, protocole reconstruit documenté ; protocole d'origine non archivé → valeurs antérieures non reproduites à l'identique, petites différences dues aux paires aléatoires. Données locales absentes de Lightning. |
| **M5** — expérience lésionnelle CAMELYON16 | **Vérifié directement (données/labels/splits/features/CSV/protocole)** ; **non reproduit** pour ré-entraînement/codes | Audit indépendant 42/42 OK sur XML/WSI/masques/features/CSV ; limites : 14 lames, 3 293 patches, 1 extracteur gelé, codes non archivés, 18 configurations non ré-entraînées. |
| **Sources** (Arnaiz / Manku / Norouzi) | **Manku et Norouzi vérifiés directement ; Arnaiz partiellement vérifié** | PDF intégraux lus pour Manku/Norouzi ; Arnaiz limité aux métadonnées/résumé/code officiel (PDF 403). |
| **M2/M4/E3** (hors audit demandé) | Non réaudités ici | Travail antérieur archivé ; conclusions descriptives uniquement ; MNIST/Covertype restent secondaires internes. |

## 6. Intégrité des fichiers

- `audit_revision/manifests/manifest_sha256_audit.txt` : 192 lignes SHA-256 des artefacts d'audit et fichiers de données déterminants côté Lightning (scripts 06/07/08, logs, CSV, manifests, M5, données M1, XML 160, cache WSI).
- `audit_revision/manifests/SHA256SUMS_AUDIT_REVISION.txt` : SHA-256 de tous les livrables locaux `audit_revision/` (hors ce fichier lui-même), vérifiés identiques aux copies originales distantes pour les 15 artefacts d'audit (scripts/logs/CSV/manifests).
