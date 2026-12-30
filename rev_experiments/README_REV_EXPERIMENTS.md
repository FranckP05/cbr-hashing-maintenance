# Expériences de révision — archive assainie pour GitHub

Ce dossier contient la copie publiable des expériences de révision
(*Coupling Hashing with Case-Base Maintenance*). Il a été constitué le
30 décembre 2026 à partir de `/teamspace/studios/this_studio/rev_experiments/`
(Lightning) et des dossiers locaux `audit_revision/` et `exp_review/`.

## Contenu inclus

- scripts Python et shell (`*.py`, `*.sh`), y compris les analyses du
  30 décembre 2026 sous `audit_20261230/scripts/` (multi-sondes, angles
  Camelyon16, E1 sur codes originaux, vérification ciblée Recall@10 L2) ;
- résultats tabulaires (`*.csv`), manifestes (`*.json`), logs texte (`logs/`,
  `audit_20261230/logs/`) et instantanés historiques (`legacy_snapshot/`,
  `m5_lesion_work/attempt1_contrastive_collapse/`) ;
- copie assainie de `exp_review/` à la racine du dépôt : scripts ChestX/E2,
  CNN et agrégations, résultats CSV et logs, protocoles et provenance ;
- le manifeste de patches M5 (`m5_lesion_work/m5_lesion_patch_manifest.csv`).

## Contenu volontairement exclu de Git

Les éléments suivants restent archivés sur Lightning dans
`/teamspace/studios/this_studio/rev_experiments/` (ou localement dans
`audit_revision/` pour les PDF sources) mais ne sont pas versionnés :

- `camelyon16_wsi_selected/`, `camelyon16_wsi_small/` : images WSI et masques
  bruts (`.tif`, ~26,7 Go) ;
- `camelyon16_annotations/` : annotations XML brutes (~83 Mo) ;
- `m5_lesion_work/overlays/` : planches PNG dérivées de lames ;
- `pydeps/`, `__pycache__/`, `*.pyc`, `*.so` : dépendances et caches ;
- `*.npz` : tenseurs/indices binaires dérivés (splits, features M5, indices
  des analyses du 30 décembre 2026), conformément au `.gitignore` du dépôt ;
  leurs empreintes SHA-256 figurent dans les manifestes JSON ;
- `audit_revision/*.pdf` : PDF éditeurs des trois références sources
  (conservés dans `audit_revision/` local, non redistribués dans Git) ;
- le sous-dossier dupliqué `rev_experiments/audit_revision/` : la version de
  référence est à la racine du dépôt (`audit_revision/`) ;
- les binaires et brouillons locaux de `exp_review/` : `results/cnn_diabetes_inputs.npz`
  et états CNN `.npz` (~152,6 Mo), figures PNG, DOCX/PDF, caches `__pycache__`,
  fichiers `.pid`/verrous, et les brouillons `AGENT_BRIEF.md`,
  `NOTE_REPONSE_V3.md`, `REVIEWER_RESPONSE.md` (couverts par le `.gitignore`).

## Audit du premier ajout (commit `6496420`)

- 164 fichiers texte, 11 849 741 octets, aucun fichier binaire exécutable ;
- aucune extension interdite (`.tif`, `.xml`, `.npz`, `.pkl`, `.pt`, `.png`,
  `.pdf`, `.pyc`, `.so`) ;
- recherche de secrets (jetons GitHub, clés AWS, clés privées, mots de passe)
  : 0 occurrence ;
- aucun fichier médical brut (les seules données médicales sont des résultats
  agrégés, des identifiants publics de lames CAMELYON16 et des codes binaires
  hachés) ;
- plus gros fichier ajouté : `audit_20261230/results/e1_stream_case_ids.csv`
  (5 167 654 octets), très en dessous des limites GitHub.

Les empreintes SHA-256 des fichiers ajoutés sont fournies dans
`rev_experiments/SHA256SUMS_ADDITION.txt`.

## Complément du 30 décembre 2026 : analyse 12 et `exp_review/`

- 31 fichiers ajoutés : 7 sous `rev_experiments/audit_20261230/` (script,
  log, manifeste, 3 CSV et empreintes de l'analyse 12), 23 sous `exp_review/`
  (scripts, CSV, logs, protocoles et provenance) et le présent manifeste
  d'empreintes ; 2 fichiers mis à jour (`.gitignore` et ce README) ;
- 30 fichiers de contenu texte, 501 410 octets, aucun fichier binaire
  exécutable ;
- aucune extension brute/interdite (`.tif`, `.xml`, `.npz`, `.pkl`, `.pt`,
  `.png`, `.pdf`, `.pyc`, `.so`) dans les fichiers suivis ;
- recherche de secrets (jetons GitHub, clés AWS, clés privées, mots de passe,
  en-têtes Bearer) : 0 occurrence ;
- aucun fichier médical brut ; plus gros fichier ajouté :
  `audit_20261230/results/results_12_l2_recall10_per_query.csv`
  (202 764 octets).

Les empreintes SHA-256 des fichiers du complément sont fournies dans
`rev_experiments/SHA256SUMS_COMPLEMENT_20261230.txt`.
