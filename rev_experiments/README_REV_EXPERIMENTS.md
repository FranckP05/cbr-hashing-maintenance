# Expériences de révision — archive assainie pour GitHub

Ce dossier contient la copie publiable des expériences de révision
(*Coupling Hashing with Case-Base Maintenance*). Il a été constitué le
30 décembre 2026 à partir de `/teamspace/studios/this_studio/rev_experiments/`
(Lightning) et du dossier local `audit_revision/`.

## Contenu inclus

- scripts Python et shell (`*.py`, `*.sh`), y compris les analyses du
  30 décembre 2026 sous `audit_20261230/scripts/` (multi-sondes, angles
  Camelyon16, E1 sur codes originaux) ;
- résultats tabulaires (`*.csv`), manifestes (`*.json`), logs texte (`logs/`,
  `audit_20261230/logs/`) et instantanés historiques (`legacy_snapshot/`,
  `m5_lesion_work/attempt1_contrastive_collapse/`) ;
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
  référence est à la racine du dépôt (`audit_revision/`).

## Audit avant ajout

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
