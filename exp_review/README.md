# exp_review — Réponses expérimentales au reviewer

## Mission

Ce dossier regroupe les expériences ajoutées après le retour du reviewer sur l'article qui couple hachage et maintenance de la base de cas en CBR.

La mission n'est pas de refaire les expériences existantes ni de réécrire l'article. Elle consiste à produire les vérifications et les comparaisons demandées, avec des résultats bruts, des figures et des notes utilisables directement dans la réponse au reviewer et dans la version révisée du manuscrit.

Toute expérience doit être reproductible, traçable et rattachée à une demande explicite du reviewer. Les résultats existants ne doivent pas être écrasés. Les nouveaux scripts doivent rester dans `exp_review/` et réutiliser les modules des expériences existantes plutôt que les dupliquer.

## Demandes du reviewer

### 1. Réétiquetage de Camelyon16 à partir des annotations

Le reviewer accepte de placer ce travail dans les perspectives, car il est trop lourd pour la révision. En contrepartie, le texte doit présenter clairement l'étiquetage au niveau de la lame comme une limite de l'étude.

Statut dans ce dossier : aucune nouvelle expérience. Cette demande est traitée dans le texte, pas dans `exp_review/`.

### 2. Comparaison au tirage aléatoire à taux de rétention égal

Cette comparaison doit être faite avant la soumission. Le reviewer la juge peu coûteuse et estime qu'elle sera de toute façon demandée. Il note aussi que, dans le tableau sur 10 000 cas, le tirage aléatoire obtient le meilleur score, ce qui rend la comparaison difficile à éviter.

Pour E2, tirer au hasard le même nombre de cas que chaque condensation, soit 304 824, 218 081 et 150 577 cas.

Pour E1, conserver au hasard 33 % du flux.

Dans les deux cas, utiliser 3 à 5 graines et reporter la moyenne avec l'écart-type.

Le protocole d'évaluation doit rester identique à celui des bras de hachage. Les tailles exactes, les graines, les splits et les requêtes doivent être documentés.

### 3. CNN sur 100 000 cas

Le reviewer demande une mesure du temps de condensation CNN à 10 000, 30 000 et 100 000 cas. L'objectif est de montrer directement le coût quadratique au lieu de l'affirmer.

Le reviewer extrapole environ 2,5 s à 10 000 cas vers environ 4 minutes à 100 000 cas. Cette extrapolation doit être vérifiée par la mesure.

Il faut mesurer le temps réel, avec un protocole de chronométrage stable, et produire une courbe log-log avec une référence quadratique. Le Macro-F1 peut être reporté en complément, mais le temps est la mesure principale.

### 4. E2 avec tirage aléatoire sur ChestX-ray14

Le reviewer demande, si c'est faisable, de refaire E2 avec le tirage aléatoire sur ChestX-ray14. Son Macro-F1 d'environ 0,67 est nettement au-dessus du hasard, ce qui rend les écarts entre méthodes plus mesurables que sur un jeu presque saturé.

Cette partie est conditionnelle. Les embeddings ChestX-ray14 sont disponibles, mais il faut générer les codes binaires, valider le protocole de labels et vérifier que l'évaluation reste comparable à celle de Diabetes-130.

### 5. Précisions demandées sur les réponses précédentes

Le reviewer demande trois précisions.

Quel test de signification a été utilisé sur les six graines appariées, t de Student apparié ou Wilcoxon, et avec quelles valeurs p. Le manuscrit n'en parle pas encore.

La version corrigée remplace `c2/c1 ≈ 50` par `c2/c1 ≈ 5–10`, valeur déduite des mesures, avec un LSH environ 1,95 fois plus lent tout en n'inspectant que 20 à 38 % de la base. Le reviewer demande si ce paragraphe est accepté.

Les pentes de 0,4 à 0,8 doivent être rattachées à des variantes, des tailles de base et un niveau de rappel précis. Le reviewer note que sur la Figure 2 la pente du LSH est proche de 1.

## Livrables attendus

Les livrables doivent être placés dans `exp_review/` avec la structure suivante.

```text
exp_review/
├── README.md
├── AGENT_BRIEF.md
├── scripts/          # scripts d'expérience
├── results/          # CSV bruts et agrégés
└── figures/          # figures matplotlib
```

Chaque campagne doit produire au minimum un CSV par exécution, un CSV agrégé avec moyenne et écart-type, une figure et une note courte décrivant le protocole.

Les figures doivent être générées avec matplotlib, avec des légendes explicites, les unités, le nombre de graines et la définition de la barre d'erreur.

## Ce qui est hors périmètre

Le réétiquetage de Camelyon16 à partir des annotations XML n'est pas implémenté ici.

Les résultats existants de `exp2`, `exp_lsh`, `exp_falconn`, `hecbr_sota_camelyon` et `lsh_camelyon` ne doivent pas être modifiés.

Aucune valeur ne doit être inventée ou recopiée sans vérification dans le code ou dans un CSV brut.

Le manuscrit n'est pas modifié dans ce dossier. Les notes produites ici servent à préparer les réponses et les paragraphes de la version révisée.

## Règles de travail

Utiliser l'environnement `./venv/bin/python`, qui contient déjà pyarrow et les dépendances scientifiques.

Travailler en local. Les données nécessaires sont déjà présentes, notamment les embeddings ChestX-ray14 dans `data/processed/` et `kaggle/chestxray14-embeddings/`.

Ne pas lancer le réétiquetage Camelyon16.

Ne pas promettre une modification du manuscrit sans avoir vérifié le résultat expérimental correspondant.

Lorsqu'un choix méthodologique est défendable, le documenter et le défendre par les faits. Ne pas proposer de correction uniquement pour faire plaisir au reviewer.

Tout écart au protocole demandé doit être signalé dans une note et justifié.

## État actuel

Le dossier est créé. Les documents de cadrage sont présents. Les scripts et les expériences restent à implémenter.

Le fichier `AGENT_BRIEF.md` contient le contexte scientifique, l'inventaire du code et des données, les résultats déjà connus, le plan proposé et les points ouverts à challenger.
