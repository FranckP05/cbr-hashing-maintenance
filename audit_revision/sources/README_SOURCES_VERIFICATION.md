# Vérification des sources bibliographiques (24 décembre 2026)

Périmètre : trois références demandées pour le positionnement du manuscrit. Les métadonnées, résumés et le texte intégral lorsqu'il est accessible ont été vérifiés ; les différences avec notre méthode sont résumées dans `sources_verification.json`.

## 1. Arnaiz-González et al. (2016) — **partiellement vérifié**

- Référence : Á. Arnaiz-González, J.-F. Díez-Pastor, J. J. Rodríguez, C. García-Osorio, « Instance selection of linear complexity for big data », *Knowledge-Based Systems* **107** (2016) 83–95. DOI : [10.1016/j.knosys.2016.05.056](https://doi.org/10.1016/j.knosys.2016.05.056).
- Vérifié : métadonnées Crossref, OpenAlex et Semantic Scholar ; résumé (deux algorithmes d'instance selection à complexité linéaire fondés sur la LSH, évalués jusqu'à 1 million d'instances) ; code officiel GitHub [`alvarag/LSH-IS`](https://github.com/alvarag/LSH-IS), fichier `InstanceSelectionLSH.java` (variantes LSH-IS-S et LSH-IS-F, tables LSH euclidiennes AND-OR dans un filtre Weka supervisé).
- Non vérifié directement : PDF intégral ScienceDirect inaccessible (HTTP 403). Les titres de sections, numéros de pages internes et tableaux ne sont donc pas cités.
- Différences principales : hachage euclidien LSH non appris vs codes binaires appris (ITQ/HashNetV3) ; sélection supervisée d'un jeu d'entraînement un représentant par classe/bucket vs couplage récupération CBR + maintenance E1/E2 (rétention par collisions `(code,label)`, condensation par boules de Hamming, seuil `theta_H`, multi-sondes sur préfixes) ; aucun mécanisme de flux/dérive ni d'évaluation de compétence couplée.

## 2. Manku et al. (2007) — **vérifié directement (PDF intégral)**

- Référence : G. S. Manku, A. Jain, A. Das Sarma, « Detecting near-duplicates for web crawling », *Proceedings of the 16th International Conference on World Wide Web (WWW 2007)*, ACM, Banff, 2007, pp. 141–150. DOI : [10.1145/1242572.1242592](https://doi.org/10.1145/1242572.1242592).
- Sections vérifiées : §1 p.141 ; §2 SimHash p.141–142 ; §3 Hamming Distance Problem p.142–144 ; §3.1 paramètres/design p.142–143 ; §3.2 compression p.143 ; §3.3 requêtes batch p.144 ; §3.4 travaux antérieurs p.144 ; §4 résultats p.144–145 ; §4.1 choix des paramètres p.144 (64 bits, k=3 pour 8 milliards de pages) ; §5–6 p.145–147.
- Différences principales : détection de quasi-doublons web à rayon de Hamming borné k fixé via SimHash (Charikar) et tables triées permutées/blocs + compression, corpus web massif en batch ; notre travail utilise des codes appris 16–128 bits sur des features médicales, un index multi-sondes de préfixes et couple récupération et maintenance CBR (E1/E2, compétence, ex æquo, latence/mémoire). Manku ne traite ni apprentissage des codes, ni top-k exact avec ex æquo, ni maintenance de base de cas.

## 3. Norouzi et al. (2012) — **vérifié directement (PDF intégral)**

- Référence : M. Norouzi, A. Punjani, D. J. Fleet, « Fast search in Hamming space with multi-index hashing », *2012 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2012, pp. 3108–3115. DOI : [10.1109/CVPR.2012.6248043](https://doi.org/10.1109/CVPR.2012.6248043).
- Sections vérifiées : §2 Multi-Index Hashing p.3109–3110 (partition en `m` sous-chaînes disjointes, proposition de Pigeonhole, tables par sous-chaîne) ; §3 analyse des performances p.3110–3111 ; §3.1 longueur optimale `s ≈ log2 n` p.3111 ; §3.2 complexité de requête `O(b n^{H(r/b)}/log2 n)` p.3111 ; §3.3 stockage `O(nb + mn log2 n)` p.3111 ; §4 K-NN par rayon adaptatif p.3111–3112 ; §5 expériences et Table 1 p.3112–3114 ; §6 conclusion p.3114.
- Différences principales : MIH est une structure de recherche exacte en Hamming pour codes binaires fixes, avec bornes sous-linéaires sous hypothèse de codes uniformes ; il n'apprend pas les codes et ne traite pas la maintenance de base de cas. Notre contribution principale est le couplage récupération/maintenance avec codes appris et opérateurs de maintenance fondés sur les collisions/boules de Hamming ; notre index multi-sondes de préfixes (m=16 bits, L tables) est évalué empiriquement et comparé à un MIH 4×16 bits, avec traitement explicite des ex æquo (distance, index/base) et de la couverture de boule.


## Addendum — full PDFs now available in `audit_revision/` (25 December 2026)

The three reviewer-cited references are now available and were checked against their full texts: `33026.pdf` is Manku, Jain & Das Sarma (WWW 2007); `lvaretal2016ISoflinearcomplexityforbigdata.pdf` is Arnaiz-González et al. (Knowledge-Based Systems 107, 2016); `multi_index_hashing.pdf` is Norouzi, Punjani & Fleet (CVPR 2012). The earlier note that the Arnaiz publisher PDF was inaccessible is superseded. In that paper, Sections 4.1–4.2 and Algorithms 1–2 (downloaded PDF pp. 5–6) describe LSH-IS-S and LSH-IS-F; both keep at most one instance per class and bucket, with one-pass and two-pass variants.
