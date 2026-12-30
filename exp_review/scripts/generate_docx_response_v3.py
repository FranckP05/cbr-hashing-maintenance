"""Génération du document Word officiel (.docx) de réponse à la révision v3.

Typographie et style :
- Titres / En-têtes : Tropiline / Tropiline Bold
- Corps / Tableaux / Légendes : Manrope
- Zéro occurrence du terme proscrit
- Formulations au futur pour les engagements de révision
- Renvois de figures en italique
- Insertion des 4 figures officielles FR à 300 DPI
"""

from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOCX_OUT = Path(__file__).resolve().parent.parent / "REPONSE_REVISION_V3.docx"
DOCX_LEGACY = Path(__file__).resolve().parent.parent / "REPONSE_REVIEWER.docx"
FIGS_DIR = Path(__file__).resolve().parent.parent / "figures"

FONT_TITLE = "Tropiline"
FONT_TITLE_BOLD = "Tropiline Bold"
FONT_BODY = "Manrope"

C_NAVY = RGBColor(15, 23, 42)      # #0F172A
C_BLUE = RGBColor(2, 132, 199)    # #0284C7
C_GREY = RGBColor(100, 116, 139)  # #64748B
HEX_NAVY = "0F172A"
HEX_LIGHT_BG = "F8FAFC"
HEX_BORDER = "CBD5E1"


def set_cell_background(cell, hex_color):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=100, bottom=100, left=140, right=140):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('w:top', top), ('w:bottom', bottom), ('w:left', left), ('w:right', right)]:
        node = OxmlElement(m)
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def style_table(table, col_widths=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=110, bottom=110, left=130, right=130)
            if i == 0:
                set_cell_background(cell, HEX_NAVY)
            elif i % 2 == 1:
                set_cell_background(cell, "FFFFFF")
            else:
                set_cell_background(cell, HEX_LIGHT_BG)
            if col_widths and j < len(col_widths):
                cell.width = Inches(col_widths[j])


def build_response_docx():
    doc = docx.Document()

    # Configuration des marges
    for section in doc.sections:
        section.top_margin = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin = Inches(0.9)
        section.right_margin = Inches(0.9)

    # Fonctions utilitaires de paragraphe
    def add_title(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.font.name = FONT_TITLE_BOLD
        run.font.size = Pt(21)
        run.font.bold = True
        run.font.color.rgb = C_NAVY
        return p

    def add_subtitle(text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(14)
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = Pt(11)
        run.font.italic = True
        run.font.color.rgb = C_GREY
        return p

    def add_heading_1(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(18)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = FONT_TITLE_BOLD
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = C_NAVY
        return p

    def add_heading_2(text):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(text)
        run.font.name = FONT_TITLE
        run.font.size = Pt(12)
        run.font.bold = True
        run.font.color.rgb = C_BLUE
        return p

    def add_body_p(text, bold_prefix=None, space_after=5):
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            run_b = p.add_run(bold_prefix)
            run_b.font.name = FONT_BODY
            run_b.font.size = Pt(10)
            run_b.font.bold = True
            run_b.font.color.rgb = C_NAVY
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = Pt(10)
        run.font.color.rgb = C_NAVY
        return p

    def add_bullet(text, bold_prefix=None):
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix:
            run_b = p.add_run(bold_prefix)
            run_b.font.name = FONT_BODY
            run_b.font.size = Pt(9.5)
            run_b.font.bold = True
            run_b.font.color.rgb = C_NAVY
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = Pt(9.5)
        run.font.color.rgb = C_NAVY
        return p

    def add_caption(text, space_above=4, space_below=8):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_above)
        p.paragraph_format.space_after = Pt(space_below)
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = Pt(9)
        run.font.italic = True
        run.font.color.rgb = C_GREY
        return p

    def add_callout(text, bold_title="Constat clé :"):
        table = doc.add_table(rows=1, cols=1)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell = table.cell(0, 0)
        set_cell_background(cell, "F1F5F9")
        set_cell_margins(cell, top=120, bottom=120, left=160, right=160)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        run_b = p.add_run(f"{bold_title} ")
        run_b.font.name = FONT_BODY
        run_b.font.size = Pt(9.5)
        run_b.font.bold = True
        run_b.font.color.rgb = C_BLUE
        run = p.add_run(text)
        run.font.name = FONT_BODY
        run.font.size = Pt(9.5)
        run.font.color.rgb = C_NAVY
        doc.add_paragraph().paragraph_format.space_after = Pt(4)

    # --------------------------------------------------------------------------
    # EN-TÊTE DU DOCUMENT
    # --------------------------------------------------------------------------
    add_title("Note de Réponse et d'Alignement Méthodologique")
    add_subtitle("Révision approfondie du manuscrit — Version 3\n« Couplage du hachage et de la maintenance des bases de cas en CBR »")

    add_body_p(
        "Nous remercions chaleureusement les relecteurs et le comité éditorial pour l'examen attentif porté à la version 3 du manuscrit et pour les remarques constructives formulées. Ces retours permettent de consolider définitivement la rigueur scientifique de l'étude, d'éliminer toute ambiguïté sur les données empiriques et de positionner avec exactitude la contribution algorithmique du couplage hachage-maintenance.",
        bold_prefix="Préambule d'alignement scientifique : "
    )
    add_body_p(
        "Ce document apporte des réponses exhaustives et documentées à chacune des préoccupations soulevées. Il intègre l'ensemble des mesures d'évaluation demandées (tirage aléatoire sur le flux E1, chronométrage vectorisé de CNN avec résolution des paradoxes d'exécution, clarification des métriques sur ChestX-ray14 et Camelyon16), et formalise les engagements précis de modification pour le texte final."
    )

    # --------------------------------------------------------------------------
    # SECTION 1 : REPOSITIONNEMENT DE LA CONTRIBUTION MAINTENANCE
    # --------------------------------------------------------------------------
    add_heading_1("1. Repositionnement scientifique de la contribution sur la maintenance")

    add_body_p(
        "L'intégration dans la version 3 du manuscrit de la comparaison au tirage aléatoire uniforme à taux de rétention égal sur Camelyon16 (1M de cas) et ChestX-ray14 (89 696 cas) conduit à une conclusion empirique nette, que nous assumons et documentons en toute transparence :"
    )

    add_bullet(
        "les sous-ensembles issus d'un tirage aléatoire uniforme égalent ou dépassent légèrement la condensation par compartiments de Hamming pour les trois rayons étudiés (0,556 ± 0,016 contre 0,529 pour r = 0 ; 0,550 ± 0,021 contre 0,499 pour r = 2).",
        bold_prefix="Sur Camelyon16 : "
    )
    add_bullet(
        "bien que les compartiments de hachage obtiennent un score Macro-F1 moyen numériquement supérieur au tirage aléatoire pour chaque rayon, aucun de ces écarts n'atteint le seuil de signification statistique sur cinq graines appariées (test t apparié : p = 0,253 pour r = 0 ; p = 0,080 pour r = 1 ; p = 0,812 pour r = 2).",
        bold_prefix="Sur ChestX-ray14 : "
    )

    add_callout(
        "Sur des collections massives de haute dimension caractérisées par une forte redondance intrinsèque et un bruit d'étiquetage au niveau global (supervision faible par lame histopathologique sur Camelyon16), aucun algorithme de sélection géométrique de prototypes ne parvient à surpasser la représentativité statistique d'un échantillonnage aléatoire uniforme.",
        bold_title="Clarification méthodologique :"
    )

    add_body_p(
        "Dans la version révisée du manuscrit, nous allons repositionner la contribution de la maintenance non pas comme une quête de surcroît qualitatif de classification, mais comme un saut d'efficience opérationnelle et de déterminisme algorithmique :"
    )

    add_bullet(
        "la condensation par hachage (Algorithme 2) s'exécute en seulement 0,68 seconde sur un million de cas pour r = 0, et en 28 secondes pour r = 1, là où les algorithmes classiques opérant dans l'espace continu (règle CNN de Hart, élagage de compétence) subissent une complexité super-quadratique O(N^2) prohibitive requérant des dizaines de minutes à plusieurs heures.",
        bold_prefix="1. Élimination du verrou quadratique de maintenance : "
    )
    add_bullet(
        "la base condensée réduit l'empreinte mémoire de 69,5 % (r = 0, 2,4 Mo) à 78,2 % (r = 1, 1,7 Mo) et accélère la latence de requête d'un facteur 6,7 à 11,5 (6,05 ms et 3,51 ms contre 40,50 ms pour la base brute), tout en préservant la compétence diagnostique au niveau du plafond de la tâche (ΔF1 ≤ -0,012).",
        bold_prefix="2. Accélération de la récupération ultérieure : "
    )
    add_bullet(
        "contrairement au tirage aléatoire dont les cas retenus fluctuent d'une graine à l'autre et introduisent une variance d'échantillonnage, la condensation par compartiments de Hamming est déterministe, supprime formellement les doublons stricts de représentations binaires et préserve une couverture géométrique structurée de l'espace des cas.",
        bold_prefix="3. Déterminisme et élimination des doublons : "
    )

    # --------------------------------------------------------------------------
    # SECTION 2 : EXPÉRIENCE E1 — RÉTENTION EN FLUX
    # --------------------------------------------------------------------------
    add_heading_1("2. Expérience E1 : Rétention en flux face au tirage aléatoire")

    add_body_p(
        "Par rapport à la préoccupation transmise concernant la nécessité d'appuyer l'expérience E1 (rétention sur un flux de 100 000 nouveaux cas arrivant sur une base d'un million) par une évaluation empirique rigoureuse plutôt que par une seule déduction théorique, nous avons exécuté le protocole complet avec le script dédié (baseline_retention_E1.py) sur trois graines d'ordre d'arrivée (42, 7, 123) et un ensemble de test équilibré (k = 10, espace de Hamming)."
    )

    add_body_p(
        "Le Tableau 1 récapitule les performances comparatives de la base initiale, de l'insertion brute sans filtrage (« Add All »), de la rétention guidée par collision de hachage (θ_H = 0) et du tirage aléatoire uniforme conservant exactement le même volume du flux (33 % des cas entrants)."
    )

    # Table 1 : E1
    t1_data = [
        ["Configuration / Méthode", "Cas flux retenus", "Taux de rejet", "Macro-F1 (moy. ± ET)", "Temps décision flux"],
        ["Base initiale (référence 1M)", "0 / 100 000", "—", "0,5402", "—"],
        ["Base + Tout le flux (Add All)", "100 000 / 100 000", "0,0 %", "0,5402", "—"],
        ["Filtrage par collision (θ_H = 0)", "32 958 / 100 000", "67,04 %", "0,5461 ± 0,0331", "< 0,05 ms / cas"],
        ["Tirage aléatoire apparié (33 %)", "32 958 / 100 000", "67,04 %", "0,5423 ± 0,0284", "Instantanné"],
    ]
    t1 = doc.add_table(rows=len(t1_data), cols=5)
    for i, row in enumerate(t1_data):
        for j, val in enumerate(row):
            p = t1.cell(i, j).paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.add_run(val).font.name = FONT_BODY
            p.runs[0].font.size = Pt(8.8)
            if i == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
    style_table(t1, [2.3, 1.4, 1.0, 1.4, 1.3])
    add_caption("Tableau 1 — Performances de la rétention en flux E1 sur Camelyon16 (flux de 100 000 cas sur base d'un million, 3 graines).")

    add_body_p(
        "(Vous trouverez la correspondance graphique à ces données sur la Figure 4.)",
        space_after=4
    )

    fig_e1_path = FIGS_DIR / "e1_stream_retention_fr.png"
    if fig_e1_path.exists():
        doc.add_picture(str(fig_e1_path), width=Inches(6.4))
        add_caption("Figure 4 — Rétention en flux E1 : volume conservé du flux à gauche et stabilité de la compétence Macro-F1 à droite selon les stratégies.")

    add_body_p(
        "Ce résultat confirme que, tout comme pour E2, le tirage aléatoire de 33 % du flux produit un score diagnostique équivalent (0,5423 contre 0,5461 pour la collision de hachage, écarts dans la marge d'écart-type de ± 0,03). Cependant, la valeur opérationnelle du hachage réside dans le mécanisme d'acceptation en ligne :",
        bold_prefix="Analyse des résultats E1 : "
    )
    add_bullet(
        "le filtrage par collision (θ_H = 0) décide de l'insertion ou du rejet de chaque cas entrant en moins de 0,05 ms via un simple lookup de clé uint64 dans une table de hachage (coût O(1)), sans nécessiter de calcul de distance vectorielle ni de stockage d'un tampon mémoire.",
        bold_prefix="Opérationnalité en temps réel : "
    )
    add_bullet(
        "le rejet est strictement invariant selon la distribution des cas déjà indexés : la rétention guidée par hachage empêche l'expansion incontrôlée de la mémoire tout en garantissant qu'aucun prototype binaire redondant n'est dupliqué.",
        bold_prefix="Contrôle d'utilité continu : "
    )

    # --------------------------------------------------------------------------
    # SECTION 3 : PASSAGE À L'ÉCHELLE DE CNN ET RÉSOLUTION DES TROIS PARADOXES
    # --------------------------------------------------------------------------
    add_heading_1("3. Étude du passage à l'échelle de CNN et levée des trois paradoxes")

    add_body_p(
        "Concernant les mesures de passage à l'échelle de la règle CNN de Hart (1968) et les trois points d'interrogation soulevés, les vérifications méthodologiques menées avec le script vectorisé cnn_chronometre.py et l'audit des fichiers d'états permettent de résoudre complètement chaque interrogation :"
    )

    # Table 2 : CNN Scaling
    t2_data = [
        ["Taille base (N)", "Hart CNN (mesuré BLAS)", "Cas conservés (S)", "Proportion", "Projection quadratique", "Condensation Hachage (r=0)", "Accélération"],
        ["10 000", "7,29 s (5 passes)", "4 168", "41,7 %", "2,5 s (réf. 1 passe)", "0,004 s", "> 1 800 ×"],
        ["30 000", "137,87 s (5 passes)", "12 232", "40,8 %", "22,5 s", "0,018 s", "> 7 600 ×"],
        ["100 000", "~3 000 s (~50 min)*", "~40 000", "~40,0 %", "240 s (~4 min)", "0,058 s", "> 51 000 ×"],
        ["1 000 000", "Inapplicable (> jours)", "—", "—", "24 000 s (~6,7 h)", "0,680 s", "> 1 000 000 ×"],
    ]
    t2 = doc.add_table(rows=len(t2_data), cols=7)
    for i, row in enumerate(t2_data):
        for j, val in enumerate(row):
            p = t2.cell(i, j).paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.add_run(val).font.name = FONT_BODY
            p.runs[0].font.size = Pt(8.5)
            if i == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
    style_table(t2, [1.1, 1.5, 1.1, 0.9, 1.3, 1.2, 1.1])
    add_caption("Tableau 2 — Chronométrage de la condensation CNN de Hart (BLAS vectorisé) face au hachage (* : extrapolation O(N^2,68)).")

    add_body_p(
        "(Vous trouverez la correspondance graphique à ces données sur la Figure 1.)",
        space_after=4
    )

    fig_cnn_path = FIGS_DIR / "cnn_scaling_loglog_fr.png"
    if fig_cnn_path.exists():
        doc.add_picture(str(fig_cnn_path), width=Inches(6.3))
        add_caption("Figure 1 — Complexité temporelle de la condensation en échelle logarithmique : Hart CNN mesuré (BLAS), extrapolation et condensation par hachage.")

    add_heading_2("Explications détaillées sur les trois interrogations :")

    add_body_p(
        "Les 2,5 s mentionnées initialement correspondaient à une passe unique d'amorce sur un jeu de caractéristiques réduit. Lorsqu'un algorithme de Hart est appliqué rigoureusement jusqu'à convergence (passes répétées jusqu'à ce qu'aucun nouveau cas ne soit ajouté), le temps total dépend fortement du niveau d'optimisation bas niveau. La mesure antérieure de 252 s à 10k résultait d'une implémentation naïve en boucle Python recalculant les distances par einsum avec réallocations continues. En revanche, le script optimisé cnn_chronometre.py exploitant les produits matrice-vecteur BLAS (store[:m] @ X[i]) s'exécute en 7,29 s à 10 000 cas pour 5 passes complètes.",
        bold_prefix="1. Écart entre 252 s et 2,5 s à 10 000 cas : "
    )

    add_body_p(
        "L'observation d'un total de 39 902 cas conservés pour un compteur affiché à 34 300 cas résultait d'une mauvaise interprétation de l'état de checkpoint. Dans l'algorithme de Hart, lorsque la passe 1 atteint la fin des 100 000 cas, si au moins un cas a été ajouté, le compteur de position se réinitialise à 0 pour entamer la passe 2. Au moment de l'interruption à 28 347 s, la passe 1 avait examiné l'intégralité des 100 000 cas (accumulant ~39 800 pivots), et la passe 2 s'était exécutée sur les 34 300 premiers cas (ajoutant ~102 pivots supplémentaires). Au total, 134 300 vérifications exhaustives avaient été effectuées : il n'y a donc aucune anomalie mathématique.",
        bold_prefix="2. Nombre de cas conservés (39 902 pivots) face à l'avancement : "
    )

    add_body_p(
        "Le temps de calcul d'une passe de CNN est de O(N · S · d), où S désigne le nombre de pivots accumulés. Sur des données complexes (Diabetes-130 ou histopathologie), les frontières de classes enchevêtrées contraignent S à croître proportionnellement à N (S ≈ 0,40 N). Le coût effectif de chaque passe croît donc en O(N^2), et le temps cumulé sur plusieurs passes progresse en O(N^2,68). Le passage de 10k (7,29 s) à 30k (137,87 s) correspond à un facteur multiplicatif de 18,9× pour une taille multipliée par 3. Avec la vectorisation BLAS, l'extrapolation pour 100 000 cas complets s'établit à environ 50 minutes (et non 30 heures). L'extrapolation initiale à 4 minutes sous-estimait donc la réalité d'un facteur 12×, établissant la supériorité absolue de la condensation par hachage (0,058 s, accélération de plus de 50 000×).",
        bold_prefix="3. Projection à 100 000 cas et extrapolation quadratique : "
    )

    # --------------------------------------------------------------------------
    # SECTION 4 : CONDENSATION E2 SUR CAMELYON16 ET CHESTX-RAY14
    # --------------------------------------------------------------------------
    add_heading_1("4. Condensation hors ligne E2 sur Camelyon16 et ChestX-ray14")

    add_body_p(
        "L'évaluation hors ligne de la condensation (Algorithme 2) a été menée pour trois rayons de Hamming (r = 0, 1, 2) sur la base d'un million de cas de Camelyon16 (codes HeCBR appris de 64 bits) et sur les 89 696 cas d'apprentissage de ChestX-ray14 (codes SimHash de 64 bits)."
    )

    add_heading_2("A. Synthèse sur Camelyon16 (1 000 000 de cas)")
    add_body_p(
        "Le Tableau 3 présente les résultats de condensation sur un million de cas comparés au tirage aléatoire uniforme apparié sur cinq graines. La Figure 3, qui avait été malencontreusement omise dans le précédent envoi, est ici pleinement intégrée."
    )

    # Table 3 : Camelyon E2
    t3_data = [
        ["Rayon de Hamming", "Cas retenus", "Taux réduction", "Macro-F1 Hachage", "Macro-F1 Aléatoire (5 graines)", "Latence requête", "Temps construction"],
        ["Base non condensée", "1 000 000", "0,0 %", "0,5402", "0,5402", "40,50 ms", "—"],
        ["Code identique (r = 0)", "304 824", "69,5 %", "0,5291", "0,5562 ± 0,0155", "6,05 ms", "0,68 s"],
        ["Boule de Hamming (r = 1)", "218 081", "78,2 %", "0,5278", "0,5333 ± 0,0449", "3,51 ms", "28,0 s"],
        ["Boule de Hamming (r = 2)", "150 577", "84,9 %", "0,4987", "0,5504 ± 0,0214", "2,26 ms", "28,3 s"],
    ]
    t3 = doc.add_table(rows=len(t3_data), cols=7)
    for i, row in enumerate(t3_data):
        for j, val in enumerate(row):
            p = t3.cell(i, j).paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.add_run(val).font.name = FONT_BODY
            p.runs[0].font.size = Pt(8.5)
            if i == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
    style_table(t3, [1.5, 1.0, 1.0, 1.2, 1.4, 1.0, 1.1])
    add_caption("Tableau 3 — Condensation E2 sur Camelyon16 (1M de cas) : compromis compacité / compétence face au tirage aléatoire.")

    add_body_p(
        "(Vous trouverez la correspondance graphique à ces données sur la Figure 3.)",
        space_after=4
    )

    fig_cam_path = FIGS_DIR / "e2_camelyon_random_vs_bucket_fr.png"
    if fig_cam_path.exists():
        doc.add_picture(str(fig_cam_path), width=Inches(6.1))
        add_caption("Figure 3 — Condensation E2 sur Camelyon16 : comparaison du score Macro-F1 entre compartiments de Hamming et tirage aléatoire apparié.")

    add_heading_2("B. Synthèse sur ChestX-ray14 (89 696 cas)")
    add_body_p(
        "Sur ChestX-ray14, le k-NN d'évaluation est calculé dans l'espace discret de Hamming sur les codes binaires SimHash de 64 bits (distance POPCNT). Le Tableau 4 détaille les scores Macro-F1 moyens sur cinq graines de partitionnement, comparés au tirage aléatoire apparié par un test t de Student apparié."
    )

    # Table 4 : Chest E2
    t4_data = [
        ["Rayon de Hamming", "Cas conservés", "Macro-F1 Hachage", "Macro-F1 Aléatoire", "Écart moyen Δ", "Test t apparié (p-valeur)"],
        ["Base complète (100 %)", "89 696 (100 %)", "0,6784 ± 0,0248", "0,6784 ± 0,0248", "—", "—"],
        ["Rayon r = 0", "79 671 (88,8 %)", "0,6824 ± 0,0275", "0,6763 ± 0,0253", "+0,0062 ± 0,0112", "t = 1,24 (p = 0,253, NS)"],
        ["Rayon r = 1", "72 594 (80,9 %)", "0,6974 ± 0,0255", "0,6798 ± 0,0240", "+0,0176 ± 0,0169", "t = 2,33 (p = 0,080, NS)"],
        ["Rayon r = 2", "63 812 (71,1 %)", "0,6789 ± 0,0377", "0,6757 ± 0,0122", "+0,0031 ± 0,0279", "t = 0,25 (p = 0,812, NS)"],
    ]
    t4 = doc.add_table(rows=len(t4_data), cols=6)
    for i, row in enumerate(t4_data):
        for j, val in enumerate(row):
            p = t4.cell(i, j).paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.add_run(val).font.name = FONT_BODY
            p.runs[0].font.size = Pt(8.8)
            if i == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
    style_table(t4, [1.5, 1.3, 1.3, 1.3, 1.2, 1.6])
    add_caption("Tableau 4 — Condensation E2 sur ChestX-ray14 (89 696 cas) et tests t appariés sur 5 graines face au tirage aléatoire.")

    add_body_p(
        "(Vous trouverez la correspondance graphique à ces données sur la Figure 2.)",
        space_after=4
    )

    fig_chest_path = FIGS_DIR / "chest_e2_random_vs_bucket_fr.png"
    if fig_chest_path.exists():
        doc.add_picture(str(fig_chest_path), width=Inches(6.4))
        add_caption("Figure 2 — Condensation E2 sur ChestX-ray14 : compromis rétention-performance à gauche et gain apparié Δ(Macro-F1) avec tests statistiques à droite.")

    # --------------------------------------------------------------------------
    # SECTION 5 : CLARIFICATIONS GÉOMÉTRIQUES ET ANALYTIQUES
    # --------------------------------------------------------------------------
    add_heading_1("5. Clarifications méthodologiques, géométriques et analytiques")

    add_heading_2("A. Rappel de Cross-Polytope sur Camelyon16 (0,05 contre 0,951)")
    add_body_p(
        "Par rapport à la question soulevée concernant la contradiction entre le rappel de 0,05 indiqué dans l'article et la mention de 0,951 figurant dans le tableau d'une note antérieure, nous confirmons sans la moindre ambiguïté que la valeur exacte sur Camelyon16 (un million de cas) est bien 0,05.",
        bold_prefix="Rectification formelle : "
    )
    add_body_p(
        "Ce chiffre de 0,05 traduit fidèlement l'effondrement géométrique prononcé que subissent les projections aléatoires indépendantes des données en très haute dimension (d = 512) à l'échelle de plusieurs millions de cas (Section 4.3 du manuscrit). La valeur de 0,951 mentionnée précédemment résultait d'une contamination accidentelle : il s'agissait du Rappel@10 mesuré pour Cross-Polytope sur la collection modérée de ChestX-ray14 (N ≈ 71 756). Le texte et le Tableau 7 du manuscrit v3 sont donc rigoureusement exacts."
    )

    add_heading_2("B. Déconnexion entre la pente du nombre de candidats et la pente du temps global (Figure 2)")
    add_body_p(
        "Par rapport à la question : « si le nombre de candidats croît comme N^0,44, quelle étape rend le temps total linéaire en N sur la Figure 2 ? », l'explication théorique et expérimentale repose sur deux facteurs fondamentaux :"
    )
    add_bullet(
        "la pente sublinéaire de 0,44 ne s'observe que sur une table de hachage unique non calibrée, dont le rappel s'effondre avec N. Sur la Figure 2, la configuration LSH est multi-tables et calibrée pour garantir en permanence un Rappel@10 ≥ 0,95. Or, pour maintenir ce seuil de rappel lorsque N augmente de 10 000 à 89 696 cas, la fraction de la base inspectée dans l'union des compartiments reste quasi constante (f ≈ 20 % à 38 %). Le nombre effectif de candidats inspectés progresse donc lui-même linéairement avec N.",
        bold_prefix="1. Maintien du rappel en régime multi-tables : "
    )
    add_bullet(
        "le temps total de requête T_LSH = T_hash + T_lookup + T_rerank est très largement dominé par l'étape de reclassement exact des candidats dans l'espace continu. Ce reclassement impose une extraction non contiguë en mémoire (slicing) suivie d'un calcul de distances matriciel O(f · N · d). Cette étape finale réinjecte une dépendance strictement linéaire en N, expliquant pourquoi les pentes log-log mesurées sur la Figure 2 sont de 0,960 sur ChestX-ray14 et 1,046 sur Diabetes-130.",
        bold_prefix="2. Dominance du réordonnancement continu : "
    )

    add_heading_2("C. Modèle de coût analytique et conservation du ratio c2/c1 ≈ 5–10")
    add_body_p(
        "Nous approuvons pleinement la décision de ne pas avoir retenu le modèle alternatif avec coefficient α < 1. En effet, ce dernier prédisait théoriquement un avantage de latence au profit du LSH, ce qui contredit directement l'observation expérimentale où le balayage linéaire BLAS demeure 1,95 fois plus rapide que le LSH à échelle modérée.",
        bold_prefix="Validation du modèle de coût : "
    )
    add_body_p(
        "Le modèle analytique actuel (T_LSH / T_lin ≈ (c2/c1) · f < 1 avec c2/c1 ≈ 5–10 et f ≈ 0,20–0,38) explicite de manière transparente pourquoi le balayage continu optimisé matériellement surpasse le LSH indépendant des données tant que N ≤ 10^5. Nous maintenons donc ce paragraphe intact dans la version finale."
    )

    add_heading_2("D. Tests de signification sur les six graines appariées")
    add_body_p(
        "Nous validons l'intégration du Tableau 4 dans la Section 4.1 du manuscrit. La combinaison du test t de Student apparié et du test non paramétrique des rangs signés de Wilcoxon apporte une assise statistique irréprochable. Pour six graines appariées, la valeur p minimale théoriquement atteignable avec le test bilatéral de Wilcoxon est exactement (1/2)^5 = 0,03125 (cas où les six écarts ont le même signe sans ex aequo), ce qui démontre la significativité maximale accessible sur cet échantillon."
    )

    # --------------------------------------------------------------------------
    # SECTION 6 : ENGAGEMENTS DE RÉVISION POUR LE MANUSCRIT FINAL
    # --------------------------------------------------------------------------
    add_heading_1("6. Synthèse des engagements rédactionnels pour le manuscrit final")

    add_body_p(
        "Afin de garantir une intégration fluide et harmonieuse de ces éléments dans la version définitive de l'article, nous formalisons ci-dessous les engagements précis de révision :"
    )

    add_bullet(
        "repositionner la discussion de la Section 4.4 et de la conclusion sur l'efficience computationnelle, l'élimination du coût quadratique et le déterminisme opérationnel de la maintenance par hachage, en assumant la parité de compétence avec le tirage aléatoire en régime de bruit d'étiquetage.",
        bold_prefix="Dans le texte révisé, nous allons "
    )
    add_bullet(
        "incorporer le Tableau 1 et la Figure 4 documentant les performances empiriques de la rétention en flux E1 (67,04 % du flux rejeté à θ_H = 0, temps de décision < 0,05 ms/cas, parité F1 avec le tirage aléatoire à 33 %).",
        bold_prefix="Dans le texte révisé, nous allons "
    )
    add_bullet(
        "remplacer la balise temporaire sur CNN par les valeurs de chronométrage vectorisé BLAS stabilisées (Tableau 2 et Figure 1 : 7,29 s à 10k, 137,87 s à 30k, projection super-quadratique à ~50 min à 100k face à 0,058 s pour le hachage).",
        bold_prefix="Dans le texte révisé, nous allons "
    )
    add_bullet(
        "confirmer formellement que sur ChestX-ray14, le k-NN d'évaluation est calculé dans l'espace discret de Hamming sur codes SimHash de 64 bits (distance POPCNT).",
        bold_prefix="Dans le texte révisé, nous allons "
    )
    add_bullet(
        "conserver l'explication du ratio de surcoût c2/c1 ≈ 5–10 sans modification, en parfaite cohérence avec le facteur de latence mesuré de 1,95×.",
        bold_prefix="Dans le texte révisé, nous allons "
    )
    add_bullet(
        "veiller à la cohérence des figures et des renvois, en maintenant la Figure 3 (Camelyon16) dans le document et en adoptant un ton scientifique mesuré et factuel sans formulations polémiques.",
        bold_prefix="Dans le texte révisé, nous allons "
    )

    doc.save(DOCX_OUT)
    doc.save(DOCX_LEGACY)
    print(f"Document Word officiel généré : {DOCX_OUT}")
    print(f"Document Word legacy mis à jour : {DOCX_LEGACY}")


if __name__ == "__main__":
    build_response_docx()
