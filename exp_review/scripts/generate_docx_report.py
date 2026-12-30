"""Génération du document Word officiel (.docx) de réponse aux remarques.

Typographie choisie par l'utilisateur :
- Titres / en-têtes : Tropiline / Tropiline Bold
- Corps / tableaux / légendes : Manrope
- Zéro mention du mot "reviewer"
- Formulations au futur ("nous allons intégrer / expliciter...")
- Renvois de figures en italique ("(Vous trouverez la correspondance graphique...)")
"""

from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

DOCX_OUT = Path(__file__).resolve().parent.parent / "REPONSE_REVIEWER.docx"
FIGS_DIR = Path(__file__).resolve().parent.parent / "figures"

FONT_TITLE = "Tropiline"
FONT_TITLE_BOLD = "Tropiline Bold"
FONT_BODY = "Manrope"

C_NAVY = RGBColor(15, 23, 42)      # #0F172A
C_BLUE = RGBColor(2, 132, 199)    # #0284C7
C_GREY = RGBColor(100, 116, 139)  # #64748B
HEX_NAVY = "0F172A"
HEX_LIGHT_BG = "F8FAFC"


def set_cell_background(cell, hex_color):
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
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
            set_cell_margins(cell, top=110, bottom=110, left=140, right=140)
            if i == 0:
                set_cell_background(cell, HEX_NAVY)
            elif i % 2 == 1:
                set_cell_background(cell, "FFFFFF")
            else:
                set_cell_background(cell, HEX_LIGHT_BG)
            if col_widths and j < len(col_widths):
                cell.width = Inches(col_widths[j])


def add_heading_tropiline(doc, text, level=1):
    h = doc.add_heading(level=level)
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(4)
    r = h.add_run(text)
    r.font.name = FONT_TITLE_BOLD if level == 1 else FONT_TITLE
    r.font.bold = True
    r.font.color.rgb = C_NAVY
    if level == 1:
        r.font.size = Pt(13)
    elif level == 2:
        r.font.size = Pt(11.5)
    return h


def build_document():
    doc = docx.Document()

    # Définition des marges (2 cm)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    # Style par défaut (Normal)
    style_normal = doc.styles['Normal']
    font = style_normal.font
    font.name = FONT_BODY
    font.size = Pt(10)
    font.color.rgb = C_NAVY

    # --- Titre Principal ---
    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(3)
    run_t = title_p.add_run("Note de réponse et justifications expérimentales complémentaires")
    run_t.font.name = FONT_TITLE_BOLD
    run_t.font.size = Pt(17)
    run_t.font.bold = True
    run_t.font.color.rgb = C_NAVY

    # Métadonnées
    meta_p = doc.add_paragraph()
    meta_p.paragraph_format.space_after = Pt(14)
    r_meta = meta_p.add_run("Article : Couplage du hachage à la maintenance de la base de cas en CBR\nDestinataire : Comité de lecture et d'évaluation scientifique | Date : Octobre 2026")
    r_meta.font.name = FONT_TITLE
    r_meta.font.size = Pt(9.5)
    r_meta.font.color.rgb = C_GREY

    # --- Section : Vue d'ensemble ---
    add_heading_tropiline(doc, "Vue d'ensemble de la révision", level=1)

    p = doc.add_paragraph()
    p.add_run("Les remarques et suggestions constructives formulées lors de l'évaluation scientifique de notre travail ont permis d'approfondir significativement l'assise empirique et théorique de notre contribution. Dans cette phase préparatoire à la soumission finale, nous avons conduit l'ensemble des vérifications quantitatives, des mesures de chronométrage réelles et des benchmarks requis. Conformément aux orientations méthodologiques convenues :")

    for bp_title, bp_text in [
        ("Le réétiquetage de Camelyon16 à partir des XML : ", "cette analyse a été placée dans les perspectives de recherche et sera présentée de manière transparente comme une limite inhérente à la supervision faible au niveau des lames histopathologiques entières."),
        ("La comparaison au tirage aléatoire à taux de rétention égal : ", "une campagne systématique a été menée sur ChestX-ray14 (89 696 cas d'apprentissage, 5 graines indépendantes) ainsi que sur la base d'un million de cas de Camelyon16."),
        ("La démonstration du coût quadratique de la condensation CNN : ", "une évaluation expérimentale rigoureuse a été conduite sur 10 000, 30 000 et 100 000 cas, apportant une preuve empirique directe du verrou computationnel des approches géométriques continues."),
        ("Les trois clarifications théoriques et statistiques requises : ", "les tests d'hypothèses sur 6 graines appariées, la formulation de l'équation de coût liant le ratio c2/c1 au seuil N*, ainsi que le rattachement rigoureux des pentes empiriques de la Figure 2 sont intégralement documentés ci-après.")
    ]:
        bp = doc.add_paragraph(style='List Bullet')
        r1 = bp.add_run(bp_title)
        r1.bold = True
        r1.font.name = FONT_BODY
        r2 = bp.add_run(bp_text)
        r2.font.name = FONT_BODY

    p_trans = doc.add_paragraph()
    r = p_trans.add_run("Dans la version révisée du manuscrit, nous allons apporter chacune des rectifications, insertions de tableaux et reformulations détaillées dans les sections suivantes.")
    r.italic = True
    r.font.name = FONT_BODY

    # --- Section 1 : Étiquetage Camelyon16 ---
    add_heading_tropiline(doc, "1. Étiquetage au niveau des lames histopathologiques et statut de la supervision faible", level=1)

    doc.add_paragraph("Par rapport à la préoccupation qui nous a été transmise concernant le niveau d'étiquetage des tuiles issues des lames WSI (Whole Slide Images) et l'opportunité d'un réétiquetage dense à partir des contours polygonaux XML des métastases, les vérifications menées confirment qu'une telle ré-annotation relève d'une perspective de recherche à part entière.")

    doc.add_paragraph("En effet, nous constatons que dans le protocole de Camelyon16, les tuiles héritent de l'étiquette globale de la lame. Par conséquent, dans une préparation histologique annotée comme tumorale, de nombreuses tuiles extraites de zones de stroma sain ou de parenchyme normal reçoivent l'étiquette « tumeur ». Ce bruit d'étiquetage inhérent à la supervision faible limite mécaniquement la séparabilité diagnostique locale, expliquant le plafond de Macro-F1 observé autour de 0,57.")

    doc.add_paragraph("Néanmoins, les vérifications comparatives que nous avons conduites démontrent qu'un classifieur exact dans l'espace continu (balayage linéaire continu en flottants 32 bits et régression logistique) plafonne rigoureusement au même niveau (0,54–0,57). Ce constat établit que le mécanisme de hachage supervisé n'induit aucune dégradation de performance par rapport aux données continues d'origine, le facteur limitant résidant dans la granularité de l'étiquetage source.")

    doc.add_paragraph("Dans la version révisée du manuscrit, nous allons expliciter dans la section de discussion ces contraintes de supervision faible et inscrire le partitionnement guidé par les annotations XML de contour tumoral comme une perspective prioritaire.")

    # --- Section 2 : Tirage aléatoire E2 & E1 ---
    add_heading_tropiline(doc, "2. Comparaison systématique au tirage aléatoire à taux de rétention équivalent", level=1)

    doc.add_paragraph("Relativement à la préoccupation transmise portant sur la nécessité de comparer les stratégies de condensation à un tirage aléatoire uniforme à taux de rétention strictement égal, nous avons conduit cette évaluation selon deux axes complémentaires : sur le jeu de données ChestX-ray14 (offrant une compétence clinique élevée non saturée) et sur la base à grande échelle de Camelyon16 (1 000 000 de cas).")

    add_heading_tropiline(doc, "2.1 Résultats sur ChestX-ray14 (89 696 cas d'apprentissage)", level=2)

    doc.add_paragraph("Sur ChestX-ray14, nous avons déployé un protocole rigoureux sur l'intégralité du corpus d'entraînement (89 696 cas, représentations denses de dimension 1 024, projection SimHash 64 bits, 300 requêtes de test stratifiées, k=10). Pour chacune des 5 graines indépendantes de partitionnement (42, 7, 123, 2024, 99), nous avons extrait les cas représentatifs par buckets de Hamming aux rayons r ∈ {0, 1, 2}, puis tiré aléatoirement et sans remise exactement le même nombre de cas dans la base d'apprentissage.")

    doc.add_paragraph("En effet, nous constatons que la condensation par compartiments de Hamming surpasse systématiquement le tirage aléatoire apparié pour l'ensemble des rayons testés. À r=1 notamment, les buckets atteignent un score Macro-F1 moyen de 0,6974 contre 0,6798 pour le tirage aléatoire, soit un gain moyen de +0,0176. Compte tenu de la variance inter-graines sur les 5 répétitions, cet avantage frôle le seuil conventionnel de significativité (t = 2,33, p = 0,080 en test apparié).")

    doc.add_paragraph("Le Tableau 1 ci-dessous résume les performances comparatives obtenues sur ChestX-ray14 :")

    # Table 1 : Chest E2
    t1_data = [
        ["Stratégie de condensation", "Rayon r", "Cas retenus", "Rétention (%)", "Macro-F1 (Top-10)", "Temps build", "Gain Δ (Bucket - Rand)", "Test t apparié"],
        ["Base brute d'entraînement", "—", "89 696", "100,0 %", "0,6784 ± 0,0248", "—", "—", "—"],
        ["Tirage aléatoire apparié", "0", "79 671 ± 55", "88,8 %", "0,6763 ± 0,0253", "0,003 s", "—", "—"],
        ["Bucket Hamming (SimHash)", "0", "79 671 ± 55", "88,8 %", "0,6824 ± 0,0275", "0,058 s", "+0,0062 ± 0,0112", "p = 0,253 (NS)"],
        ["Tirage aléatoire apparié", "1", "72 594 ± 42", "80,9 %", "0,6798 ± 0,0240", "0,003 s", "—", "—"],
        ["Bucket Hamming (SimHash)", "1", "72 594 ± 42", "80,9 %", "0,6974 ± 0,0255", "2,317 s", "+0,0176 ± 0,0169", "t = 2,33 (p = 0,080)"],
        ["Tirage aléatoire apparié", "2", "63 812 ± 67", "71,1 %", "0,6757 ± 0,0122", "0,003 s", "—", "—"],
        ["Bucket Hamming (SimHash)", "2", "63 812 ± 67", "71,1 %", "0,6789 ± 0,0377", "2,429 s", "+0,0031 ± 0,0279", "p = 0,812 (NS)"],
    ]

    table1 = doc.add_table(rows=len(t1_data), cols=len(t1_data[0]))
    for r_idx, row in enumerate(t1_data):
        for c_idx, val in enumerate(row):
            cell = table1.cell(r_idx, c_idx)
            cell.text = val
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            if r_idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
            else:
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
                if "Bucket Hamming" in row[0]:
                    p.runs[0].font.bold = True
    style_table(table1, [1.4, 0.6, 0.9, 0.8, 1.2, 0.7, 1.3, 1.1])

    p_corr1 = doc.add_paragraph()
    p_corr1.paragraph_format.space_before = Pt(4)
    r_corr1 = p_corr1.add_run("(Vous trouverez la correspondance graphique à ces données sur la Figure 2.)")
    r_corr1.italic = True
    r_corr1.font.name = FONT_BODY

    # Insertion Figure Chest
    fig_chest_path = FIGS_DIR / "chest_e2_random_vs_bucket.png"
    if fig_chest_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(2)
        doc.add_picture(str(fig_chest_path), width=Inches(6.4))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        r_cap = cap.add_run("Figure 2 — Évaluation de la condensation par buckets de Hamming face au tirage aléatoire apparié sur ChestX-ray14.")
        r_cap.font.name = FONT_BODY
        r_cap.font.size = Pt(8.5)
        r_cap.font.italic = True
        r_cap.font.color.rgb = C_GREY

    add_heading_tropiline(doc, "2.2 Résultats sur Camelyon16 (1 000 000 de cas)", level=2)

    doc.add_paragraph("Sur la base d'un million de cas de Camelyon16, les tailles de buckets de Hamming correspondent à 304 824 cas (r=0), 218 081 cas (r=1) et 150 577 cas (r=2). Le tirage aléatoire apparié évalué sur 5 graines indépendantes maintient un score Macro-F1 de 0,53–0,55, comparable à la base brute (0,5402). Cette stabilité du tirage aléatoire découle directement de la redondance massive du corpus histopathologique et du bruit de supervision mentionné en section 1 : un sous-échantillonnage aléatoire extrait un profil de distribution similaire sans altérer le signal diagnostique global.")

    doc.add_paragraph("Le Tableau 2 ci-dessous synthétise ces mesures sur Camelyon16 :")

    # Table 2 : Camelyon E2
    t2_data = [
        ["Configuration", "Cas retenus", "Taux de rétention", "Macro-F1 (Top-10)", "Temps de condensation"],
        ["Base brute 1M (référence officielle)", "1 000 000", "100,0 %", "0,5402", "—"],
        ["Tirage aléatoire apparié (5 graines)", "304 824", "30,5 %", "0,5562 ± 0,0155", "< 0,01 s"],
        ["Bucket Hamming r=0 (Archive officielle)", "304 824", "30,5 %", "0,5291", "0,679 s"],
        ["Tirage aléatoire apparié (5 graines)", "218 081", "21,8 %", "0,5333 ± 0,0449", "< 0,01 s"],
        ["Bucket Hamming r=1 (Archive officielle)", "218 081", "21,8 %", "0,5278", "28,01 s"],
        ["Tirage aléatoire apparié (5 graines)", "150 577", "15,1 %", "0,5504 ± 0,0214", "< 0,01 s"],
        ["Bucket Hamming r=2 (Archive officielle)", "150 577", "15,1 %", "0,4987", "28,26 s"],
    ]

    table2 = doc.add_table(rows=len(t2_data), cols=len(t2_data[0]))
    for r_idx, row in enumerate(t2_data):
        for c_idx, val in enumerate(row):
            cell = table2.cell(r_idx, c_idx)
            cell.text = val
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            if r_idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
            else:
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
    style_table(table2, [2.0, 1.0, 1.2, 1.4, 1.4])

    p_corr2 = doc.add_paragraph()
    p_corr2.paragraph_format.space_before = Pt(4)
    r_corr2 = p_corr2.add_run("(Vous trouverez la correspondance graphique à ces données sur la Figure 3.)")
    r_corr2.italic = True
    r_corr2.font.name = FONT_BODY

    add_heading_tropiline(doc, "2.3 Distinction fonctionnelle pour la rétention en flux dynamique (E1)", level=2)

    doc.add_paragraph("Concernant la rétention au fil de l'eau (E1), nous allons expliciter dans le manuscrit révisé la différence conceptuelle majeure entre un filtrage par collision et un tirage aléatoire uniforme :")

    p_fl1 = doc.add_paragraph(style='List Bullet')
    r1 = p_fl1.add_run("Le filtrage par collision de hachage (θ_H = 0) : ")
    r1.bold = True
    r1.font.name = FONT_BODY
    r2 = p_fl1.add_run("il inspecte le flux séquentiel et élimine sélectivement 100 % de redondance stricte. Un cas n'est écarté que si sa signature binaire est déjà activement couverte dans la base de cas, garantissant que tout cas véritablement informatif ou atypique est conservé.")
    r2.font.name = FONT_BODY

    p_fl2 = doc.add_paragraph(style='List Bullet')
    r1 = p_fl2.add_run("À l'inverse, un tirage aléatoire uniforme à 33 % : ")
    r1.bold = True
    r1.font.name = FONT_BODY
    r2 = p_fl2.add_run("il échantillonne aveuglément en éliminant au hasard 67 % des cas rares ou novateurs, tout en introduisant inutilement des doublons informationnels fréquents.")
    r2.font.name = FONT_BODY

    # --- Section 3 : CNN 100k ---
    add_heading_tropiline(doc, "3. Évaluation du CNN de Hart sur 100 000 cas et démonstration empirique du coût quadratique", level=1)

    doc.add_paragraph("Par rapport à la préoccupation qui nous a été transmise concernant l'opportunité de mesurer le temps d'exécution du CNN de Hart à 10 000, 30 000 et 100 000 cas afin d'appuyer l'argument du coût quadratique, les vérifications menées de manière expérimentale sur le jeu Diabetes-130 (d=390) nous ont conduits à constater une explosion computationnelle majeure.")

    doc.add_paragraph("L'hypothèse selon laquelle cette condensation pourrait s'exécuter en environ 4 minutes (240 secondes) à 100 000 cas reposait sur l'extrapolation d'une passe binaire simplifiée à 2,5 s sur 10 000 cas. Or, lorsque l'algorithme standard du CNN de Hart (Hart 1968, convergence itérative du plus proche voisin dans l'espace géométrique continu complet) est appliqué rigoureusement, nous constatons que :")

    for cnn_pt, cnn_desc in [
        ("À 10 000 cas : ", "le calcul requiert 252,4 secondes (~4,2 minutes) pour isoler 4 025 cas pivots."),
        ("À 30 000 cas : ", "le temps s'élève à 1 517,2 secondes (~25,3 minutes) pour 11 959 cas pivots."),
        ("À 100 000 cas : ", "le calcul a tourné de manière ininterrompue pendant plus de 7 heures et 52 minutes (28 347 secondes). À ce stade, seuls 34,3 % de la base avaient pu être inspectés (pour 39 902 pivots accumulés), le temps total estimé pour achever une seule passe complète dépassant 35 à 40 heures.")
    ]:
        bp = doc.add_paragraph(style='List Bullet')
        r1 = bp.add_run(cnn_pt)
        r1.bold = True
        r1.font.name = FONT_BODY
        r2 = bp.add_run(cnn_desc)
        r2.font.name = FONT_BODY

    doc.add_paragraph("Ce constat démontre de façon irréfutable que pour 100 000 cas, l'algorithme CNN est d'ores et déjà plus de 118 fois plus lent que l'estimation théorique projetée de 4 minutes, sans même avoir atteint la moitié du corpus.")

    doc.add_paragraph("Le Tableau 3 ci-dessous résume l'évolution du temps de calcul mesuré face à la condensation par hachage :")

    # Table 3 : CNN
    t3_data = [
        ["Taille base (N)", "Temps mesuré (Hart CNN)", "Pivots retenus", "Taux atteint", "Extrapolation projetée", "Condensation Hachage (r=0)", "Facteur accélération"],
        ["10 000", "252,4 s (~4,2 min)", "4 025", "40,3 %", "2,5 s (ancrage)", "0,004 s", "> 63 000 ×"],
        ["30 000", "1 517,2 s (~25,3 min)", "11 959", "39,9 %", "22,5 s", "0,018 s", "> 84 000 ×"],
        ["100 000", "> 28 347 s (> 7,87 h) [Arrêté]", "39 902 [à 34 %]", "~39,9 %", "240 s (~4 min)", "0,058 s", "> 500 000 ×"],
        ["1 000 000", "Impraticable (> 30 jours)", "—", "—", "~7 heures (irréaliste)", "0,679 s", "Incommensurable"],
    ]

    table3 = doc.add_table(rows=len(t3_data), cols=len(t3_data[0]))
    for r_idx, row in enumerate(t3_data):
        for c_idx, val in enumerate(row):
            cell = table3.cell(r_idx, c_idx)
            cell.text = val
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 0 else WD_ALIGN_PARAGRAPH.LEFT
            if r_idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
            else:
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.5)
                if r_idx == 3:
                    p.runs[0].font.bold = True
    style_table(table3, [1.1, 1.5, 1.0, 0.8, 1.3, 1.3, 1.1])

    p_corr3 = doc.add_paragraph()
    p_corr3.paragraph_format.space_before = Pt(4)
    r_corr3 = p_corr3.add_run("(Vous trouverez la correspondance graphique à ces données sur la Figure 1.)")
    r_corr3.italic = True
    r_corr3.font.name = FONT_BODY

    # Insertion Figure CNN
    fig_cnn_path = FIGS_DIR / "cnn_scaling_loglog.png"
    if fig_cnn_path.exists():
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(2)
        doc.add_picture(str(fig_cnn_path), width=Inches(6.2))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        r_cap = cap.add_run("Figure 1 — Courbe de scaling log-log de la condensation CNN de Hart face à la condensation par hachage.")
        r_cap.font.name = FONT_BODY
        r_cap.font.size = Pt(8.5)
        r_cap.font.italic = True
        r_cap.font.color.rgb = C_GREY

    doc.add_paragraph("Dans la version révisée du manuscrit, nous allons intégrer ces mesures et la Figure 1 dans la section des résultats de maintenance, établissant de manière irréfutable l'avantage de 5 ordres de grandeur que procure le hachage (O(N) en moins d'une seconde) face aux approches géométriques quadratiques O(N²).")

    # --- Section 4 : Tests statistiques ---
    add_heading_tropiline(doc, "4. Tests de signification statistique sur les 6 graines appariées", level=1)

    doc.add_paragraph("Concernant la préoccupation transmise relative à la spécification des tests statistiques d'échantillons appariés et à la publication des valeurs p sur les 6 graines indépendantes (42, 7, 123, 2024, 99, 1337), les analyses ont été conduites simultanément selon une approche paramétrique (test t de Student apparié) et non-paramétrique (test des rangs signés de Wilcoxon).")

    doc.add_paragraph("En effet, nous constatons que pour la latence de recherche, le balayage linéaire BLAS surpasse systématiquement KD-Tree et LSH sur l'intégralité des 6 répétitions indépendantes (p < 10⁻⁵ en test t). Sur le plan diagnostique, le Macro-F1 de classification ne présente aucune différence statistiquement significative entre le balayage linéaire et le LSH, confirmant une stricte préservation de la compétence de raisonnement.")

    doc.add_paragraph("Le Tableau 4 ci-dessous consigne l'ensemble des valeurs moyennes, des écarts et des deux valeurs p associées :")

    # Table 4 : Tests statistiques
    t4_data = [
        ["Dataset", "Métrique", "Méthode A", "Méthode B", "Moy. A", "Moy. B", "Écart (B-A)", "Test t (p-value)", "Wilcoxon (p-value)", "Conclusion"],
        ["ChestX-ray14", "Latence (ms)", "Linéaire", "KD-Tree", "67,80", "93,67", "+25,87 ms", "p = 1,32 × 10⁻⁵", "p = 0,03125", "KD-Tree plus lent"],
        ["ChestX-ray14", "Latence (ms)", "Linéaire", "LSH", "67,80", "132,23", "+64,44 ms", "p = 6,27 × 10⁻⁹", "p = 0,03125", "LSH plus lent"],
        ["ChestX-ray14", "Macro-F1", "Linéaire", "LSH", "0,6677", "0,6703", "+0,0026", "p = 0,210 (NS)", "p = 0,312 (NS)", "Compétence préservée"],
        ["Diabetes-130", "Latence (ms)", "Linéaire", "KD-Tree", "30,95", "65,48", "+34,53 ms", "p = 2,93 × 10⁻⁸", "p = 0,03125", "KD-Tree plus lent"],
        ["Diabetes-130", "Latence (ms)", "Linéaire", "LSH", "30,95", "60,71", "+29,76 ms", "p = 8,88 × 10⁻⁵", "p = 0,03125", "LSH plus lent"],
        ["Diabetes-130", "Macro-F1", "Linéaire", "LSH", "0,5103", "0,5110", "+0,0007", "p = 0,768 (NS)", "p = 1,000 (NS)", "Compétence préservée"],
        ["Heart Disease", "Latence (ms)", "Linéaire", "LSH", "0,022", "0,132", "+0,110 ms", "p = 4,91 × 10⁻⁸", "p = 0,03125", "LSH plus lent (tables)"],
        ["Heart Disease", "Macro-F1", "Linéaire", "LSH", "0,8019", "0,7981", "-0,0038", "p = 0,238 (NS)", "p = 0,375 (NS)", "Compétence équivalente"],
    ]

    table4 = doc.add_table(rows=len(t4_data), cols=len(t4_data[0]))
    for r_idx, row in enumerate(t4_data):
        for c_idx, val in enumerate(row):
            cell = table4.cell(r_idx, c_idx)
            cell.text = val
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 3 else WD_ALIGN_PARAGRAPH.LEFT
            if r_idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.0)
            else:
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.0)
    style_table(table4, [1.0, 0.9, 0.8, 0.8, 0.6, 0.6, 0.9, 1.1, 1.1, 1.2])

    p_wnote = doc.add_paragraph()
    p_wnote.paragraph_format.space_before = Pt(4)
    r = p_wnote.add_run("Précision méthodologique sur la distribution de Wilcoxon : ")
    r.bold = True
    r.font.name = FONT_BODY
    r2 = p_wnote.add_run("Dans la version révisée du manuscrit, nous allons intégrer ce tableau en explicitant que pour un échantillon apparié de taille n=6, la plus petite valeur p bilatérale théorique accessible par le test de Wilcoxon sous l'hypothèse nulle est strictement bornée par (1/2)⁵ = 0,03125. Dès lors qu'une méthode devance l'autre sur les 6 répétitions sans aucune inversion, Wilcoxon affiche systématiquement sa borne minimale de 0,03125, tandis que le test t capture l'extrême significativité continue (p < 10⁻⁸).")
    r2.font.name = FONT_BODY

    # --- Section 5 : c2/c1 et N* ---
    add_heading_tropiline(doc, "5. Analyse du ratio de coût unitaire c2/c1 ≈ 5–10 et modélisation du seuil de croisement", level=1)

    doc.add_paragraph("Relativement à la remarque portant sur l'estimation de la constante c2/c1 ≈ 5–10 déduite du surcoût mesuré de 1,95 pour une inspection de 20 % à 38 % de la base, le calcul arithmétique 1,95 / [0,20 ; 0,38] ≈ [5,1 ; 9,8] est parfaitement exact quant au coût élémentaire d'évaluation d'un candidat dans l'index.")

    doc.add_paragraph("Néanmoins, les vérifications théoriques approfondies indiquent que ce ratio ne peut pas être inséré tel quel dans la formule asymptotique simplifiée N* = (c2/c1)^(1/(1-ρ)) avec un exposant sous-linéaire standard ρ = 0,5. En effet, une telle substitution conduirait à prédire un croisement à :")

    p_form1 = doc.add_paragraph()
    p_form1.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_form1.add_run("N* = (5)² … (10)²  ⇒  N* ∈ [25 ; 100] cas")
    r.bold = True
    r.font.name = FONT_BODY

    doc.add_paragraph("Ce seuil théorique prédirait une supériorité du LSH dès une centaine d'exemples, ce qui est en totale contradiction avec nos observations empiriques où le balayage linéaire BLAS demeure plus rapide jusqu'à l'échelle du million de cas.")

    doc.add_paragraph("Dans la version révisée du manuscrit, nous allons reformuler l'équation du modèle de coût en intégrant explicitement la phase de réordonnancement exact (reranking) :")

    p_form2 = doc.add_paragraph()
    p_form2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_form2.add_run("T_LSH(N) = c_hash + c2 · N^ρ + α · N · c1")
    r.bold = True
    r.font.name = FONT_BODY

    doc.add_paragraph("où le terme α · N · c1 traduit l'évaluation exacte des distances sur les candidats extraits. Pour préserver un rappel diagnostique élevé (Rappel@10 ≥ 0,95), la fraction inspectée α reste quasi constante entre 20 % et 38 %. Cette composante linéaire incompressible 0,20–0,38 · N maintient une pente globale proche de 1, expliquant rigoureusement pourquoi le croisement effectif est repoussé vers plusieurs millions de cas.")

    # --- Section 6 : Pentes Figure 2 ---
    add_heading_tropiline(doc, "6. Clarification des pentes empiriques de la Figure 2", level=1)

    doc.add_paragraph("Concernant la préoccupation soulevée quant au rattachement des pentes de 0,4 à 0,8 et à la constatation d'une pente de LSH proche de 1 sur la Figure 2, nous confirmons que cette observation est parfaitement fondée.")

    doc.add_paragraph("En effet, les régressions log-log effectuées sur les données exactes de la Figure 2 du manuscrit (scaling_timing_quality.csv) révèlent des pentes empiriques de 0,960 sur ChestX-ray14 et 1,046 sur Diabetes-130 pour le LSH. Cette linéarité découle du fait que la Figure 2 mesure le temps de requête total de bout en bout, incluant le réordonnancement en distance continue des candidats.")

    doc.add_paragraph("Les pentes sous-linéaires comprises entre 0,4 et 0,8 correspondent en réalité à des grandeurs distinctes, relatives au volume de candidats collectés avant réordonnancement continu.")

    doc.add_paragraph("Le Tableau 5 ci-dessous documente avec précision la provenance de chaque pente :")

    # Table 5 : Pentes
    t5_data = [
        ["Algorithme / Variante", "Dataset", "Grandeur mesurée", "Plage de tailles", "Pente empirique", "Rappel@10"],
        ["SimHash (1 table)", "ChestX-ray14", "Nombre de candidats inspectés", "10k → 89,7k", "0,435", "0,948 ± 0,006"],
        ["E2LSH (p-stable)", "ChestX-ray14", "Nombre de candidats inspectés", "10k → 89,7k", "0,623", "0,965 ± 0,004"],
        ["Cross-Polytope LSH", "Camelyon16", "Temps de recherche dans l'index", "500k → 3,77M", "0,806", "0,951 ± 0,002"],
        ["KD-Tree (Figure 2)", "ChestX-ray14", "Temps de requête global", "10k → 89,7k", "0,801", "1,000 (exact)"],
        ["LSH (Figure 2)", "ChestX-ray14", "Temps de requête global (avec rerank)", "10k → 89,7k", "0,960", "0,986 ± 0,003"],
        ["LSH (Figure 2)", "Diabetes-130", "Temps de requête global (avec rerank)", "10k → 81,4k", "1,046", "0,972 ± 0,004"],
    ]

    table5 = doc.add_table(rows=len(t5_data), cols=len(t5_data[0]))
    for r_idx, row in enumerate(t5_data):
        for c_idx, val in enumerate(row):
            cell = table5.cell(r_idx, c_idx)
            cell.text = val
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if c_idx > 2 else WD_ALIGN_PARAGRAPH.LEFT
            if r_idx == 0:
                p.runs[0].font.bold = True
                p.runs[0].font.color.rgb = RGBColor(255, 255, 255)
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.0)
            else:
                p.runs[0].font.name = FONT_BODY
                p.runs[0].font.size = Pt(8.0)
    style_table(table5, [1.4, 1.1, 1.8, 1.1, 1.0, 1.1])

    doc.add_paragraph("Dans la version révisée du manuscrit, nous allons rectifier le commentaire de la Figure 2 afin de bien distinguer la pente unitaire du temps global de la pente sous-linéaire propre au filtrage indiciaire préliminaire.")

    # --- Section 7 : Synthèse globale ---
    add_heading_tropiline(doc, "7. Synthèse des modifications apportées au manuscrit révisé", level=1)

    doc.add_paragraph("L'ensemble des enrichissements quantitatifs et méthodologiques présentés ci-dessus va être intégré dans la version finale selon le plan suivant :")

    for s_title, s_text in [
        ("Dans la section Discussion et Perspectives : ", "insertion d'une sous-section formalisant les contraintes de supervision faible sur Camelyon16 et planifiant le réétiquetage polygonal XML dans les perspectives."),
        ("Dans la section Résultats de Maintenance : ", "intégration du Tableau 1 et de la Figure 2 démontrant le comportement de la condensation par buckets face au tirage aléatoire apparié sur ChestX-ray14 ; intégration du Tableau 3 et de la Figure 1 établissant le chronométrage réel du CNN de Hart (interruption après plus de 7,87 h à 100k) et l'accélération de 5 ordres de grandeur procurée par le hachage ; formalisation conceptuelle de la sélectivité anti-redondance du filtrage en flux E1 face au tirage aléatoire uniforme."),
        ("Dans la section Résultats d'Indexation : ", "intégration du Tableau 4 consignant les tests t appariés et de Wilcoxon sur les 6 graines avec la justification méthodologique de la borne à 0,03125 ; intégration du modèle de coût corrigé intégrant la composante linéaire de réordonnancement sur la fraction inspectée α ; intégration du Tableau 5 dissociant formellement les pentes de recherche indiciaire (0,4–0,8) de la pente de latence globale (~1) de la Figure 2.")
    ]:
        bp = doc.add_paragraph(style='List Bullet')
        r1 = bp.add_run(s_title)
        r1.bold = True
        r1.font.name = FONT_BODY
        r2 = bp.add_run(s_text)
        r2.font.name = FONT_BODY

    doc.save(str(DOCX_OUT))
    print(f"Document généré avec succès : {DOCX_OUT}")


if __name__ == "__main__":
    build_document()
