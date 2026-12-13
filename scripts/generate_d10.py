from pathlib import Path
from xml.sax.saxutils import escape
import re

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, KeepTogether
)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "final"
OUTPUT.mkdir(parents=True, exist_ok=True)

DEST = OUTPUT / "D10_rapport_final_v5.pdf"

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#245B89")
GRAY = colors.HexColor("#526173")

styles = getSampleStyleSheet()

styles.add(ParagraphStyle(
    name="CoverTitle",
    fontName="Helvetica-Bold",
    fontSize=28,
    leading=34,
    alignment=TA_CENTER,
    textColor=NAVY,
    spaceAfter=24
))

styles.add(ParagraphStyle(
    name="CoverText",
    fontSize=13,
    leading=20,
    alignment=TA_CENTER,
    spaceAfter=12
))

styles.add(ParagraphStyle(
    name="Chapter",
    fontName="Helvetica-Bold",
    fontSize=20,
    leading=25,
    textColor=NAVY,
    spaceAfter=16,
    keepWithNext=True
))

styles["Heading2"].textColor = BLUE
styles["Heading3"].textColor = BLUE

styles["BodyText"].fontSize = 10.5
styles["BodyText"].leading = 15
styles["BodyText"].spaceAfter = 7

styles.add(ParagraphStyle(
    name="Cell",
    fontSize=8,
    leading=10
))

styles.add(ParagraphStyle(
    name="CellHeader",
    fontName="Helvetica-Bold",
    fontSize=8,
    leading=10,
    textColor=colors.white
))

styles.add(ParagraphStyle(
    name="FigureCaption",
    fontSize=9,
    leading=12,
    alignment=TA_CENTER,
    textColor=GRAY,
    spaceAfter=12
))

styles.add(ParagraphStyle(
    name="CodeLine",
    fontName="Courier",
    fontSize=8,
    leading=11,
    leftIndent=10,
    spaceAfter=3
))

story = []

def clean(text):
    text = text.replace("**", "").replace("`", "")
    return escape(text)

def paragraph(text, style="BodyText"):
    story.append(Paragraph(clean(text), styles[style]))

def chapter(text):
    paragraph(text, "Chapter")

def add_table(rows):
    if not rows:
        return

    count = len(rows[0])

    cells = [
        [
            Paragraph(
                clean(cell),
                styles["CellHeader" if i == 0 else "Cell"]
            )
            for cell in row
        ]
        for i, row in enumerate(rows)
    ]

    table = Table(
        cells,
        colWidths=[475 / count] * count,
        repeatRows=1,
        hAlign="CENTER"
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EDF3F8")]),
        ("GRID", (0, 0), (-1, -1), 0.3,
         colors.HexColor("#CCD6E0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    story.append(table)
    story.append(Spacer(1, 12))

def add_markdown(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    i = 0
    buffer = []

    def flush():
        if buffer:
            paragraph(" ".join(buffer))
            buffer.clear()

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            flush()

        elif line.startswith("# "):
            flush()

        elif line.startswith("## "):
            flush()
            paragraph(line[3:], "Heading2")

        elif line.startswith("### "):
            flush()
            paragraph(line[4:], "Heading3")

        elif line.startswith("|"):
            flush()
            rows = []

            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [
                    x.strip()
                    for x in lines[i].strip().strip("|").split("|")
                ]

                if not all(
                    re.fullmatch(r"[:\-\s]+", x)
                    for x in row
                ):
                    rows.append(row)

                i += 1

            add_table(rows)
            continue

        elif line.startswith("- "):
            flush()
            paragraph("• " + line[2:])

        elif line == "---":
            flush()
            story.append(Spacer(1, 6))

        elif lines[i].startswith("    "):
            flush()
            paragraph(line, "CodeLine")

        else:
            buffer.append(line)

        i += 1

    flush()

figure_number = 0

def figure(relative_path, caption):
    global figure_number

    path = REPORTS / relative_path

    if not path.exists():
        print("Figure absente :", path)
        return

    figure_number += 1
    img = Image(str(path))

    ratio = min(
        465 / img.imageWidth,
        310 / img.imageHeight
    )

    img.drawWidth = img.imageWidth * ratio
    img.drawHeight = img.imageHeight * ratio

    story.append(KeepTogether([
        img,
        Spacer(1, 6),
        Paragraph(
            clean(f"Figure {figure_number} - {caption}"),
            styles["FigureCaption"]
        )
    ]))

class Report(SimpleDocTemplate):

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            if flowable.style.name == "Chapter":
                self.notify(
                    "TOCEntry",
                    (0, flowable.getPlainText(), self.page)
                )

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(NAVY)
    canvas.line(55, 45, A4[0] - 55, 45)

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(55, 30, "B08 EEM QuantLab | D10")
    canvas.drawRightString(
        A4[0] - 55, 30, f"Page {doc.page}"
    )
    canvas.restoreState()

# PAGE DE GARDE

story.append(Spacer(1, 55))

paragraph("Université Mohammed V de Rabat", "CoverText")
paragraph("Master IDLD", "CoverText")
paragraph("Année universitaire 2026-2027", "CoverText")

story.append(Spacer(1, 45))

paragraph(
    "QUANT LAB<br/>TRADING INTELLIGENT".replace("<br/>", " - "),
    "CoverTitle"
)

paragraph(
    "B08 - EEM et marchés émergents",
    "CoverText"
)

paragraph(
    "Prévision des rendements, asymétrie des chocs, "
    "gestion des risques et trading algorithmique",
    "CoverText"
)

story.append(Spacer(1, 35))

paragraph("Rapport D10 - Version provisoire V5", "CoverText")
paragraph("Réalisé par : Manar El Mahraz", "CoverText")
paragraph("Encadré par : Pr. Tawfik Masrour", "CoverText")
paragraph("Décembre 2026", "CoverText")

story.append(PageBreak())

# RESUME

chapter("Résumé scientifique")

paragraph(
    "Ce projet étudie la prévision des rendements et "
    "la modélisation du risque de l'ETF EEM, avec SPY "
    "comme benchmark. Il compare des modèles statistiques, "
    "économétriques et neuronaux dans un cadre chronologique."
)

paragraph(
    "La problématique centrale porte sur l'influence de "
    "l'asymétrie des chocs sur les mesures de risque et "
    "les décisions de trading."
)

add_table([
    ["Indicateur", "Résultat"],
    ["Observations par ETF", "2 220"],
    ["Variables explicatives", "15"],
    ["Gamma GJR-GARCH initial", "0.142806"],
    ["P-value robuste", "0.000102"],
    ["Rendement net S5-GRU historique", "+2.3184 %"],
    ["Tests automatisés réussis", "53 / 53"],
])

paragraph(
    "L'asymétrie est significative dans les échantillons "
    "d'estimation étudiés. Elle modifie les estimations "
    "de risque et les décisions du moteur de trading, "
    "sans démontrer une amélioration systématique "
    "de la couverture ou de la rentabilité."
)

paragraph(
    "Les résultats restent exploratoires : le test "
    "historique a déjà été consulté, le protocole temporel "
    "reste à faire confirmer et l'évaluation prospective "
    "n'est pas encore terminée."
)

story.append(PageBreak())

# SOMMAIRE

paragraph("Sommaire", "Title")

toc = TableOfContents()
toc.levelStyles = [
    ParagraphStyle(
        name="TOCLevel",
        fontSize=11,
        leading=20,
        textColor=NAVY
    )
]
story.append(toc)

story.append(PageBreak())

# CHAPITRES

chapters = [('D01', 'Cadrage et problématique scientifique'), ('D02', 'Données et audit de qualité'), ('D03', 'Prévision des rendements'), ('D04', 'Volatilité, asymétrie et gestion du risque'), ('D05', 'Sélection des variables et Machine Learning'), ('D06', 'Stratégies et backtesting'), ('D07', 'Dashboard interactif'), ('D08', 'Industrialisation et Paper Trading'), ('D09', 'Reproductibilité et validation logicielle')]

figures = {'D02': [('01_prix_ajustes.png', 'Evolution des prix ajustes'),
         ('02_rendements_eem.png', 'Rendements journaliers EEM'),
         ('03_comparaison_base100.png', 'Comparaison en base 100')],
 'D03': [('final/figures/D03_01_comparaison_validation.png',
          'Comparaison des modeles en validation'),
         ('final/figures/D03_02_prophet_test.png', 'Previsions Prophet sur le test')],
 'D04': [('final/figures/D04_01_qlike_validation.png',
          'Comparaison des modeles de volatilite'),
         ('final/figures/D04_02_volatilite_test.png', 'Volatilite conditionnelle'),
         ('final/figures/D04_03_VaR_95.png', 'Value at Risk a 95 %'),
         ('final/figures/D04_03_VaR_99.png', 'Value at Risk a 99 %'),
         ('final/figures/D04_04_asymetrie_risque.png',
          "Impact de l'asymetrie sur la VaR et l'ES")],
 'D05': [('final/figures/D05_01_features.png',
          'Evaluation des configurations de variables'),
         ('final/figures/D05_02_regression_test.png', 'Performances de regression'),
         ('final/figures/D05_03_classification_test.png',
          'Performances de classification')],
 'D06': [('final/figures/D06_01_capital_test.png', 'Strategies et benchmarks'),
         ('final/figures/D06_02_capital_asymetrie.png',
          "Impact de l'asymetrie sur le capital"),
         ('final/figures/D06_03_drawdown_asymetrie.png', 'Comparaison des drawdowns'),
         ('final/figures/D06_04_comparaison_asymetrie.png',
          'Comparaison controlee des strategies S5'),
         ('final/figures/D06_05_sensibilite_couts.png',
          'Sensibilite aux couts de transaction')]}

for number, (code, title) in enumerate(chapters, 1):

    chapter(f"{number}. {title}")

    sources = sorted(
        (REPORTS / "livrables").glob(f"{code}_*.md")
    )

    if len(sources) != 1:
        raise RuntimeError(f"Source ambiguë ou absente : {code}")

    add_markdown(sources[0])

    if code == "D01":
        paragraph("Architecture globale", "Heading2")
        figure(
            "final/figures/D01_architecture_globale.png",
            "Architecture fonctionnelle du projet B08"
        )

    if code == "D04":
        paragraph("Architecture Deep Learning", "Heading2")
        figure(
            "final/figures/D04_architecture_lstm_gru.png",
            "Architectures alternatives LSTM et GRU"
        )


    if code in figures:
        paragraph("Illustrations expérimentales", "Heading2")

        paragraph(
            "Les figures ci-dessous proviennent des rapports "
            "existants. Leur protocole doit être distingué "
            "des expériences complémentaires B08 du 13 décembre."
        )

        for path, caption in figures[code]:
            figure(path, caption)

    if code == "D08":
        paragraph("État prospectif au 13 décembre 2026", "Heading2")
        paragraph(
            "Le script run_d08.sh appelle désormais "
            "portfolio_d08.py. La persistance du portefeuille "
            "fait l'objet de tests dédiés. Le fonctionnement "
            "effectif sur les prochaines séances reste à observer."
        )

        add_table([
            ["Date", "État"],
            ["14/12/2026", "Signal HOLD préparé"],
            ["15/12/2026", "À collecter"],
            ["16/12/2026", "À collecter"],
            ["17/12/2026", "À collecter"],
            ["18/12/2026", "À collecter"],
            ["21/12/2026", "Valorisation finale prévue"],
        ])

    story.append(PageBreak())

# DISCUSSION

chapter("10. Discussion et conclusion générale")

paragraph("10.1. Réponse à la problématique B08", "Heading2")

paragraph(
    "Les estimations GJR-GARCH mettent en évidence "
    "une réaction asymétrique de la volatilité. "
    "Le coefficient gamma est positif et statistiquement "
    "significatif dans les deux échantillons étudiés."
)

paragraph(
    "Sur le test historique commun, GJR-GARCH augmente "
    "la VaR et l'Expected Shortfall moyens par rapport "
    "à GARCH, mais les deux modèles présentent six "
    "exceptions de VaR à 95 %."
)

paragraph(
    "L'intégration de l'asymétrie modifie également "
    "une position et deux actions du moteur de trading. "
    "Elle réduit les coûts et l'exposition, mais ne "
    "conduit pas ici à une meilleure performance nette."
)

add_table([
    ["Dimension", "Conclusion"],
    ["Asymétrie", "Significative dans les estimations"],
    ["Volatilité", "Léger gain QLIKE pour GJR-GARCH"],
    ["Couverture VaR", "Pas d'amélioration observée"],
    ["Décisions", "Impact concret sur les signaux"],
    ["Rentabilité", "Supériorité non démontrée"],
])

paragraph("10.2. Limites scientifiques", "Heading2")

for item in [
    "Échantillons de validation et de test de taille réduite.",
    "Test historique déjà consulté.",
    "Découpage temporel à faire confirmer par l'encadrant.",
    "Absence de démonstration statistique des gains prédictifs.",
    "Évaluation descriptive de l'Expected Shortfall.",
    "Audit temporel D05 statique et non exhaustif.",
    "Risque de révision des données financières historiques.",
    "Évaluation prospective encore incomplète.",
]:
    paragraph("• " + item)

paragraph("10.3. Perspectives", "Heading2")

paragraph(
    "Les perspectives concernent une évaluation prospective "
    "plus longue, l'étude de plusieurs régimes de marché, "
    "la validation statistique des écarts de performance "
    "et le renforcement de la traçabilité des données."
)

paragraph(
    "Le projet constitue une plateforme expérimentale "
    "académique et non une preuve de rentabilité future."
)

story.append(PageBreak())

# BIBLIOGRAPHIE

chapter("Bibliographie et références techniques")


bibliography = REPORTS / "livrables/BIB_references.md"

for line in bibliography.read_text(encoding="utf-8").splitlines():
    line = line.strip()

    if line.startswith("## "):
        paragraph(line[3:], "Heading2")
    elif line.startswith("- "):
        paragraph(line[2:])
    elif line and not line.startswith("#"):
        paragraph(line)

paragraph("Dépôt et traçabilité", "Heading2")

paragraph(
    "https://github.com/Manar-um5/Trading_intelligent"
)

paragraph("Branche : improvement-prof-feedback")
paragraph("Commit de base : 25b0ddc (rapport en cours de finalisation)")

paragraph(
    "Les références bibliographiques et les contributions "
    "des membres du projet devront être vérifiées "
    "avant le dépôt définitif."
)

doc = Report(
    str(DEST),
    pagesize=A4,
    rightMargin=55,
    leftMargin=55,
    topMargin=50,
    bottomMargin=60,
    title="B08 EEM QuantLab - Rapport D10 V5",
    author="Manar El Mahraz"
)

doc.multiBuild(
    story,
    onFirstPage=footer,
    onLaterPages=footer
)

print("\nRAPPORT D10 GENERE")
print("Fichier :", DEST)
print("Figures integrees :", figure_number)
print("Taille :", DEST.stat().st_size, "octets")
