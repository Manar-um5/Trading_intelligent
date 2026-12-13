from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path("reports/final/figures")
OUT.mkdir(parents=True, exist_ok=True)

def create():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    return fig, ax

def box(ax, x, y, text, color="#EAF1FA"):
    ax.text(
        x, y, text,
        ha="center", va="center",
        fontsize=11,
        bbox=dict(
            boxstyle="round,pad=0.65",
            facecolor=color,
            edgecolor="#24476B"
        )
    )

def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color="#526779",
            lw=1.6
        )
    )

fig, ax = create()

box(ax, 5, 9, "Yahoo Finance : EEM et SPY")
box(ax, 5, 7.5, "D02 - Collecte et controle qualite")
box(ax, 5, 6, "Preparation des donnees et features")
box(ax, 2.5, 4.5, "D03 / D05\nPrevision des rendements")
box(ax, 7.5, 4.5, "D04\nVolatilite, VaR et ES")
box(ax, 5, 3, "D06 - Moteur de decision")
box(ax, 2.5, 1.6, "Backtesting")
box(ax, 7.5, 1.6, "D08 - Paper Trading")
box(ax, 5, 0.3, "D07 - Dashboard Streamlit", "#E3F3E8")

arrow(ax, 5, 8.6, 5, 7.9)
arrow(ax, 5, 7.1, 5, 6.4)
arrow(ax, 4.5, 5.6, 2.5, 5.1)
arrow(ax, 5.5, 5.6, 7.5, 5.1)
arrow(ax, 2.5, 3.9, 4.5, 3.4)
arrow(ax, 7.5, 3.9, 5.5, 3.4)
arrow(ax, 4.5, 2.6, 2.5, 2)
arrow(ax, 5.5, 2.6, 7.5, 2)
arrow(ax, 2.5, 1.2, 4.5, 0.7)
arrow(ax, 7.5, 1.2, 5.5, 0.7)

ax.set_title(
    "Architecture fonctionnelle B08 EEM QuantLab",
    fontsize=15, fontweight="bold"
)

fig.text(
    0.5, 0.01,
    "D09 : tests, tracabilite et reproductibilite",
    ha="center", fontsize=10
)

fig.savefig(
    OUT / "D01_architecture_globale.png",
    dpi=200, bbox_inches="tight"
)
plt.close(fig)

fig, ax = create()

box(ax, 5, 9, "Entree : 20 rendements normalises")
box(ax, 2.5, 6.8, "LSTM\n32 neurones caches")
box(ax, 7.5, 6.8, "GRU\n32 neurones caches")
box(ax, 5, 4.6, "Dernier etat recurrent")
box(ax, 5, 3, "Couche lineaire : 32 vers 1")
box(ax, 5, 1.6, "Softplus + 0.000001")
box(ax, 5, 0.2, "Variance prevue a J+1", "#E3F3E8")

arrow(ax, 4.5, 8.6, 2.5, 7.5)
arrow(ax, 5.5, 8.6, 7.5, 7.5)
arrow(ax, 2.5, 6.1, 4.5, 5)
arrow(ax, 7.5, 6.1, 5.5, 5)
arrow(ax, 5, 4.2, 5, 3.4)
arrow(ax, 5, 2.6, 5, 2)
arrow(ax, 5, 1.2, 5, 0.6)

ax.set_title(
    "Architectures alternatives LSTM et GRU",
    fontsize=15, fontweight="bold"
)

fig.text(
    0.5, 0.01,
    "Adam | QLIKE | 50 epochs | Batch 32 | LR 0.001",
    ha="center", fontsize=10
)

fig.savefig(
    OUT / "D04_architecture_lstm_gru.png",
    dpi=200, bbox_inches="tight"
)
plt.close(fig)

print("Deux schemas generes avec succes")
