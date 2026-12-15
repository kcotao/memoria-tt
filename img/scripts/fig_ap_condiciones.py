"""Figura: AP50 por condición en las grabaciones propias, YuNet (RGB) frente a los modelos de eventos.

Uso (entorno TT1): python fig_ap_condiciones.py
Los valores son los de la tabla tab:rgb-eventos (05-resultados/03-rgb-vs-eventos.tex), que salen
de fes_rvt/evaluacion/resultados_manual/{yunet,3c_cero,6b,6c,rvt27}.json (17 tomas).
Guarda memoria/img/05/ap_condiciones.pdf.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "05" / "ap_condiciones.pdf"
TINTA, TINTA2, GRILLA = "#222222", "#6b6b6b", "#e4e4e4"

condiciones = ["Contraluz", "Poca luz", "Cambio de luz", "Movimiento rápido", "Varias caras",
               "Giro de cabeza", "Quieto", "Parpadeo de luces", "Caras grandes", "Total"]
ap = {  # YuNet, 3c, 6b, 6c, RVT
    "YuNet (RGB)": [0.51, 0.51, 0.96, 0.99, 1.00, 0.96, 1.00, 1.00, 1.00, 0.84],
    "3c": [0.52, 0.22, 0.19, 0.52, 0.71, 0.74, 0.20, 0.32, 0.45, 0.50],
    "6b": [0.39, 0.18, 0.11, 0.40, 0.76, 0.76, 0.22, 0.30, 0.29, 0.44],
    "6c": [0.31, 0.31, 0.23, 0.64, 0.79, 0.76, 0.25, 0.33, 0.43, 0.49],
    "RVT": [0.47, 0.11, 0.27, 0.74, 0.73, 0.70, 0.21, 0.38, 0.32, 0.48],
}
estilo = {  # color, marcador
    "YuNet (RGB)": (TINTA, "D"),
    "3c": ("#257de0", "o"),
    "6b": ("#f47230", "s"),
    "6c": ("#00b894", "^"),
    "RVT": ("#f2a600", "v"),
}

y = np.arange(len(condiciones))[::-1].astype(float)
y[-1] -= 0.4  # separa la fila Total
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for yi in y:
    ax.axhline(yi, color=GRILLA, lw=0.8, zorder=0)
for nombre, vals in ap.items():
    color, mk = estilo[nombre]
    ax.plot(vals, y, ls="none", marker=mk, ms=7, color=color, mec="white", mew=0.8,
            label=nombre, zorder=3)
ax.set_yticks(y, condiciones)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.set_xlim(0, 1.02)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
ax.set_xlabel("AP50", color=TINTA)
ax.tick_params(colors=TINTA2, labelsize=9)
for lbl in ax.get_yticklabels():
    lbl.set_color(TINTA)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color(TINTA2)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=5, frameon=False, fontsize=9,
          handletextpad=0.3, columnspacing=1.2)

SALIDA.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA, bbox_inches="tight")
fig.savefig(SALIDA.with_suffix(".png"), dpi=150, bbox_inches="tight")
print("->", SALIDA)
