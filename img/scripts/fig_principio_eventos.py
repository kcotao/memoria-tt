"""Figura: principio de funcionamiento de un píxel de una cámara de eventos (señal sintética).

Uso (entorno TT1): python fig_principio_eventos.py
Simula el logaritmo de la intensidad de un píxel y genera un evento ON u OFF cada vez que
cambia en más de un umbral C respecto del nivel del último evento. Guarda
memoria/img/02/principio_eventos.pdf.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "02" / "principio_eventos.pdf"
ON, OFF = "#f47230", "#257de0"
TINTA, TINTA2 = "#222222", "#6b6b6b"
C = 0.15

t = np.linspace(0, 1, 4000)
# Un borde claro que pasa por el píxel y luego uno oscuro, más una zona sin cambios.
log_i = (0.55 * np.exp(-((t - 0.25) / 0.07) ** 2)
         - 0.45 * np.exp(-((t - 0.68) / 0.05) ** 2)
         + 0.08 * np.sin(2 * np.pi * 1.5 * t))

ref = log_i[0]
ev_t, ev_p, nivel = [], [], [ref]
niv_t = [t[0]]
for ti, li in zip(t, log_i):
    while li - ref >= C:
        ref += C
        ev_t.append(ti); ev_p.append(1); niv_t.append(ti); nivel.append(ref)
    while ref - li >= C:
        ref -= C
        ev_t.append(ti); ev_p.append(-1); niv_t.append(ti); nivel.append(ref)
niv_t.append(t[-1]); nivel.append(nivel[-1])
ev_t, ev_p = np.array(ev_t), np.array(ev_p)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA2, "ytick.color": TINTA2})
fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(6.2, 3.6), sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})

ax0.plot(t, log_i, color=TINTA, lw=2, label=r"$\log I(t)$")
ax0.step(niv_t, nivel, where="post", color=TINTA2, lw=1, ls="--",
         label="nivel del último evento")
ax0.set_ylabel(r"$\log I$")
ax0.legend(loc="upper right", frameon=False, fontsize=8)
# Marca del umbral C en el primer evento ON.
k = int(np.argmax(ev_p == 1))
y0 = nivel[k]
ax0.annotate("", xy=(ev_t[k] + 0.012, y0 + C), xytext=(ev_t[k] + 0.012, y0),
             arrowprops=dict(arrowstyle="<->", color=TINTA2, lw=0.8))
ax0.text(ev_t[k] + 0.02, y0 + C / 2, r"$C$", va="center", color=TINTA, fontsize=9)

for p, color, nombre in ((1, ON, "ON"), (-1, OFF, "OFF")):
    sel = ev_t[ev_p == p]
    ax1.vlines(sel, 0, p, color=color, lw=2)
    ax1.plot(sel, np.full(sel.shape, p), ls="none", marker="^" if p > 0 else "v",
             ms=5, color=color, label=f"evento {nombre}")
ax1.axhline(0, color=TINTA2, lw=0.6)
ax1.set_ylim(-1.5, 1.5)
ax1.set_yticks([-1, 1], ["OFF", "ON"])
ax1.set_xlabel("Tiempo")
ax1.set_xticks([])
for ax in (ax0, ax1):
    ax.spines[["top", "right"]].set_visible(False)
ax0.set_yticks([])

SALIDA.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA, bbox_inches="tight")
fig.savefig(SALIDA.with_suffix(".png"), dpi=150, bbox_inches="tight")
print("eventos ON", int((ev_p > 0).sum()), "OFF", int((ev_p < 0).sum()), "->", SALIDA)
