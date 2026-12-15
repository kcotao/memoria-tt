"""Figura: un cuadro de FES wild (escena 09) con sus cajas, e histograma de tamaños de cara.

Uso (entorno TT1): python fig_fes_wild.py
Lee los histogramas de eventos de TrabajoTitulo1/datasets/09 (50 ms por cuadro) y las cajas
de 09_annotations. Guarda memoria/img/03/fes_wild_ejemplo.pdf.
"""
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

RAIZ = Path(__file__).resolve().parents[4]          # .../tt1
DATOS = RAIZ / "TrabajoTitulo1" / "datasets"
SALIDA = Path(__file__).resolve().parents[1] / "03" / "fes_wild_ejemplo.pdf"
DT_US = 50_000
ARCHIVO = "09_2"

f = h5py.File(DATOS / "09" / f"{ARCHIVO}.h5", "r")
data = f["data"]
cajas = np.load(DATOS / "09_annotations" / f"{ARCHIVO}_bbox.npy")
t_unicos, cuenta = np.unique(cajas["t"], return_counts=True)

# Cuadro con más caras anotadas, lejos del comienzo (para que haya movimiento acumulado).
validos = t_unicos > 2_000_000
t_sel = t_unicos[validos][np.argmax(cuenta[validos])]
k = int(t_sel // DT_US) - 1
k = max(0, min(k, data.shape[0] - 1))
cuadro = data[k]                                    # (2, 480, 640): OFF/ON
img = np.log1p(cuadro[0] + cuadro[1])
img = img / max(img.max(), 1e-6)
filas = np.where(img.sum(1) > 0)[0]
cols = np.where(img.sum(0) > 0)[0]
y_max = int(filas.max()) + 1 if len(filas) else img.shape[0]
x_max = int(cols.max()) + 1 if len(cols) else img.shape[1]
img = img[:y_max, :x_max]

sel = cajas[cajas["t"] == t_sel]

# Tamaños: lado menor de todas las cajas de la escena 09.
lados = []
for a in sorted((DATOS / "09_annotations").glob("09_*_bbox.npy")):
    b = np.load(a)
    lados.append(np.minimum(b["w"], b["h"]))
lados = np.concatenate(lados)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.45, 1]})
ax0.imshow(1 - img, cmap="gray", vmin=0, vmax=1)
for c in sel:
    ax0.add_patch(Rectangle((c["x"], c["y"]), c["w"], c["h"], fill=False, lw=1.2, ec="#e8833a"))
ax0.set_title(f"Escena 09, {len(sel)} caras anotadas", fontsize=10)
ax0.axis("off")

ax1.hist(lados, bins=np.arange(0, 61, 2), color="#6356a1", edgecolor="white")
med = float(np.median(lados))
ax1.axvline(med, color="#e8833a", lw=1.5, ls="--")
ax1.text(med + 1, ax1.get_ylim()[1] * 0.9, f"mediana {med:.1f} px".replace(".", ","), color="#e8833a", fontsize=9)
ax1.set_xlabel("Lado menor de la caja (píxeles)")
ax1.set_ylabel("Cajas")
ax1.set_title("Tamaño de las caras, escena 09", fontsize=10)
ax1.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
SALIDA.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA, bbox_inches="tight")
fig.savefig(SALIDA.with_suffix(".png"), dpi=150, bbox_inches="tight")
print("cuadro", k, "t", int(t_sel), "caras", len(sel), "mediana", round(med, 1), "n", len(lados), "->", SALIDA)
