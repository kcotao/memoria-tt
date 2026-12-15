"""Figura: la misma ventana de 33 ms de FES wild en tres representaciones.

Uso (entorno TT1): python fig_representaciones.py
Lee eventos crudos de DatasetWild/extraido/wild_full/09/09/2.raw. Construye:
  (a) histograma por polaridad (lo que pierde el orden temporal),
  (b) intervalo medio del histograma apilado de 10 intervalos (el orden que sí conserva),
  (c, d) LADS con la configuración de entrenamiento (decaimiento er, taus 0,8 y 12,8,
         parches de 60, recortes 16 y 33, cuantizado a uint8 como en el caché).
Guarda memoria/img/02/representaciones.pdf.
"""
import sys
import types
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TT2 = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TT2 / "DatasetWild"))
sys.path.insert(0, str(TT2 / "LADS" / "src"))
sys.modules.setdefault("pandas", types.ModuleType("pandas"))  # LADS solo lo usa para leer CSV
import torch  # noqa: E402
from eventos_raw import leer_clip, ANCHO, ALTO  # noqa: E402
from event_lads import LADS  # noqa: E402

SALIDA = Path(__file__).resolve().parents[1] / "02" / "representaciones.pdf"
RAW = TT2 / "DatasetWild" / "extraido" / "wild_full" / "09" / "09" / "2.raw"
DT = 33_333
INICIO_S, DURACION_S = 6.0, 4.0
MIN_PREVIAS = 45                 # 1,5 s de historia antes de la ventana mostrada
TAUS, CUTOFF = [0.8, 12.8], [16, 33]
ON, OFF = np.array([0xf4, 0x72, 0x30]) / 255, np.array([0x25, 0x7d, 0xe0]) / 255

t, x, y, p = leer_clip(RAW, inicio_s=INICIO_S, duracion_s=DURACION_S)
t = t - t[0]
k_ev = (t // DT).astype(np.int64)
n_vent = int(k_ev.max()) + 1
cuenta = np.bincount(k_ev, minlength=n_vent)
k_sel = MIN_PREVIAS + int(np.argmax(cuenta[MIN_PREVIAS:]))
print("ventanas", n_vent, "seleccionada", k_sel, "eventos", int(cuenta[k_sel]))

# LADS recorriendo la historia en orden hasta la ventana elegida.
modelos = [LADS(H=ALTO, W=ANCHO, device=torch.device("cpu"), decay_func="er", decay_param=tau,
                patch_size=60, reference_event_rate=0.5) for tau in TAUS]
superf = [None] * len(TAUS)
inicio = np.searchsorted(k_ev, np.arange(n_vent + 1))
for k in range(k_sel + 1):
    a, b = inicio[k], inicio[k + 1]
    ev = np.stack([t[a:b] / 1e6, x[a:b], y[a:b], p[a:b]], 1).astype(np.float32)
    for i, m in enumerate(modelos):
        s, _, _ = m.integrateEvents(ev, time_diff_s=DT / 1e6)
        superf[i] = s
lads_q = [np.round(np.clip(s.numpy(), -c, c) * (127 / c) + 128) for s, c in zip(superf, CUTOFF)]

a, b = inicio[k_sel], inicio[k_sel + 1]
xs, ys, ps, ts = x[a:b].astype(int), y[a:b].astype(int), p[a:b], t[a:b] - k_sel * DT
n_on = np.zeros((ALTO, ANCHO)); n_off = np.zeros((ALTO, ANCHO))
np.add.at(n_on, (ys[ps == 1], xs[ps == 1]), 1)
np.add.at(n_off, (ys[ps == 0], xs[ps == 0]), 1)
f_on = np.clip(np.log1p(n_on) / np.log1p(10), 0, 1)[..., None]
f_off = np.clip(np.log1p(n_off) / np.log1p(10), 0, 1)[..., None]
img_pol = np.clip(1 - f_on * (1 - ON) - f_off * (1 - OFF), 0, 1)

intervalo = np.minimum(ts * 10 // DT, 9)
suma = np.zeros((ALTO, ANCHO)); n_tot = np.zeros((ALTO, ANCHO))
np.add.at(suma, (ys, xs), intervalo); np.add.at(n_tot, (ys, xs), 1)
medio = np.where(n_tot >= 2, suma / np.maximum(n_tot, 1), np.nan)
ms_medio = (medio + 0.5) * DT / 10 / 1000

plt.rcParams.update({"font.size": 9})
Y0 = 150  # recorte: las personas están en la mitad inferior
img_pol, ms_medio = img_pol[Y0:], ms_medio[Y0:]
lads_q = [q[Y0:] for q in lads_q]
fig, ejes = plt.subplots(2, 2, figsize=(7.2, 4.0), constrained_layout=True)
(ax_a, ax_b), (ax_c, ax_d) = ejes
ax_a.imshow(img_pol)
ax_a.set_title("(a) Histograma por polaridad", fontsize=9)
ax_a.plot([], [], "s", color=ON, label="ON"); ax_a.plot([], [], "s", color=OFF, label="OFF")
ax_a.legend(loc="lower right", fontsize=7, frameon=True)
cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("white")
im_b = ax_b.imshow(ms_medio, cmap=cmap, vmin=0, vmax=DT / 1000)
ax_b.set_title("(b) Histograma apilado: momento medio\nde los eventos dentro de la ventana", fontsize=9)
cb = fig.colorbar(im_b, ax=ax_b, shrink=0.8); cb.set_label("ms desde el inicio", fontsize=8)
for ax, q, tau in ((ax_c, lads_q[0], TAUS[0]), (ax_d, lads_q[1], TAUS[1])):
    ax.imshow(q, cmap="gray", vmin=0, vmax=255)
    ax.set_title(f"({'c' if ax is ax_c else 'd'}) LADS, " + r"$\tau$" + f" = {tau}".replace(".", ","),
                 fontsize=9)
for ax in ejes.flat:
    ax.set_xticks([]); ax.set_yticks([])

SALIDA.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(SALIDA, bbox_inches="tight")
fig.savefig(SALIDA.with_suffix(".png"), dpi=150, bbox_inches="tight")
print("->", SALIDA)
