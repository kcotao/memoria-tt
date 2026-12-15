"""Figura: escena vacía (V_01) y una cara en movimiento (C1_01), sin filtro y con BAF de 10 ms.

Uso (entorno openeb, p. ej. con fes_rvt/etiquetado/etiquetar.bat como plantilla de variables):
    python fig_baf.py
Toma 30 ms de eventos a mitad de cada toma (con 10 ms previos para que el BAF tenga historia) y guarda
memoria/img/04/baf_ejemplo.png.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from metavision_core.event_io import EventsIterator

RAIZ = Path(__file__).resolve().parents[3]                       # .../TrabajoTitulo2
sys.path.insert(0, str(RAIZ / "fes_rvt" / "revision"))
from medir_ruido import filtro_baf  # noqa: E402

SES = RAIZ / "datos_propios" / "sesion_20261126_lab"
SALIDA = Path(__file__).resolve().parents[1] / "04" / "baf_ejemplo.png"
W, H = 1280, 720
DT_BAF = 10_000
VENTANA = 30_000
TOMAS = [("V_01_escena_vacia", 10_000_000), ("C1_01_movimiento_rapido_cabeza", 11_000_000)]


def leer(ruta, t0, t1):
    partes = []
    for ev in EventsIterator(str(ruta), start_ts=t0, delta_t=5000, max_duration=t1 - t0):
        if len(ev):
            partes.append(ev.copy())
    ev = np.concatenate(partes)
    return (ev["x"].astype(np.int64), ev["y"].astype(np.int64), ev["p"].astype(np.int64),
            ev["t"].astype(np.int64))


def pintar(x, y, p):
    img = np.full((H, W, 3), 255, np.uint8)
    img[y[p == 1], x[p == 1]] = (40, 40, 40)
    img[y[p == 0], x[p == 0]] = (200, 120, 40)
    return img


def rotular(img, texto):
    cv2.rectangle(img, (0, 0), (W, 56), (255, 255, 255), -1)
    cv2.putText(img, texto, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (160, 160, 160), 2)
    return img


filas = []
for toma, tc in TOMAS:
    carpeta = next(SES.glob(f"propio_20261126_lab_{toma}*"))
    x, y, p, t = leer(carpeta / "eventos.raw", tc - DT_BAF, tc + VENTANA)
    sel_t = t >= tc
    baf = filtro_baf(x, y, t, W, H, DT_BAF)
    a = sel_t
    b = sel_t & baf
    cod = "_".join(toma.split("_")[:2])
    n_a, n_b = int(a.sum()), int(b.sum())
    miles = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731
    izq = rotular(pintar(x[a], y[a], p[a]), f"{cod}, sin filtro: {miles(n_a)} eventos")
    der = rotular(pintar(x[b], y[b], p[b]), f"{cod}, BAF 10 ms: {miles(n_b)} eventos")
    filas.append(np.hstack([izq, np.full((H, 20, 3), 255, np.uint8), der]))
    print(cod, n_a, n_b, f"{100 * (1 - n_b / max(n_a, 1)):.0f} % eliminado")

img = np.vstack([filas[0], np.full((20, filas[0].shape[1], 3), 255, np.uint8), filas[1]])
img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
SALIDA.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(SALIDA), img)
print("->", SALIDA)
