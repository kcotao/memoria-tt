"""Figura: detecciones de la red con DPLSTM (6c) en tomas propias con dos personas.

Uso (entorno openeb): python fig_inferencia.py
Para cada (toma, instante) pinta 33 ms de eventos (filtrados con BAF de 10 ms) y las cajas de la 6c
(entrada reducida) con puntaje >= UMBRAL. Guarda memoria/img/05/inferencia_propias.jpg.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from metavision_core.event_io import EventsIterator

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ / "fes_rvt" / "revision"))
from medir_ruido import filtro_baf  # noqa: E402

SES = RAIZ / "datos_propios" / "sesion_20261126_lab"
PRED = Path(r"C:\Users\flavi\Downloads\Etiquetas y videos TT2, grabacion UOH"
            r"\predicciones_propios_20261126\propios_20261126\6c_reducida")
SALIDA = Path(__file__).resolve().parents[1] / "05" / "inferencia_propias.jpg"
W, H = 1280, 720
DT_BAF, VENT = 10_000, 33_333
UMBRAL = 0.3
CASOS = [("MC_01", 8.0), ("MC_01", 20.0), ("C6_03", 30.0), ("C6_03", 60.0)]


def leer(ruta, t0, t1):
    t0 = (t0 // 5000) * 5000
    partes = [ev.copy() for ev in EventsIterator(str(ruta), start_ts=t0, delta_t=5000, max_duration=t1 - t0 + 5000)
              if len(ev)]
    ev = np.concatenate(partes)
    ev = ev[ev["t"] <= t1]
    return (ev["x"].astype(np.int64), ev["y"].astype(np.int64), ev["p"].astype(np.int64),
            ev["t"].astype(np.int64))


paneles = []
for cod, seg in CASOS:
    toma = next(SES.glob(f"propio_20261126_lab_{cod}*"))
    z = np.load(next(PRED.glob(f"{cod}_*.npz")))
    t_us = z["t_us"]
    k = int(np.argmin(np.abs(t_us - seg * 1e6)))
    tc = int(t_us[k])
    x, y, p, t = leer(toma / "eventos.raw", tc - VENT - DT_BAF, tc)
    m = filtro_baf(x, y, t, W, H, DT_BAF) & (t >= tc - VENT)
    img = np.full((H, W, 3), 255, np.uint8)
    img[y[m & (p == 1)], x[m & (p == 1)]] = (40, 40, 40)
    img[y[m & (p == 0)], x[m & (p == 0)]] = (200, 120, 40)
    n = 0
    for d in z["det"][z["paso"] == k]:
        if d[4] >= UMBRAL:
            x0, y0, x1, y1 = (int(round(v)) for v in d[:4])
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 120, 255), 4)
            cv2.putText(img, f"{d[4]:.2f}".replace(".", ","), (x0, max(y0 - 8, 30)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 120, 255), 2, cv2.LINE_AA)
            n += 1
    cv2.putText(img, f"{cod}, t = {tc / 1e6:.1f} s".replace(".", ","), (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                (0, 0, 0), 2, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (160, 160, 160), 2)
    paneles.append(img)
    print(cod, seg, "paso", k, "cajas", n)

sep_v = np.full((H, 20, 3), 255, np.uint8)
fila1 = np.hstack([paneles[0], sep_v, paneles[1]])
fila2 = np.hstack([paneles[2], sep_v, paneles[3]])
img = np.vstack([fila1, np.full((20, fila1.shape[1], 3), 255, np.uint8), fila2])
img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
SALIDA.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(SALIDA), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("->", SALIDA)
