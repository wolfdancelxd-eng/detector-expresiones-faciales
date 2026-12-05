import os
import json
from datetime import datetime
import cv2
import numpy as np


def bytes_a_imagen_bgr(datos_bytes):
    if not datos_bytes:
        return None
    arreglo = np.frombuffer(datos_bytes, np.uint8)
    return cv2.imdecode(arreglo, cv2.IMREAD_COLOR)


def bgr_a_rgb(imagen_bgr):
    if imagen_bgr is None or imagen_bgr.size == 0:
        return None
    return cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)


def guardar_imagen_resultado(imagen_bgr, carpeta="resultados/images", prefijo="resultado"):
    if imagen_bgr is None or imagen_bgr.size == 0:
        return None

    os.makedirs(carpeta, exist_ok=True)
    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_salida = os.path.join(carpeta, f"{prefijo}_{marca_tiempo}.jpg")

    cv2.imwrite(ruta_salida, imagen_bgr)
    return ruta_salida


def guardar_reporte_json(resultados_rostros, origen="imagen", carpeta="resultados/reports"):
    os.makedirs(carpeta, exist_ok=True)
    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_reporte = os.path.join(carpeta, f"reporte_{origen}_{marca_tiempo}.json")

    contenido = {
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "origen": origen,
        "total_rostros": len(resultados_rostros),
        "detecciones": resultados_rostros
    }

    with open(ruta_reporte, "w", encoding="utf-8") as archivo:
        json.dump(contenido, archivo, ensure_ascii=False, indent=2)

    return ruta_reporte