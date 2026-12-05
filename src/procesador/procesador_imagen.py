import cv2
import numpy as np


class ProcesadorImagen:
    def __init__(self, tamano_objetivo=(224, 224), margen=0.1):
        self.tamano_objetivo = tamano_objetivo
        self.margen = margen

    def recortar_rostro(self, imagen, caja):
        if imagen is None or imagen.size == 0:
            return None

        alto_img, ancho_img = imagen.shape[:2]
        x1, y1, x2, y2 = caja

        # Calcular un margen proporcional para incluir bien el rostro
        ancho_caja = x2 - x1
        alto_caja = y2 - y1
        pad_x = int(ancho_caja * self.margen)
        pad_y = int(alto_caja * self.margen)

        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(ancho_img, x2 + pad_x)
        y2 = min(alto_img, y2 + pad_y)

        recorte = imagen[y1:y2, x1:x2]
        if recorte.size == 0:
            return None

        return recorte

    def preparar_para_cnn(self, recorte_bgr):
        if recorte_bgr is None or recorte_bgr.size == 0:
            return None

        # OpenCV lee en BGR, pero EfficientNet espera RGB
        recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
        rostro_redimensionado = cv2.resize(
            recorte_rgb,
            self.tamano_objetivo,
            interpolation=cv2.INTER_AREA
        )
        return rostro_redimensionado

    def dibujar_resultado(self, imagen, caja, expresion, confianza):
        x1, y1, x2, y2 = caja
        color = (0, 220, 100)

        cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2)

        texto = f"{expresion} ({confianza:.1f}%)"
        (ancho_txt, alto_txt), _ = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )

        # Fondo sólido detrás del texto para que siempre sea legible
        y_texto = max(y1 - 10, alto_txt + 10)
        cv2.rectangle(
            imagen,
            (x1, y_texto - alto_txt - 8),
            (x1 + ancho_txt + 8, y_texto + 4),
            color,
            -1
        )
        cv2.putText(
            imagen,
            texto,
            (x1 + 4, y_texto - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (15, 15, 15),
            2,
            cv2.LINE_AA
        )

        return imagen