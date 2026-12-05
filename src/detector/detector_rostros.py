import os
from ultralytics import YOLO


class DetectorRostros:
    def __init__(self, ruta_modelo="models/pretrained/yolov8n-face.pt", confianza_min=0.5):
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(f"No se encontró el modelo en: {ruta_modelo}")

        self.confianza_min = confianza_min
        self.modelo = YOLO(ruta_modelo)

    def detectar(self, imagen, tamano_entrada=320):
        if imagen is None or imagen.size == 0:
            return []

        alto, ancho = imagen.shape[:2]

        # Inferencia en CPU con resolución reducida para ahorrar RAM
        resultados = self.modelo.predict(
            source=imagen,
            conf=self.confianza_min,
            imgsz=tamano_entrada,
            device="cpu",
            verbose=False
        )

        rostros = []

        for resultado in resultados:
            if resultado.boxes is None:
                continue

            for caja in resultado.boxes:
                x1, y1, x2, y2 = caja.xyxy[0].cpu().numpy().astype(int)
                confianza = float(caja.conf[0].cpu().numpy())

                # Ajustar coordenadas dentro de los límites de la imagen
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(ancho, int(x2))
                y2 = min(alto, int(y2))

                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    rostros.append({
                        "caja": [x1, y1, x2, y2],
                        "confianza": round(confianza, 4)
                    })

        return rostros