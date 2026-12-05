import numpy as np
from emotiefflib.facial_analysis import EmotiEffLibRecognizer


class ClasificadorExpresiones:
    def __init__(self, nombre_modelo="enet_b0_8_best_afew"):
        # Usamos motor ONNX para gastar menos RAM y correr más rápido en CPU
        self.modelo = EmotiEffLibRecognizer(
            engine="onnx",
            model_name=nombre_modelo
        )

        # Mapeo de las 7 expresiones solicitadas al español
        self.traduccion = {
            "Happiness": "Felicidad",
            "Sadness": "Tristeza",
            "Anger": "Enojo",
            "Surprise": "Sorpresa",
            "Fear": "Miedo",
            "Disgust": "Asco",
            "Neutral": "Neutralidad"
        }

    def predecir(self, rostro_rgb):
        if rostro_rgb is None or rostro_rgb.size == 0:
            return None

        # Obtener probabilidades sin procesar 
        _, probs = self.modelo.predict_emotions(rostro_rgb, logits=False)
        probs = probs[0]

        # Filtrar solo las 7 expresiones principales y normalizarlo
        puntajes = {}
        suma_total = 0.0

        for idx, etiqueta_en in self.modelo.idx_to_emotion_class.items():
            if etiqueta_en in self.traduccion:
                etiqueta_es = self.traduccion[etiqueta_en]
                valor = float(probs[idx])
                puntajes[etiqueta_es] = valor
                suma_total += valor

        porcentajes = {}
        for emocion, valor in puntajes.items():
            porcentajes[emocion] = round((valor / suma_total) * 100, 2) if suma_total > 0 else 0.0

        # Ordenar de mayor a menor probabilidad
        porcentajes_ordenados = dict(
            sorted(porcentajes.items(), key=lambda item: item[1], reverse=True)
        )

        emocion_principal = next(iter(porcentajes_ordenados))
        confianza = porcentajes_ordenados[emocion_principal]

        return {
            "emocion": emocion_principal,
            "confianza": confianza,
            "probabilidades": porcentajes_ordenados
        }