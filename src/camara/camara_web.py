import cv2


def detectar_camaras_disponibles(max_indices=3):
    disponibles = []
    for idx in range(max_indices):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                etiqueta = f"Cámara {idx} (Integrada)" if idx == 0 else f"Cámara {idx} (Externa / Celular)"
                disponibles.append((idx, etiqueta))
        cap.release()
    return disponibles


class CamaraWeb:
    def __init__(self, indice=None, ancho=640, alto=480):
        # Si no se indica índice, prioriza externa (1) y luego integrada (0)
        self.indice = indice
        self.ancho = ancho
        self.alto = alto
        self.captura = None

    def _probar_indice(self, idx):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)

        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
            cap.release()
        return None

    def iniciar(self):
        if self.indice is not None:
            self.captura = self._probar_indice(self.indice)
        else:
            # Condición automática: primero busca cámara externa/celular (1), si no usa la integrada (0)
            for idx in (1, 0):
                self.captura = self._probar_indice(idx)
                if self.captura is not None:
                    self.indice = idx
                    break

        if self.captura is None:
            return False

        self.captura.set(cv2.CAP_PROP_FRAME_WIDTH, self.ancho)
        self.captura.set(cv2.CAP_PROP_FRAME_HEIGHT, self.alto)
        self.captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return True

    def leer_fotograma(self):
        if self.captura is None or not self.captura.isOpened():
            return False, None

        exito, fotograma = self.captura.read()
        if not exito or fotograma is None:
            return False, None

        fotograma = cv2.flip(fotograma, 1)
        return True, fotograma

    def detener(self):
        if self.captura is not None:
            self.captura.release()
            self.captura = None