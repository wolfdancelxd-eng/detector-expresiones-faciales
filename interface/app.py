import os
import sys
import time
import av
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration

# Asegurar que Python encuentre la carpeta src desde la raíz del proyecto
RUTA_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if RUTA_RAIZ not in sys.path:
    sys.path.insert(0, RUTA_RAIZ)

from src.detector.detector_rostros import DetectorRostros
from src.procesador.procesador_imagen import ProcesadorImagen
from src.clasificador.clasificador_expresiones import ClasificadorExpresiones
from src.camara.camara_web import CamaraWeb, detectar_camaras_disponibles
from src.utilidades.ayudantes import (
    bytes_a_imagen_bgr,
    bgr_a_rgb,
    guardar_imagen_resultado,
    guardar_reporte_json
)


@st.cache_resource
def cargar_modelos():
    detector = DetectorRostros(confianza_min=0.5)
    clasificador = ClasificadorExpresiones()
    procesador = ProcesadorImagen()
    return detector, clasificador, procesador


def analizar_fotograma(imagen_bgr, detector, clasificador, procesador):
    imagen_dibujada = imagen_bgr.copy()
    rostros = detector.detectar(imagen_bgr)
    resultados_rostros = []

    for idx, rostro in enumerate(rostros, start=1):
        caja = rostro["caja"]
        recorte = procesador.recortar_rostro(imagen_bgr, caja)
        rostro_listo = procesador.preparar_para_cnn(recorte)
        prediccion = clasificador.predecir(rostro_listo)

        if prediccion is not None:
            emocion = prediccion["emocion"]
            confianza = prediccion["confianza"]

            procesador.dibujar_resultado(imagen_dibujada, caja, emocion, confianza)
            resultados_rostros.append({
                "rostro": idx,
                "caja": caja,
                "emocion": emocion,
                "confianza": confianza,
                "probabilidades": prediccion["probabilidades"]
            })

    return imagen_dibujada, resultados_rostros


def crear_procesador_webrtc(detector, clasificador, procesador):
    class ProcesadorEmocionesWebRTC(VideoProcessorBase):
        def __init__(self):
            self.ultimas_detecciones = []

        def recv(self, frame):
            imagen_bgr = frame.to_ndarray(format="bgr24")
            imagen_final, detecciones = analizar_fotograma(
                imagen_bgr, detector, clasificador, procesador
            )
            self.ultimas_detecciones = detecciones
            return av.VideoFrame.from_ndarray(imagen_final, format="bgr24")

    return ProcesadorEmocionesWebRTC


def main():
    st.set_page_config(
        page_title="Reconocimiento de Expresiones Faciales",
        layout="wide"
    )

    st.title("Reconocimiento de Expresiones Faciales")
    st.caption("Detección con YOLOv8n-face y clasificación de 7 emociones con EfficientNet-B0 (CPU)")

    detector, clasificador, procesador = cargar_modelos()

    tab_imagen, tab_camara = st.tabs(["Analizar Imagen", "Cámara Web en Vivo"])

    # --- PESTAÑA 1: IMAGEN ---
    with tab_imagen:
        archivo = st.file_uploader(
            "Selecciona una imagen con uno o más rostros",
            type=["jpg", "jpeg", "png"]
        )

        if archivo is not None:
            imagen_bgr = bytes_a_imagen_bgr(archivo.read())

            if imagen_bgr is None:
                st.error("No se pudo leer la imagen subida.")
            else:
                imagen_final, detecciones = analizar_fotograma(
                    imagen_bgr, detector, clasificador, procesador
                )

                col1, col2 = st.columns([3, 2])

                with col1:
                    st.image(
                        bgr_a_rgb(imagen_final),
                        caption=f"Rostros detectados: {len(detecciones)}",
                        use_container_width=True
                    )

                with col2:
                    if not detecciones:
                        st.warning("No se detectaron rostros en esta imagen.")
                    else:
                        for item in detecciones:
                            st.subheader(f"Rostro #{item['rostro']}: {item['emocion']} ({item['confianza']}%)")
                            for emo, porc in item["probabilidades"].items():
                                st.progress(int(porc), text=f"{emo}: {porc}%")

                        if st.button("Guardar imagen y reporte JSON"):
                            ruta_img = guardar_imagen_resultado(imagen_final, prefijo="img")
                            ruta_rep = guardar_reporte_json(detecciones, origen="imagen")
                            st.success(f"Guardado en:\n- {ruta_img}\n- {ruta_rep}")

    # --- PESTAÑA 2: CÁMARA WEB ---
    with tab_camara:
        camaras_locales = detectar_camaras_disponibles()

        # En servidor (Render) no hay cámaras físicas: transmisión en vivo vía WebRTC
        if not camaras_locales:
            st.info("Presiona START para activar el reconocimiento facial en tiempo real.")
            col_video, col_datos = st.columns([3, 2])

            with col_video:
                ctx = webrtc_streamer(
                    key="emociones-webrtc",
                    video_processor_factory=crear_procesador_webrtc(
                        detector, clasificador, procesador
                    ),
                    rtc_configuration=RTCConfiguration(
                        {
                            "iceServers": [
                                {"urls": ["stun:stun.l.google.com:19302"]},
                                {
                                    "urls": ["turn:openrelay.metered.ca:80"],
                                    "username": "openrelayproject",
                                    "credential": "openrelayproject",
                                },
                                {
                                    "urls": ["turn:openrelay.metered.ca:443"],
                                    "username": "openrelayproject",
                                    "credential": "openrelayproject",
                                },
                            ]
                        }
                    ),
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                        "audio": False,
                    },
                    async_processing=True,
                )

            with col_datos:
                espacio_datos = st.empty()
                if ctx.state.playing:
                    while ctx.state.playing:
                        detecciones = (
                            ctx.video_processor.ultimas_detecciones
                            if ctx.video_processor
                            else []
                        )
                        with espacio_datos.container():
                            if not detecciones:
                                st.info("Buscando rostro...")
                            else:
                                principal = detecciones[0]
                                st.subheader(f"{principal['emocion']} ({principal['confianza']}%)")
                                for emo, porc in principal["probabilidades"].items():
                                    st.progress(int(porc), text=f"{emo}: {porc}%")
                        time.sleep(0.15)
        else:
            opciones_cam = {"Automática (Priorizar Celular / Externa)": None}
            for idx, etiqueta in camaras_locales:
                opciones_cam[etiqueta] = idx

            seleccion = st.selectbox(
                "Fuente de video:",
                options=list(opciones_cam.keys()),
                index=0
            )
            indice_elegido = opciones_cam[seleccion]

            col_btn1, col_btn2 = st.columns(2)
            iniciar = col_btn1.button("Iniciar Cámara", type="primary")
            detener = col_btn2.button("Detener Cámara")

            if iniciar:
                st.session_state["camara_activa"] = True
            if detener:
                st.session_state["camara_activa"] = False

            col_video, col_datos = st.columns([3, 2])
            espacio_video = col_video.empty()
            espacio_datos = col_datos.empty()

            if st.session_state.get("camara_activa", False):
                camara = CamaraWeb(indice=indice_elegido)
                if not camara.iniciar():
                    st.error("No se pudo abrir la cámara seleccionada. Verifica que esté conectada.")
                    st.session_state["camara_activa"] = False
                else:
                    st.caption(f"Usando índice de cámara: {camara.indice}")
                    try:
                        while st.session_state.get("camara_activa", False):
                            ok, fotograma = camara.leer_fotograma()
                            if not ok:
                                st.warning("Se perdió la señal de la cámara.")
                                break

                            frame_final, detecciones = analizar_fotograma(
                                fotograma, detector, clasificador, procesador
                            )

                            espacio_video.image(bgr_a_rgb(frame_final), use_container_width=True)

                            with espacio_datos.container():
                                if not detecciones:
                                    st.info("Buscando rostro...")
                                else:
                                    principal = detecciones[0]
                                    st.subheader(f"{principal['emocion']} ({principal['confianza']}%)")
                                    for emo, porc in principal["probabilidades"].items():
                                        st.progress(int(porc), text=f"{emo}: {porc}%")

                            time.sleep(0.03)
                    finally:
                        camara.detener()


if __name__ == "__main__":
    main()