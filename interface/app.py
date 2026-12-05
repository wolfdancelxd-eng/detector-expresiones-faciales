import os
import sys
import time
import base64
import torch
import streamlit as st
import streamlit.components.v1 as components

torch.set_num_threads(1)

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


@st.cache_data
def obtener_modelos_onnx_base64():
    ruta_yolo = os.path.join(RUTA_RAIZ, "static", "models", "yolov8n-face.onnx")
    ruta_emo = os.path.join(RUTA_RAIZ, "static", "models", "enet_b0_8_best_afew.onnx")
    with open(ruta_yolo, "rb") as f:
        yolo_b64 = base64.b64encode(f.read()).decode("ascii")
    with open(ruta_emo, "rb") as f:
        emo_b64 = base64.b64encode(f.read()).decode("ascii")
    return yolo_b64, emo_b64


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


def renderizar_camara_onnx_tiempo_real():
    """Ejecuta YOLOv8n-face + EfficientNet-B0 en tiempo real directo en el navegador del cliente."""
    yolo_b64, emo_b64 = obtener_modelos_onnx_base64()

    html_webrtc_local = """
    <!DOCTYPE html>
    <html lang="es">
    <head>
      <meta charset="UTF-8" />
      <script src="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js"></script>
      <style>
        * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
        body { margin: 0; padding: 8px; background: transparent; color: #f1f5f9; }
        .layout { display: grid; grid-template-columns: 1.5fr 1fr; gap: 16px; align-items: start; }
        @media (max-width: 768px) { .layout { grid-template-columns: 1fr; } }
        .video-wrap {
          position: relative; width: 100%; background: #0f172a;
          border-radius: 12px; overflow: hidden; border: 1px solid #334155;
        }
        video, canvas { display: block; width: 100%; height: auto; }
        canvas { position: absolute; top: 0; left: 0; pointer-events: none; }
        .panel {
          background: #1e293b; border: 1px solid #334155;
          border-radius: 12px; padding: 16px;
        }
        .controls { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
        button {
          background: #2563eb; color: #fff; border: none; padding: 10px 16px;
          border-radius: 8px; font-weight: 600; cursor: pointer; font-size: 14px;
        }
        button:disabled { opacity: 0.5; cursor: not-allowed; }
        button.sec { background: #475569; }
        .status { font-size: 13px; color: #94a3b8; margin-bottom: 12px; }
        .top-emo { font-size: 20px; font-weight: 700; color: #4ade80; margin-bottom: 12px; }
        .bar-row { margin-bottom: 8px; }
        .bar-label { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 3px; }
        .bar-bg { width: 100%; height: 8px; background: #0f172a; border-radius: 99px; overflow: hidden; }
        .bar-fill { height: 100%; background: #38bdf8; transition: width 0.12s ease; }
      </style>
    </head>
    <body>
      <div class="controls">
        <button id="btnStart" disabled>Cargando modelos IA...</button>
        <button id="btnFlip" class="sec" disabled>Cambiar Cámara</button>
      </div>
      <div id="status" class="status">Inicializando modelos ONNX en memoria...</div>

      <div class="layout">
        <div class="video-wrap">
          <video id="video" autoplay playsinline muted></video>
          <canvas id="overlay"></canvas>
        </div>

        <div class="panel">
          <div id="topEmo" class="top-emo">Esperando cámara...</div>
          <div id="bars"></div>
        </div>
      </div>

      <script>
        const CLASES_8 = ["Anger", "Contempt", "Disgust", "Fear", "Happiness", "Neutral", "Sadness", "Surprise"];
        const TRADUCCION = {
          "Happiness": "Felicidad",
          "Sadness": "Tristeza",
          "Anger": "Enojo",
          "Surprise": "Sorpresa",
          "Fear": "Miedo",
          "Disgust": "Asco",
          "Neutral": "Neutralidad"
        };

        let yoloSession = null;
        let emoSession = null;
        let streamActual = null;
        let facingMode = "user";
        let ejecutando = false;

        const video = document.getElementById("video");
        const overlay = document.getElementById("overlay");
        const ctxOverlay = overlay.getContext("2d");
        const btnStart = document.getElementById("btnStart");
        const btnFlip = document.getElementById("btnFlip");
        const statusEl = document.getElementById("status");
        const topEmoEl = document.getElementById("topEmo");
        const barsEl = document.getElementById("bars");

        const cYolo = document.createElement("canvas");
        cYolo.width = 320; cYolo.height = 320;
        const ctxYolo = cYolo.getContext("2d", { willReadFrequently: true });

        const cFace = document.createElement("canvas");
        cFace.width = 224; cFace.height = 224;
        const ctxFace = cFace.getContext("2d", { willReadFrequently: true });

        function base64ToUint8Array(b64) {
          const bin = atob(b64);
          const len = bin.length;
          const bytes = new Uint8Array(len);
          for (let i = 0; i < len; i++) {
            bytes[i] = bin.charCodeAt(i);
          }
          return bytes;
        }

        async function cargarModelos() {
          try {
            ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";

            statusEl.textContent = "Cargando detector YOLOv8n-face...";
            const yoloBytes = base64ToUint8Array("__YOLO_B64__");
            yoloSession = await ort.InferenceSession.create(yoloBytes, { executionProviders: ["wasm"] });

            statusEl.textContent = "Cargando clasificador EfficientNet-B0...";
            const emoBytes = base64ToUint8Array("__EMO_B64__");
            emoSession = await ort.InferenceSession.create(emoBytes, { executionProviders: ["wasm"] });

            statusEl.textContent = "Modelos listos en tu dispositivo. Presiona Iniciar Cámara en Vivo.";
            btnStart.textContent = "Iniciar Cámara en Vivo";
            btnStart.disabled = false;
            btnFlip.disabled = false;
            btnStart.onclick = () => ejecutando ? detenerCamara() : iniciarCamara();
          } catch (err) {
            statusEl.textContent = "Error ONNX: " + err.message;
            btnStart.textContent = "Reintentar Carga";
            btnStart.disabled = false;
            btnStart.onclick = () => { btnStart.disabled = true; cargarModelos(); };
          }
        }

        async function iniciarCamara() {
          if (streamActual) {
            streamActual.getTracks().forEach(t => t.stop());
          }
          try {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
              throw new Error("El navegador bloqueó el acceso a cámara en este contexto.");
            }
            try {
              streamActual = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: facingMode },
                audio: false
              });
            } catch (_) {
              streamActual = await navigator.mediaDevices.getUserMedia({
                video: true,
                audio: false
              });
            }
            video.srcObject = streamActual;
            await video.play();
            overlay.width = video.videoWidth || 640;
            overlay.height = video.videoHeight || 480;
            ejecutando = true;
            btnStart.textContent = "Detener Cámara";
            statusEl.textContent = "Analizando video en tiempo real...";
            bucleInferencia();
          } catch (e) {
            statusEl.textContent = "Error al abrir cámara: " + e.name + " - " + e.message;
          }
        }

        function detenerCamara() {
          ejecutando = false;
          if (streamActual) {
            streamActual.getTracks().forEach(t => t.stop());
            streamActual = null;
          }
          ctxOverlay.clearRect(0, 0, overlay.width, overlay.height);
          btnStart.textContent = "Iniciar Cámara en Vivo";
          statusEl.textContent = "Cámara detenida.";
        }

        btnFlip.onclick = () => {
          facingMode = facingMode === "user" ? "environment" : "user";
          if (ejecutando) iniciarCamara();
        };

        function prepararTensorYolo() {
          ctxYolo.drawImage(video, 0, 0, 320, 320);
          const imgData = ctxYolo.getImageData(0, 0, 320, 320).data;
          const floatData = new Float32Array(3 * 320 * 320);
          const area = 320 * 320;
          for (let i = 0; i < area; i++) {
            floatData[i] = imgData[i * 4] / 255.0;
            floatData[area + i] = imgData[i * 4 + 1] / 255.0;
            floatData[2 * area + i] = imgData[i * 4 + 2] / 255.0;
          }
          return new ort.Tensor("float32", floatData, [1, 3, 320, 320]);
        }

        function detectarMejorRostro(outputTensor) {
          const data = outputTensor.data;
          const dims = outputTensor.dims;
          const numBoxes = dims[2];
          let bestConf = 0.5;
          let bestBox = null;

          for (let i = 0; i < numBoxes; i++) {
            const conf = data[4 * numBoxes + i];
            if (conf > bestConf) {
              bestConf = conf;
              const cx = data[0 * numBoxes + i];
              const cy = data[1 * numBoxes + i];
              const w = data[2 * numBoxes + i];
              const h = data[3 * numBoxes + i];
              bestBox = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
            }
          }
          return bestBox;
        }

        function prepararTensorRostro(x1, y1, x2, y2) {
          const sx = video.videoWidth / 320;
          const sy = video.videoHeight / 320;
          const rx = Math.max(0, x1 * sx);
          const ry = Math.max(0, y1 * sy);
          const rw = Math.min(video.videoWidth - rx, (x2 - x1) * sx);
          const rh = Math.min(video.videoHeight - ry, (y2 - y1) * sy);

          ctxFace.drawImage(video, rx, ry, rw, rh, 0, 0, 224, 224);
          const imgData = ctxFace.getImageData(0, 0, 224, 224).data;
          const floatData = new Float32Array(3 * 224 * 224);
          const area = 224 * 224;
          const mean = [0.485, 0.456, 0.406];
          const std = [0.229, 0.224, 0.225];

          for (let i = 0; i < area; i++) {
            floatData[i] = ((imgData[i * 4] / 255.0) - mean[0]) / std[0];
            floatData[area + i] = ((imgData[i * 4 + 1] / 255.0) - mean[1]) / std[1];
            floatData[2 * area + i] = ((imgData[i * 4 + 2] / 255.0) - mean[2]) / std[2];
          }
          return { tensor: new ort.Tensor("float32", floatData, [1, 3, 224, 224]), rect: [rx, ry, rw, rh] };
        }

        function softmax(arr) {
          const max = Math.max(...arr);
          const exps = arr.map(v => Math.exp(v - max));
          const sum = exps.reduce((a, b) => a + b, 0);
          return exps.map(v => v / sum);
        }

        function actualizarUI(rect, probs8) {
          const probs = softmax(Array.from(probs8));
          let items = [];
          let suma7 = 0;

          CLASES_8.forEach((cls, idx) => {
            if (TRADUCCION[cls]) {
              items.push({ nombre: TRADUCCION[cls], val: probs[idx] });
              suma7 += probs[idx];
            }
          });

          items = items
            .map(it => ({ nombre: it.nombre, porc: suma7 > 0 ? (it.val / suma7) * 100 : 0 }))
            .sort((a, b) => b.porc - a.porc);

          const top = items[0];
          topEmoEl.textContent = `${top.nombre} (${top.porc.toFixed(1)}%)`;

          barsEl.innerHTML = items.map(it => `
            <div class="bar-row">
              <div class="bar-label"><span>${it.nombre}</span><span>${it.porc.toFixed(1)}%</span></div>
              <div class="bar-bg"><div class="bar-fill" style="width:${it.porc.toFixed(1)}%"></div></div>
            </div>
          `).join("");

          ctxOverlay.clearRect(0, 0, overlay.width, overlay.height);
          const [rx, ry, rw, rh] = rect;
          ctxOverlay.strokeStyle = "#22c55e";
          ctxOverlay.lineWidth = 3;
          ctxOverlay.strokeRect(rx, ry, rw, rh);

          const etiqueta = `${top.nombre} ${top.porc.toFixed(1)}%`;
          ctxOverlay.font = "bold 18px system-ui";
          const txtW = ctxOverlay.measureText(etiqueta).width + 14;
          ctxOverlay.fillStyle = "#22c55e";
          ctxOverlay.fillRect(rx, Math.max(0, ry - 28), txtW, 28);
          ctxOverlay.fillStyle = "#052e16";
          ctxOverlay.fillText(etiqueta, rx + 7, Math.max(20, ry - 8));
        }

        async function bucleInferencia() {
          if (!ejecutando) return;
          if (video.readyState >= 2) {
            try {
              const tYolo = prepararTensorYolo();
              const resYolo = await yoloSession.run({ [yoloSession.inputNames[0]]: tYolo });
              const caja = detectarMejorRostro(resYolo[yoloSession.outputNames[0]]);

              if (caja) {
                const { tensor, rect } = prepararTensorRostro(...caja);
                const resEmo = await emoSession.run({ [emoSession.inputNames[0]]: tensor });
                actualizarUI(rect, resEmo[emoSession.outputNames[0]].data);
              } else {
                ctxOverlay.clearRect(0, 0, overlay.width, overlay.height);
                topEmoEl.textContent = "Buscando rostro...";
              }
            } catch (e) {
              console.error(e);
            }
          }
          requestAnimationFrame(bucleInferencia);
        }

        cargarModelos();
      </script>
    </body>
    </html>
    """
    html_final = html_webrtc_local.replace("__YOLO_B64__", yolo_b64).replace("__EMO_B64__", emo_b64)
    components.html(html_final, height=580)


def main():
    st.set_page_config(
        page_title="Reconocimiento de Expresiones Faciales",
        layout="wide"
    )

    st.title("Reconocimiento de Expresiones Faciales")
    st.caption("Detección con YOLOv8n-face y clasificación de 7 emociones con EfficientNet-B0")

    detector, clasificador, procesador = cargar_modelos()

    tab_imagen, tab_camara = st.tabs(["Analizar Imagen", "Cámara Web en Vivo"])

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

    with tab_camara:
        camaras_locales = detectar_camaras_disponibles()

        # En Render (nube): inferencia ONNX en tiempo real directo en el navegador (0 MB TURN)
        if not camaras_locales:
            renderizar_camara_onnx_tiempo_real()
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