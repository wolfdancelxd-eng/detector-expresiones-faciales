# Reconocimiento de Expresiones Faciales

## Descripción

Proyecto desarrollado en Python que utiliza técnicas de visión artificial e inteligencia artificial para detectar rostros y reconocer expresiones faciales mediante imágenes y cámara web.

El sistema utilizará un detector facial basado en YOLO y un modelo de red neuronal convolucional (CNN) preentrenado para clasificar las expresiones faciales.

## Objetivo general

Desarrollar un sistema capaz de detectar rostros y reconocer sus expresiones faciales utilizando técnicas de visión artificial, procesamiento de imágenes y redes neuronales convolucionales (CNN).

## Funcionalidades principales

- Detección de rostros mediante cámara web.
- Detección de rostros en fotografías.
- Procesamiento y preparación de imágenes faciales.
- Clasificación de expresiones faciales mediante una CNN preentrenada.
- Visualización de los resultados obtenidos.
- Identificación de múltiples rostros en una misma imagen, si el modelo lo permite.

## Expresiones a reconocer

- Felicidad.
- Tristeza.
- Enojo.
- Sorpresa.
- Miedo.
- Asco.
- Neutralidad.

## Tecnologías

| Tecnología | Uso |
|---|---|
| Python | Lenguaje principal |
| YOLO (Ultralytics) | Detección de rostros |
| OpenCV | Captura y procesamiento de imágenes |
| PyTorch | Ejecución del modelo de inteligencia artificial |
| CNN | Clasificación de expresiones faciales |
| Roboflow | Preparación, anotación y gestión de datasets |
| NumPy | Operaciones matriciales |
| Pillow | Manipulación de imágenes |
| Streamlit | Interfaz gráfica |

## Arquitectura del sistema

El funcionamiento del proyecto estará dividido en las siguientes etapas:

1. **Captura de imágenes:** obtención de imágenes mediante cámara web o archivos fotográficos.
2. **Detección facial:** utilización de YOLO para localizar los rostros presentes en la imagen.
3. **Procesamiento facial:** recorte, redimensionamiento y preparación de los rostros detectados.
4. **Clasificación de expresiones:** utilización de una CNN preentrenada mediante PyTorch para reconocer las expresiones faciales.
5. **Visualización:** presentación de las expresiones identificadas y sus resultados.

### Flujo de funcionamiento

```text
Cámara web / Fotografía
          |
          v
     YOLO + OpenCV
          |
          v
    Detección facial
          |
          v
  Procesamiento de imagen
          |
          v
     CNN preentrenada
          |
          v
 Clasificación de expresiones
          |
          v
       Resultados
```

## Preparación de datos

Se utilizará Roboflow como herramienta de apoyo para gestionar y preparar los datasets necesarios para la detección facial.

Los datos de entrenamiento y evaluación de expresiones faciales se organizarán de acuerdo con las clases correspondientes.

## Estructura del proyecto

```text
Reconocimiento_Expresiones/
│
├── config/
├── data/
│   ├── dataset/
│   └── processed/
│
├── docs/
├── interface/
├── models/
│   ├── pretrained/
│   └── face_emotion_model/
│
├── resultados/
│   ├── images/
│   └── reports/
│
├── src/
│   ├── camara/
│   ├── clasificador/
│   ├── detector/
│   ├── procesador/
│   └── utilidades/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Instalación

1. Clonar o descargar el proyecto.

2. Crear un entorno virtual:

```bash
python -m venv venv
```

3. Activar el entorno virtual en Windows:

```bash
venv\Scripts\activate
```

4. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

5. Instalar PyTorch en una versión compatible con el equipo y el entorno de Python.

## Ejecución

Una vez implementado el sistema, ejecutar:

```bash
python main.py
```

## Estado del proyecto

En desarrollo.

## Consideraciones

- Se utilizarán modelos preentrenados para reducir la necesidad de entrenar redes neuronales desde cero.
- YOLO estará encargado de detectar y localizar los rostros.
- La CNN estará encargada de clasificar las expresiones faciales.
- Roboflow será utilizado como herramienta de apoyo para la preparación de datasets.
- Los modelos preentrenados y datasets se gestionarán por separado para evitar subir archivos pesados innecesariamente al repositorio.
- La clasificación identifica patrones faciales asociados a expresiones, pero no determina con certeza las emociones reales de una persona.



![alt text](image.png)
