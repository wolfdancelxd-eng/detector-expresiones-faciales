FROM python:3.11-slim
# Evitar archivos .pyc y permitir logs inmediatos en Render
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dependencias mínimas del sistema para OpenCV en Linux
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instalar dependencias primero para aprovechar la caché de Docker
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar todo el proyecto (incluyendo models/pretrained/yolov8n-face.pt)
COPY . .

# Render asigna dinámicamente la variable $PORT
CMD ["sh", "-c", "streamlit run interface/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]