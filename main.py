import os
import sys
import subprocess


def iniciar_app():
    ruta_app = os.path.join("interface", "app.py")
    subprocess.run([sys.executable, "-m", "streamlit", "run", ruta_app])


if __name__ == "__main__":
    iniciar_app()