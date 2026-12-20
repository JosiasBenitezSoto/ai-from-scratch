"""Descarga y prepara MNIST: 70.000 dígitos escritos a mano de 28 x 28 píxeles."""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
# Huella del archivo: si no coincide, la descarga está dañada o fue alterada.
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
ARCHIVO = Path(__file__).resolve().parent.parent / "data" / "mnist.npz"

N_VALIDACION = 5000


def descargar():
    """Descarga MNIST solo si todavía no está en data/."""
    if ARCHIVO.exists():
        return
    print("Descargando MNIST (unos 11 MB)...")
    with urllib.request.urlopen(URL, timeout=60) as respuesta:
        contenido = respuesta.read()
    if hashlib.sha256(contenido).hexdigest() != SHA256:
        raise RuntimeError("La huella de mnist.npz no coincide; no se guardó.")
    ARCHIVO.parent.mkdir(exist_ok=True)
    ARCHIVO.write_bytes(contenido)


def preparar(imagenes):
    """Cada imagen de 28 x 28 pasa a ser una fila de 784 números entre 0 y 1."""
    return imagenes.reshape(len(imagenes), 784) / 255


def cargar_mnist():
    """Devuelve tres parejas (imágenes, dígitos): entrenamiento, validación, prueba."""
    descargar()
    with np.load(ARCHIVO) as datos:
        X, d = preparar(datos["x_train"]), datos["y_train"]
        X_prueba, d_prueba = preparar(datos["x_test"]), datos["y_test"]

    # Las últimas 5.000 se apartan para medir el progreso sin tocar la prueba.
    corte = len(X) - N_VALIDACION
    return (X[:corte], d[:corte]), (X[corte:], d[corte:]), (X_prueba, d_prueba)
