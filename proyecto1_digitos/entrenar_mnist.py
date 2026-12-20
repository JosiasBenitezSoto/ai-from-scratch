"""Entrena la red para reconocer dígitos.

Con --estimar solo mide unos pocos lotes y calcula cuánto tardará el resto.
"""

import sys
import time
from pathlib import Path

import numpy as np

from datos import cargar_mnist
from dibujo import crear_unos
from red import RedNeuronal, perdida_softmax, softmax

TAMANOS = [784, 128, 10]
EPOCAS = 10  # una época = ver todas las imágenes de entrenamiento una vez
LOTE = 64  # imágenes que mira antes de cada ajuste
TASA = 0.5
UNOS_EXTRA = 3000  # unos con rayita y base, que casi no hay en MNIST
ARCHIVO_PESOS = Path(__file__).resolve().parent / "pesos_mnist.npz"


def crear_red():
    return RedNeuronal(TAMANOS, salida=softmax, escalar_pesos=True)


def precision(red, X, digitos):
    """Fracción de aciertos: la respuesta es el dígito con mayor probabilidad."""
    return np.mean(red.forward(X).argmax(axis=1) == digitos)


def entrenar_lote(red, X, digitos):
    """Un ciclo completo con un lote: forward, pérdida, backward y ajuste."""
    Y = np.eye(10)[digitos]  # el 3 se convierte en [0,0,0,1,0,0,0,0,0,0]
    prediccion = red.forward(X)
    red.ajustar(*red.backward(Y), TASA)
    return perdida_softmax(prediccion, Y)


def estimar(X, digitos, lotes=200):
    """Mide unos pocos lotes con una red de usar y tirar."""
    red = crear_red()
    inicio = time.perf_counter()
    for i in range(lotes):
        entrenar_lote(red, X[i * LOTE : (i + 1) * LOTE], digitos[i * LOTE : (i + 1) * LOTE])
    por_lote = (time.perf_counter() - inicio) / lotes
    total = por_lote * EPOCAS * np.ceil(len(X) / LOTE)
    print(f"{por_lote * 1000:.2f} ms por lote -> unos {total:.0f} s para {EPOCAS} épocas")


def entrenar(X, digitos, X_val, digitos_val):
    red = crear_red()
    azar = np.random.default_rng(0)
    for epoca in range(1, EPOCAS + 1):
        inicio = time.perf_counter()
        orden = azar.permutation(len(X))  # barajar en cada época
        perdidas = []
        for i in range(0, len(X), LOTE):
            lote = orden[i : i + LOTE]
            perdidas.append(entrenar_lote(red, X[lote], digitos[lote]))
        print(
            f"Época {epoca:2d}   pérdida = {np.mean(perdidas):.4f}   "
            f"validación = {precision(red, X_val, digitos_val):.2%}   "
            f"({time.perf_counter() - inicio:.1f} s)",
            flush=True,
        )
    return red


if __name__ == "__main__":
    (X, digitos), (X_val, digitos_val), (X_prueba, digitos_prueba) = cargar_mnist()

    if "--estimar" in sys.argv:
        estimar(X, digitos)
        sys.exit()

    X = np.concatenate([X, crear_unos(UNOS_EXTRA, semilla=1)])
    digitos = np.concatenate([digitos, np.ones(UNOS_EXTRA, dtype=digitos.dtype)])

    red = entrenar(X, digitos, X_val, digitos_val)
    red.guardar(ARCHIVO_PESOS)
    print(f"\nPesos guardados en {ARCHIVO_PESOS.name}")
    print(f"Precisión en las 10.000 de prueba: {precision(red, X_prueba, digitos_prueba):.2%}")
    # Con otra semilla salen unos distintos a los que estudió.
    nuevos = crear_unos(1000, semilla=2)
    print(f"Precisión en 1.000 unos nuevos dibujados: {precision(red, nuevos, 1):.2%}")
