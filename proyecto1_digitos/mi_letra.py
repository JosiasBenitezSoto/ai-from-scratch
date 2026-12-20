"""Guarda tus dibujos corregidos y ajusta la red para que aprenda tu letra.

Todo queda en data/, fuera de GitHub. La red general (pesos_mnist.npz) no se
toca: cada aprendizaje parte de ella y guarda el resultado en otro archivo.
"""

import numpy as np
import pygame

from datos import ARCHIVO, cargar_mnist
from dibujo import preparar_dibujo
from entrenar_mnist import ARCHIVO_PESOS, LOTE, crear_red, precision

EJEMPLOS = ARCHIVO.parent / "mi_letra.npz"
PESOS_MI_LETRA = ARCHIVO.parent / "pesos_mi_letra.npz"

TUYAS_POR_LOTE = 16  # de cada 64 imágenes, 16 son tuyas y 48 de MNIST
LOTES = 800
TASA = 0.2  # pasitos más cortos que al entrenar de cero: solo es un retoque


def cargar_ejemplos():
    """Devuelve tus dibujos (una fila de 784 por cada uno) y sus dígitos."""
    if not EJEMPLOS.exists():
        return np.empty((0, 784)), np.empty(0, dtype=int)
    with np.load(EJEMPLOS) as datos:
        return datos["imagenes"], datos["digitos"]


def guardar_ejemplos(imagenes, digitos):
    EJEMPLOS.parent.mkdir(exist_ok=True)
    np.savez_compressed(EJEMPLOS, imagenes=imagenes, digitos=digitos)


def variar(imagen, azar):
    """Crea una versión un poco girada y estirada de un dibujo.

    Nadie escribe dos veces igual: con variaciones, la red aprende la forma y
    no la copia exacta.
    """
    grises = (imagen.reshape(28, 28).T * 255).astype(np.uint8)
    dibujo = pygame.surfarray.make_surface(np.stack([grises] * 3, axis=2))
    # Se amplía antes de girar para que el borde no quede dentado.
    tamano = (round(112 * azar.uniform(0.85, 1.15)), round(112 * azar.uniform(0.85, 1.15)))
    dibujo = pygame.transform.smoothscale(dibujo, tamano)
    return preparar_dibujo(pygame.transform.rotate(dibujo, azar.uniform(-12, 12)))[0]


def aprender(avisar=lambda avance: None):
    """Ajusta la red general con tus ejemplos. Devuelve la red y sus notas.

    avisar recibe el avance, de 0 a 1, para que la ventana lo muestre.
    """
    imagenes, digitos = cargar_ejemplos()
    (X, d), (X_val, d_val), _ = cargar_mnist()
    azar = np.random.default_rng(0)

    # El mismo número de variaciones para cada dígito que hayas enseñado. Si
    # enseñas diez 4 y un 7, la red no debe acabar viendo cuatros en todo.
    ensenados = np.unique(digitos)
    d_tuyos = np.repeat(ensenados, 600 // len(ensenados))
    X_tuyos = np.array(
        [variar(imagenes[azar.choice(np.flatnonzero(digitos == n))], azar) for n in d_tuyos]
    )

    red = crear_red()
    red.cargar(ARCHIVO_PESOS)
    antes = precision(red, X_val, d_val)

    for i in range(LOTES):
        # Se mezcla MNIST en cada lote: si solo viera tu letra, olvidaría el resto.
        a = azar.integers(0, len(X), LOTE - TUYAS_POR_LOTE)
        b = azar.integers(0, len(X_tuyos), TUYAS_POR_LOTE)
        entrada = np.concatenate([X[a], X_tuyos[b]])
        correcto = np.eye(10)[np.concatenate([d[a], d_tuyos[b]])]
        red.forward(entrada)
        red.ajustar(*red.backward(correcto), TASA)
        if i % 20 == 0:
            avisar(i / LOTES)

    red.guardar(PESOS_MI_LETRA)
    aciertos = int((red.forward(imagenes).argmax(axis=1) == digitos).sum())
    return red, {
        "antes": antes,
        "ahora": precision(red, X_val, d_val),
        "aciertos": aciertos,
        "total": len(digitos),
    }
