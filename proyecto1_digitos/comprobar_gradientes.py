"""Comprueba que backward calcula bien los gradientes.

Método independiente: mover un solo peso un poquito hacia arriba y hacia abajo,
y medir directamente cuánto cambia la pérdida. Es lento, pero difícil de
equivocar. Si coincide con backward, las matemáticas están bien.
"""

import sys

import numpy as np

from red import RedNeuronal, perdida
from xor import X, Y

PASITO = 1e-5


def gradiente_numerico(red, parametros):
    """Mide el gradiente de cada número de una matriz de pesos o sesgos."""
    gradiente = np.zeros_like(parametros)
    for i in np.ndindex(parametros.shape):
        original = parametros[i]
        parametros[i] = original + PASITO
        arriba = perdida(red.forward(X), Y)
        parametros[i] = original - PASITO
        abajo = perdida(red.forward(X), Y)
        parametros[i] = original  # lo dejamos como estaba
        gradiente[i] = (arriba - abajo) / (2 * PASITO)
    return gradiente


if __name__ == "__main__":
    peor = 0.0
    # También probamos una red con dos capas ocultas, no solo la de XOR.
    for tamanos in ([2, 4, 1], [2, 5, 3, 1]):
        for semilla in range(3):
            red = RedNeuronal(tamanos, semilla)
            red.forward(X)
            grad_pesos, grad_sesgos = red.backward(Y)
            for parametros, calculado in zip(
                red.pesos + red.sesgos, grad_pesos + grad_sesgos
            ):
                medido = gradiente_numerico(red, parametros)
                peor = max(peor, np.abs(medido - calculado).max())

    print(f"Mayor diferencia entre backward y la medición: {peor:.2e}")
    if peor < 1e-7:
        print("Los gradientes coinciden.")
    else:
        print("ERROR: los gradientes NO coinciden.")
        sys.exit(1)
