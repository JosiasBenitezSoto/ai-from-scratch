"""Comprueba que backward calcula bien los gradientes.

Método independiente: mover un solo peso un poquito hacia arriba y hacia abajo,
y medir directamente cuánto cambia la pérdida. Es lento, pero difícil de
equivocar. Si coincide con backward, las matemáticas están bien.
"""

import sys

import numpy as np

from red import RedNeuronal, perdida, perdida_softmax, sigmoide, softmax
from xor import X, Y

PASITO = 1e-5


def gradiente_numerico(red, parametros, entradas, correcto, medir):
    """Mide el gradiente de cada número de una matriz de pesos o sesgos."""
    gradiente = np.zeros_like(parametros)
    for i in np.ndindex(parametros.shape):
        original = parametros[i]
        parametros[i] = original + PASITO
        arriba = medir(red.forward(entradas), correcto)
        parametros[i] = original - PASITO
        abajo = medir(red.forward(entradas), correcto)
        parametros[i] = original  # lo dejamos como estaba
        gradiente[i] = (arriba - abajo) / (2 * PASITO)
    return gradiente


if __name__ == "__main__":
    # Un problema pequeño e inventado para softmax: 8 ejemplos, 6 entradas y
    # 4 clases. np.eye(4) tiene una fila por clase, con un 1 en su columna.
    azar = np.random.default_rng(0)
    X_clases = azar.random((8, 6))
    Y_clases = np.eye(4)[azar.integers(0, 4, size=8)]

    # Cada caso: tamaños, función de salida, pérdida, entradas y respuestas.
    casos = [
        ([2, 4, 1], sigmoide, perdida, X, Y),
        ([2, 5, 3, 1], sigmoide, perdida, X, Y),
        ([6, 5, 4], softmax, perdida_softmax, X_clases, Y_clases),
        ([6, 5, 3, 4], softmax, perdida_softmax, X_clases, Y_clases),
    ]

    peor = 0.0
    for tamanos, salida, medir, entradas, correcto in casos:
        for semilla in range(3):
            red = RedNeuronal(tamanos, semilla, salida)
            red.forward(entradas)
            grad_pesos, grad_sesgos = red.backward(correcto)
            for parametros, calculado in zip(
                red.pesos + red.sesgos, grad_pesos + grad_sesgos
            ):
                medido = gradiente_numerico(red, parametros, entradas, correcto, medir)
                peor = max(peor, np.abs(medido - calculado).max())

    print(f"Mayor diferencia entre backward y la medición: {peor:.2e}")
    if peor < 1e-7:
        print("Los gradientes coinciden.")
    else:
        print("ERROR: los gradientes NO coinciden.")
        sys.exit(1)
