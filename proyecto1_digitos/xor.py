"""Entrena la red para que aprenda XOR."""

import numpy as np

from red import RedNeuronal, perdida

# Los cuatro casos posibles y sus respuestas correctas.
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
Y = np.array([[0], [1], [1], [0]], dtype=float)

VUELTAS = 5000
TASA = 1.0  # tamaño del pasito en cada ajuste


def entrenar():
    red = RedNeuronal([2, 4, 1])
    for vuelta in range(VUELTAS + 1):
        prediccion = red.forward(X)
        if vuelta % 500 == 0:
            print(f"Vuelta {vuelta:5d}   pérdida = {perdida(prediccion, Y):.4f}")
        grad_pesos, grad_sesgos = red.backward(Y)
        red.ajustar(grad_pesos, grad_sesgos, TASA)
    return red


if __name__ == "__main__":
    red = entrenar()

    print("\n A  B   correcto   respuesta de la red")
    predicciones = red.forward(X)
    for (a, b), correcto, p in zip(X, Y[:, 0], predicciones[:, 0]):
        print(f" {a:.0f}  {b:.0f}      {correcto:.0f}          {p:.4f}")

    # Claro = menos de 0.1 cuando es 0, y más de 0.9 cuando es 1.
    aprendido = np.all(np.abs(predicciones - Y) < 0.1)
    print("\n¡XOR aprendido!" if aprendido else "\nTodavía no lo aprendió.")
