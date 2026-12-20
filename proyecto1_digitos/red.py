"""Red neuronal hecha desde cero, solo con NumPy.

Convención en todo el archivo: cada FILA es un ejemplo y cada COLUMNA es una
neurona (o una entrada). Con XOR, X tiene forma (4, 2): 4 ejemplos, 2 entradas.
"""

import numpy as np


def sigmoide(z):
    """Aplasta cualquier número y lo deja entre 0 y 1."""
    return 1 / (1 + np.exp(-z))


def perdida(prediccion, correcto):
    """Entropía cruzada binaria: cuánto se equivoca la red, en promedio.

    Si lo correcto es 1, cuesta -ln(p). Si lo correcto es 0, cuesta -ln(1 - p).
    """
    # ln(0) es infinito, así que evitamos el 0 y el 1 exactos.
    p = np.clip(prediccion, 1e-12, 1 - 1e-12)
    return np.mean(-(correcto * np.log(p) + (1 - correcto) * np.log(1 - p)))


class RedNeuronal:
    def __init__(self, tamanos, semilla=0):
        """tamanos: neuronas por capa. [2, 4, 1] = 2 entradas, 4 ocultas, 1 salida."""
        azar = np.random.default_rng(semilla)
        self.pesos = []
        self.sesgos = []
        for entradas, neuronas in zip(tamanos[:-1], tamanos[1:]):
            # Los pesos empiezan al azar: si fueran todos iguales, todas las
            # neuronas de una capa aprenderían lo mismo.
            self.pesos.append(azar.normal(0, 1, size=(entradas, neuronas)))
            self.sesgos.append(np.zeros((1, neuronas)))

    def forward(self, X):
        """Calcula la respuesta, capa por capa.

        Guarda la salida de cada capa porque backward la necesita después.
        """
        self.salidas = [X]
        for W, b in zip(self.pesos, self.sesgos):
            z = self.salidas[-1] @ W + b  # entradas por pesos, más el sesgo
            self.salidas.append(sigmoide(z))
        return self.salidas[-1]

    def backward(self, correcto):
        """Calcula cuánto influye cada peso y cada sesgo en la pérdida.

        Hay que llamar antes a forward. Recorre la red de atrás hacia adelante.
        """
        n = len(correcto)
        grad_pesos = [None] * len(self.pesos)
        grad_sesgos = [None] * len(self.sesgos)

        # "delta" es la culpa de cada neurona en el error. En la salida, la
        # derivada de la pérdida y la de la sigmoide se simplifican en una resta.
        delta = self.salidas[-1] - correcto

        for capa in reversed(range(len(self.pesos))):
            entrada = self.salidas[capa]  # lo que recibió esta capa
            grad_pesos[capa] = entrada.T @ delta / n
            grad_sesgos[capa] = delta.mean(axis=0, keepdims=True)

            if capa > 0:
                # Repartimos la culpa hacia la capa anterior: a través de los
                # pesos, y por la derivada de la sigmoide, que es s * (1 - s).
                delta = (delta @ self.pesos[capa].T) * entrada * (1 - entrada)

        return grad_pesos, grad_sesgos

    def ajustar(self, grad_pesos, grad_sesgos, tasa):
        """Descenso de gradiente: un pasito en la dirección que baja la pérdida."""
        for capa in range(len(self.pesos)):
            self.pesos[capa] -= tasa * grad_pesos[capa]
            self.sesgos[capa] -= tasa * grad_sesgos[capa]
