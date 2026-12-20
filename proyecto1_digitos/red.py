"""Red neuronal hecha desde cero, solo con NumPy.

Convención en todo el archivo: cada FILA es un ejemplo y cada COLUMNA es una
neurona (o una entrada). Con XOR, X tiene forma (4, 2): 4 ejemplos, 2 entradas.
"""

import numpy as np


def sigmoide(z):
    """Aplasta cualquier número y lo deja entre 0 y 1."""
    return 1 / (1 + np.exp(-z))


def softmax(z):
    """Convierte las puntuaciones de cada fila en probabilidades que suman 1."""
    # Restar el máximo no cambia el resultado y evita números gigantes en exp.
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def perdida(prediccion, correcto):
    """Entropía cruzada binaria: cuánto se equivoca la red, en promedio.

    Si lo correcto es 1, cuesta -ln(p). Si lo correcto es 0, cuesta -ln(1 - p).
    """
    # ln(0) es infinito, así que evitamos el 0 y el 1 exactos.
    p = np.clip(prediccion, 1e-12, 1 - 1e-12)
    return np.mean(-(correcto * np.log(p) + (1 - correcto) * np.log(1 - p)))


def perdida_softmax(prediccion, correcto):
    """Entropía cruzada: -ln(probabilidad que la red dio a la clase correcta).

    correcto tiene un 1 en la columna de la clase correcta y 0 en las demás,
    así que al multiplicar solo sobrevive esa probabilidad.
    """
    p = np.clip(prediccion, 1e-12, 1)
    return np.mean(-np.sum(correcto * np.log(p), axis=1))


class RedNeuronal:
    def __init__(self, tamanos, semilla=0, salida=sigmoide, escalar_pesos=False):
        """tamanos: neuronas por capa. [2, 4, 1] = 2 entradas, 4 ocultas, 1 salida.

        salida: función de la última capa. sigmoide para una respuesta de sí o
        no, softmax para elegir entre varias clases.
        escalar_pesos: empezar con pesos más pequeños cuantas más entradas haya.
        Con 784 entradas, la suma sería tan grande que la sigmoide se quedaría
        pegada a 0 o a 1 y casi no aprendería.
        """
        self.salida = salida
        azar = np.random.default_rng(semilla)
        self.pesos = []
        self.sesgos = []
        for entradas, neuronas in zip(tamanos[:-1], tamanos[1:]):
            # Los pesos empiezan al azar: si fueran todos iguales, todas las
            # neuronas de una capa aprenderían lo mismo.
            tamano_inicial = 1 / np.sqrt(entradas) if escalar_pesos else 1
            self.pesos.append(azar.normal(0, tamano_inicial, size=(entradas, neuronas)))
            self.sesgos.append(np.zeros((1, neuronas)))

    def forward(self, X):
        """Calcula la respuesta, capa por capa.

        Guarda la salida de cada capa porque backward la necesita después.
        """
        self.salidas = [X]
        ultima = len(self.pesos) - 1
        for capa, (W, b) in enumerate(zip(self.pesos, self.sesgos)):
            z = self.salidas[-1] @ W + b  # entradas por pesos, más el sesgo
            activacion = self.salida if capa == ultima else sigmoide
            self.salidas.append(activacion(z))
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
        # Con softmax y su pérdida ocurre exactamente lo mismo.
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

    def guardar(self, ruta):
        """Guarda todos los pesos y sesgos en un archivo .npz."""
        datos = {}
        for capa, (W, b) in enumerate(zip(self.pesos, self.sesgos)):
            datos[f"pesos{capa}"] = W
            datos[f"sesgos{capa}"] = b
        np.savez(ruta, **datos)

    def cargar(self, ruta):
        """Recupera los pesos guardados. La red debe tener los mismos tamaños."""
        with np.load(ruta) as datos:
            for capa in range(len(self.pesos)):
                W, b = datos[f"pesos{capa}"], datos[f"sesgos{capa}"]
                if W.shape != self.pesos[capa].shape:
                    raise ValueError("El archivo es de una red con otros tamaños.")
                self.pesos[capa], self.sesgos[capa] = W, b
