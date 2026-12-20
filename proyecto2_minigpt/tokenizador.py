"""Tokenizador BPE hecho desde cero.

Convierte texto en una lista de números (tokens) y al revés. Al ejecutar este
archivo se entrena con Don Quijote y se guarda el resultado.
"""

import json
import re
import time
from collections import Counter
from pathlib import Path

from texto import cargar_texto

TAMANO_VOCABULARIO = 1024
ARCHIVO = Path(__file__).resolve().parent / "tokenizador.json"

# Corta el texto en palabras (con el espacio que llevan delante), signos y
# espacios sueltos. BPE solo une dentro de cada trozo, nunca entre dos palabras.
TROZOS = re.compile(r" ?\w+| ?[^\w\s]+|\s+")


def unir(tokens, pareja, nuevo):
    """Cambia cada aparición de la pareja por el token nuevo.

    unir([5, 7, 9, 5, 7], (5, 7), 300) devuelve [300, 9, 300]
    """
    resultado = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == pareja:
            resultado.append(nuevo)
            i += 2
        else:
            resultado.append(tokens[i])
            i += 1
    return resultado


class Tokenizador:
    def __init__(self, uniones=()):
        """uniones: lista de parejas, en el orden en que se aprendieron."""
        # Los tokens 0 a 255 son los bytes posibles, así que cualquier texto se
        # puede representar. En UTF-8 "n" ocupa un byte y "ñ" ocupa dos.
        self.vocabulario = [bytes([b]) for b in range(256)]
        self.uniones = {}  # pareja -> número del token que la reemplaza
        for pareja in uniones:
            self.agregar(tuple(pareja))

    def agregar(self, pareja):
        """Añade al vocabulario un token que es la unión de otros dos."""
        nuevo = len(self.vocabulario)
        self.uniones[pareja] = nuevo
        a, b = pareja
        self.vocabulario.append(self.vocabulario[a] + self.vocabulario[b])
        self.cache = {}  # los trozos ya convertidos dejan de valer
        return nuevo

    def entrenar(self, texto, tamano):
        """Une la pareja vecina más repetida hasta llegar al tamaño pedido."""
        # Cada trozo distinto se guarda una vez, con cuántas veces aparece.
        # Así no recorremos el libro entero en cada unión.
        frecuencias = Counter(TROZOS.findall(texto))
        trozos = [(list(t.encode("utf-8")), veces) for t, veces in frecuencias.items()]

        # Cuántas veces aparece cada pareja vecina en todo el libro.
        parejas = Counter()
        for tokens, veces in trozos:
            for pareja in zip(tokens, tokens[1:]):
                parejas[pareja] += veces

        while len(self.vocabulario) < tamano:
            mejor = max(parejas, key=parejas.get, default=None)
            if mejor is None or parejas[mejor] == 0:
                break  # ya no queda nada que unir
            apariciones = parejas[mejor]
            nuevo = self.agregar(mejor)

            for i, (tokens, veces) in enumerate(trozos):
                if mejor[0] not in tokens or mejor not in zip(tokens, tokens[1:]):
                    continue  # este trozo no cambia
                unidos = unir(tokens, mejor, nuevo)
                trozos[i] = (unidos, veces)
                # Restamos las parejas que tenía y sumamos las que tiene ahora.
                for pareja in zip(tokens, tokens[1:]):
                    parejas[pareja] -= veces
                for pareja in zip(unidos, unidos[1:]):
                    parejas[pareja] += veces

            hechas = nuevo - 255
            if hechas <= 10 or hechas % 100 == 0:
                print(
                    f"Unión {hechas:4d}: {self.mostrar(nuevo)!r} "
                    f"({apariciones} veces)",
                    flush=True,
                )

    def codificar(self, texto):
        """Texto -> lista de números."""
        numeros = []
        for trozo in TROZOS.findall(texto):
            if trozo not in self.cache:
                self.cache[trozo] = self.codificar_trozo(trozo)
            numeros.extend(self.cache[trozo])
        return numeros

    def codificar_trozo(self, trozo):
        tokens = list(trozo.encode("utf-8"))
        while len(tokens) > 1:
            # Aplicamos las uniones en el mismo orden en que se aprendieron:
            # la de número más bajo va primero.
            candidatas = [p for p in zip(tokens, tokens[1:]) if p in self.uniones]
            if not candidatas:
                break
            pareja = min(candidatas, key=self.uniones.get)
            tokens = unir(tokens, pareja, self.uniones[pareja])
        return tokens

    def decodificar(self, numeros):
        """Lista de números -> texto."""
        datos = b"".join(self.vocabulario[n] for n in numeros)
        # Si faltara media "ñ", se muestra el símbolo � en vez de fallar.
        return datos.decode("utf-8", errors="replace")

    def mostrar(self, numero):
        return self.decodificar([numero])

    def guardar(self, ruta=ARCHIVO):
        # Basta con las uniones: el vocabulario se reconstruye a partir de ellas.
        Path(ruta).write_text(json.dumps(list(self.uniones)), encoding="utf-8")

    @classmethod
    def cargar(cls, ruta=ARCHIVO):
        return cls(json.loads(Path(ruta).read_text(encoding="utf-8")))


if __name__ == "__main__":
    inicio = time.perf_counter()
    tokenizador = Tokenizador()
    tokenizador.entrenar(cargar_texto(), TAMANO_VOCABULARIO)
    tokenizador.guardar()
    print(
        f"\n{len(tokenizador.vocabulario)} tokens guardados en {ARCHIVO.name} "
        f"({time.perf_counter() - inicio:.0f} s)"
    )
