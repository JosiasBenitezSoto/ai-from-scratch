"""Comprueba que pasar a números y volver a texto no cambia nada."""

import sys

from texto import cargar_texto
from tokenizador import Tokenizador

PRUEBAS = [
    "",
    "El niño comió piñas: ¿qué más quería?",
    "  espacios   dobles \n\n\tsaltos y tabulaciones  ",
    "ÁÉÍÓÚ Ü ñ Ñ « » — … ¡!",
    "Cosas que no están en el libro: 😀 日本語 x_1 @#",
]

if __name__ == "__main__":
    tokenizador = Tokenizador.cargar()
    libro = cargar_texto()

    for texto in PRUEBAS + [libro]:
        if tokenizador.decodificar(tokenizador.codificar(texto)) != texto:
            print(f"ERROR: no coincide {texto[:60]!r}")
            sys.exit(1)

    numeros = tokenizador.codificar(libro)
    print(f"Ida y vuelta exacta en {len(PRUEBAS)} pruebas y en el libro entero.")
    print(f"El libro: {len(libro):,} caracteres -> {len(numeros):,} tokens")
    print(f"Media: {len(libro) / len(numeros):.2f} caracteres por token")
