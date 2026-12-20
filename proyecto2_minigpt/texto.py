"""Descarga Don Quijote de Project Gutenberg y le quita los textos legales."""

import urllib.request
from pathlib import Path

URL = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"
ARCHIVO = Path(__file__).resolve().parent.parent / "data" / "quijote.txt"


def limpiar(texto):
    """Deja solo el libro: lo que hay entre las marcas START y END."""
    texto = texto.replace("\r\n", "\n")
    _, _, resto = texto.partition("*** START OF")
    _, _, resto = resto.partition("\n")  # termina la línea de la marca
    libro, marca, _ = resto.partition("*** END OF")
    if not marca:
        raise RuntimeError("No encontré las marcas de Project Gutenberg.")
    return libro.strip() + "\n"


def cargar_texto():
    """Devuelve el libro como un solo texto. Lo descarga la primera vez."""
    if not ARCHIVO.exists():
        print("Descargando Don Quijote (unos 2 MB)...")
        with urllib.request.urlopen(URL, timeout=60) as respuesta:
            libro = limpiar(respuesta.read().decode("utf-8-sig"))
        ARCHIVO.parent.mkdir(exist_ok=True)
        ARCHIVO.write_text(libro, encoding="utf-8", newline="\n")
    return ARCHIVO.read_text(encoding="utf-8")
