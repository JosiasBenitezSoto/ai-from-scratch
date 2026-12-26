"""Descarga los dos textos del traductor y los deja en el mismo formato.

- Hebreo: Westminster Leningrad Codex (dominio público), en los archivos de
  Open Scriptures: https://github.com/openscriptures/morphhb
  Traen también el análisis de cada palabra, con licencia CC BY 4.0: aquí
  solo se usa el texto.
- Español: Reina-Valera 1909 (dominio público), de https://ebible.org

Los dos quedan en data/traductor/ como archivos .tsv: una línea por versículo
con libro, capítulo, versículo y texto, separados por tabuladores.
"""

import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "traductor"
HEBREO = DATOS / "hebreo.tsv"
ESPANOL = DATOS / "rv1909.tsv"
MAPA = DATOS / "VerseMap.xml"  # diferencias de numeración, para el Paso 2

# Una versión fija del repositorio, así el texto no cambia sin que lo sepamos.
VERSION = "db6c5c9b46b8f39346f10915ddb1a70dcd429901"
WLC = f"https://raw.githubusercontent.com/openscriptures/morphhb/{VERSION}/wlc"
RV1909 = "https://ebible.org/Scriptures/spaRV1909_vpl.zip"

# Los 39 libros en el orden de las biblias en español:
# (código del hebreo, código de la Reina-Valera, nombre)
LIBROS = [
    ("Gen", "GEN", "Génesis"), ("Exod", "EXO", "Éxodo"), ("Lev", "LEV", "Levítico"),
    ("Num", "NUM", "Números"), ("Deut", "DEU", "Deuteronomio"), ("Josh", "JOS", "Josué"),
    ("Judg", "JDG", "Jueces"), ("Ruth", "RUT", "Rut"), ("1Sam", "1SA", "1 Samuel"),
    ("2Sam", "2SA", "2 Samuel"), ("1Kgs", "1KI", "1 Reyes"), ("2Kgs", "2KI", "2 Reyes"),
    ("1Chr", "1CH", "1 Crónicas"), ("2Chr", "2CH", "2 Crónicas"), ("Ezra", "EZR", "Esdras"),
    ("Neh", "NEH", "Nehemías"), ("Esth", "EST", "Ester"), ("Job", "JOB", "Job"),
    ("Ps", "PSA", "Salmos"), ("Prov", "PRO", "Proverbios"), ("Eccl", "ECC", "Eclesiastés"),
    ("Song", "SOL", "Cantares"), ("Isa", "ISA", "Isaías"), ("Jer", "JER", "Jeremías"),
    ("Lam", "LAM", "Lamentaciones"), ("Ezek", "EZE", "Ezequiel"), ("Dan", "DAN", "Daniel"),
    ("Hos", "HOS", "Oseas"), ("Joel", "JOE", "Joel"), ("Amos", "AMO", "Amós"),
    ("Obad", "OBA", "Abdías"), ("Jonah", "JON", "Jonás"), ("Mic", "MIC", "Miqueas"),
    ("Nah", "NAH", "Nahúm"), ("Hab", "HAB", "Habacuc"), ("Zeph", "ZEP", "Sofonías"),
    ("Hag", "HAG", "Hageo"), ("Zech", "ZEC", "Zacarías"), ("Mal", "MAL", "Malaquías"),
]
NOMBRES = {codigo: nombre for codigo, _, nombre in LIBROS}

OSIS = "{http://www.bibletechnologies.net/2003/OSIS/namespace}"


def bajar(url, destino):
    """Descarga un archivo si todavía no está. Lo escribe primero aparte, así
    un corte a medias no deja un archivo roto con el nombre bueno."""
    if destino.exists():
        return
    temporal = destino.with_suffix(".tmp")
    # eBible rechaza el nombre que usa Python por defecto ("Python-urllib").
    peticion = urllib.request.Request(url, headers={"User-Agent": "ia-desde-cero/1.0"})
    with urllib.request.urlopen(peticion, timeout=60) as respuesta:
        temporal.write_bytes(respuesta.read())
    temporal.replace(destino)


def descargar():
    carpeta = DATOS / "wlc"
    carpeta.mkdir(parents=True, exist_ok=True)
    for i, (codigo, _, nombre) in enumerate(LIBROS, 1):
        print(f"\rHebreo: {i} de {len(LIBROS)} libros ({nombre})        ", end="", flush=True)
        bajar(f"{WLC}/{codigo}.xml", carpeta / f"{codigo}.xml")
    print()
    bajar(f"{WLC}/VerseMap.xml", MAPA)
    print("Reina-Valera 1909...")
    bajar(RV1909, DATOS / "rv1909.zip")


def texto_del_versiculo(versiculo):
    """Une las palabras hebreas de un versículo en una sola línea.

    Dentro de <verse> hay tres clases de etiquetas:
    - <w>: una palabra. La "/" separa sus partes (וַ/יְהִי = "y" + "fue") y se quita.
    - <seg>: signos. El maqaf (־) une dos palabras sin espacio, como un guion,
      y el sof pasuq (׃) marca el final del versículo.
    - <note>: notas. La única que nos sirve es el qere ("lo que se lee"): a
      veces el texto escrito (ketiv) tiene una forma y la tradición manda
      leer otra. Las traducciones siguen el qere, así que lo usamos a él.
    """
    partes = []
    pegar = False  # True cuando lo anterior fue un maqaf

    def anadir(palabra):
        nonlocal pegar
        if partes and not pegar:
            partes.append(" ")
        partes.append(palabra)
        pegar = False

    for hijo in versiculo:
        if hijo.tag == f"{OSIS}w" and hijo.get("type") != "x-ketiv":
            anadir(hijo.text.replace("/", ""))
        elif hijo.tag == f"{OSIS}seg":
            if hijo.get("type") in ("x-maqqef", "x-sof-pasuq"):
                partes.append(hijo.text)
                pegar = hijo.get("type") == "x-maqqef"
            else:
                anadir(hijo.text)
        elif hijo.tag == f"{OSIS}note":
            for qere in hijo.iter(f"{OSIS}rdg"):
                if qere.get("type") == "x-qere":
                    for palabra in qere.iter(f"{OSIS}w"):
                        anadir(palabra.text.replace("/", ""))
    return "".join(partes)


def leer_hebreo():
    """Devuelve una lista de (libro, capítulo, versículo, texto)."""
    versiculos = []
    for codigo, _, _ in LIBROS:
        arbol = ET.parse(DATOS / "wlc" / f"{codigo}.xml")
        for versiculo in arbol.iter(f"{OSIS}verse"):
            libro, capitulo, numero = versiculo.get("osisID").split(".")
            versiculos.append((libro, int(capitulo), int(numero), texto_del_versiculo(versiculo)))
    return versiculos


def leer_espanol():
    """Lee el Antiguo Testamento del archivo VPL: "GEN 1:1 EN el principio..."."""
    de_vpl = {vpl: codigo for codigo, vpl, _ in LIBROS}
    versiculos = []
    with zipfile.ZipFile(DATOS / "rv1909.zip") as archivo:
        lineas = archivo.read("spaRV1909_vpl.txt").decode("utf-8").splitlines()
    for linea in lineas:
        libro, referencia, texto = linea.split(" ", 2)
        if libro not in de_vpl:
            continue  # Nuevo Testamento
        if not texto.strip():
            # El archivo deja 16 huecos vacíos, por ejemplo Jonás 1:17: en la
            # Reina-Valera ese texto está en otro número (Jonás 2:1).
            continue
        capitulo, numero = referencia.split(":")
        versiculos.append((de_vpl[libro], int(capitulo), int(numero), texto.strip()))
    return versiculos


def guardar(versiculos, ruta):
    with open(ruta, "w", encoding="utf-8", newline="\n") as f:
        for libro, capitulo, numero, texto in versiculos:
            assert "\t" not in texto and "\n" not in texto
            f.write(f"{libro}\t{capitulo}\t{numero}\t{texto}\n")


def cargar(ruta):
    """Lee un .tsv de los que crea este archivo."""
    versiculos = []
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            libro, capitulo, numero, texto = linea.rstrip("\n").split("\t")
            versiculos.append((libro, int(capitulo), int(numero), texto))
    return versiculos


def main():
    descargar()
    hebreo, espanol = leer_hebreo(), leer_espanol()
    guardar(hebreo, HEBREO)
    guardar(espanol, ESPANOL)

    print(f"\n{'Libro':<15}{'Hebreo':>8}{'Español':>9}")
    for codigo, _, nombre in LIBROS:
        h = sum(1 for v in hebreo if v[0] == codigo)
        e = sum(1 for v in espanol if v[0] == codigo)
        print(f"{nombre:<15}{h:>8}{e:>9}{'' if h == e else '   <- distinto'}")
    print(f"{'Total':<15}{len(hebreo):>8}{len(espanol):>9}")

    # Ejemplo: Génesis 1:1 en los dos textos
    print("\nGénesis 1:1")
    print("  " + next(v[3] for v in hebreo if v[:3] == ("Gen", 1, 1)))
    print("  " + next(v[3] for v in espanol if v[:3] == ("Gen", 1, 1)))


if __name__ == "__main__":
    main()
