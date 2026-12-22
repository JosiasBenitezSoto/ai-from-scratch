"""Descarga y prepara los textos para que el GPT aprenda a charlar.

Primero estudia cuentos sencillos, para aprender español actual, y después
conversaciones. Fuentes, las dos con licencia libre:
- Cuentos: robrenaud/multilingual_tinystories (Apache 2.0), hechos con IA.
- Diálogos: "Everyday English Conversations", de Lin Says (CC BY 4.0), en su
  traducción al español: https://huggingface.co/datasets/lin-says/everyday-english-conversations
"""

import csv
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from charlas_propias import crear_charlas, crear_charlas_de_sumas
from tokenizador import Tokenizador

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "charla"
TOKENIZADOR = DATOS / "tokenizador.json"
CARPETA_CUENTOS = RAIZ / "checkpoints" / "cuentos"
CARPETA_CHARLA = RAIZ / "checkpoints" / "charla"

VOCABULARIO = 2048
FIN = 0  # token que marca el final de un cuento o de una charla
CHARLAS_PROPIAS = 6000
CHARLAS_DE_SUMAS = 12000

HF = "https://huggingface.co/datasets"
CUENTOS = f"{HF}/robrenaud/multilingual_tinystories/resolve/785db5c10f23ba13893cbe692943d656170dadb8"
DIALOGOS = f"{HF}/lin-says/everyday-english-conversations/resolve/d29cf035e3ac004d3c31b842a8bebd8d959dcf63"

# nombre: (dirección, tamaño en bytes, huella SHA-256 si la fuente la publica)
ARCHIVOS = {
    "cuentos_1.json": (
        f"{CUENTOS}/stories_01.json", 146245557,
        "b000cb68705c659a8b1730b51ff8bb88b1b502198e8bf124d8f25f0214a87b60"),
    "cuentos_2.json": (
        f"{CUENTOS}/stories_02.json", 146251062,
        "2c9fe12578cf9757dbbada0aeb61c015d8cf217f78b4426fd501ad6844645975"),
    "dialogos.csv": (f"{DIALOGOS}/data/lines.csv", 6483864, None),
}


def descargar():
    """Baja los archivos que falten y comprueba que llegaron enteros."""
    DATOS.mkdir(parents=True, exist_ok=True)
    for nombre, (url, tamano, huella) in ARCHIVOS.items():
        destino = DATOS / nombre
        if destino.exists():
            continue
        temporal = destino.with_suffix(".tmp")
        suma, recibido = hashlib.sha256(), 0
        with urllib.request.urlopen(url, timeout=60) as respuesta, open(temporal, "wb") as f:
            while bloque := respuesta.read(1 << 20):
                f.write(bloque)
                suma.update(bloque)
                recibido += len(bloque)
                print(f"\r{nombre}: {recibido / 1e6:.0f} de {tamano / 1e6:.0f} MB", end="", flush=True)
        print()
        if recibido != tamano or (huella and suma.hexdigest() != huella):
            temporal.unlink()
            raise SystemExit(f"{nombre} llegó dañado. Ejecuta el comando otra vez.")
        os.replace(temporal, destino)


def leer_cuentos():
    cuentos = []
    for nombre in ("cuentos_1.json", "cuentos_2.json"):
        with open(DATOS / nombre, encoding="utf-8") as f:
            cuentos += [(fila.get("story") or "").strip() for fila in json.load(f)]
    # dict.fromkeys quita los repetidos sin cambiar el orden.
    return [c for c in dict.fromkeys(cuentos) if len(c) > 100]


def leer_dialogos():
    """Agrupa las frases de cada escena, en orden."""
    escenas = {}
    with open(DATOS / "dialogos.csv", encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            escenas.setdefault(fila["scene_id"], []).append((int(fila["n"]), fila["es"].strip()))
    return [[texto for _, texto in sorted(escenas[e])] for e in sorted(escenas)]


def formato(charla):
    """Cada frase en su línea y con una raya delante, como en chat.py."""
    return "".join(f"— {frase}\n" for frase in charla)


def codificar_todo(tokenizador, textos):
    """Une todos los textos en una sola lista, con FIN después de cada uno."""
    partes = []
    for i, texto in enumerate(textos):
        partes.append(np.array(tokenizador.codificar(texto) + [FIN], dtype=np.uint16))
        if i % 20000 == 0 and len(textos) > 20000:
            print(f"\rConvirtiendo a tokens: {i / len(textos):.0%}", end="", flush=True)
    print()
    return np.concatenate(partes)


def preparar():
    """Prepara todo lo que falte. Las charlas se rehacen siempre.

    El tokenizador y los cuentos solo se crean la primera vez: si cambiaran,
    el modelo de cuentos ya entrenado dejaría de servir, porque cada número
    de token pasaría a significar otra cosa.
    """
    descargar()
    cuentos, dialogos = leer_cuentos(), leer_dialogos()
    propias = [formato(c) for c in crear_charlas(CHARLAS_PROPIAS)]
    sumas = [formato(c) for c in crear_charlas_de_sumas(CHARLAS_DE_SUMAS)]

    # Se aparta una parte que no estudia, para medir si aprende de verdad. Las
    # escenas van por orden alfabético, así las versiones de una misma escena
    # (fácil, media y difícil) caen casi siempre del mismo lado.
    dialogos = [formato(d) for d in dialogos]
    corte_d, corte_c = int(len(dialogos) * 0.9), int(len(cuentos) * 0.99)
    print(f"{len(cuentos):,} cuentos, {len(dialogos):,} diálogos, {len(propias):,} charlas propias"
          f" y {len(sumas):,} charlas de sumas")

    if TOKENIZADOR.exists():
        print("Uso el tokenizador que ya existe.")
        tokenizador = Tokenizador.cargar(TOKENIZADOR)
    else:
        print("Entrenando el tokenizador nuevo...")
        tokenizador = Tokenizador()
        tokenizador.entrenar("\n".join(cuentos[:6000] + dialogos[:corte_d] + propias[:500]), VOCABULARIO)
        tokenizador.guardar(TOKENIZADOR)

    if not (DATOS / "cuentos_estudio.npy").exists():
        np.save(DATOS / "cuentos_estudio.npy", codificar_todo(tokenizador, cuentos[:corte_c]))
        np.save(DATOS / "cuentos_validacion.npy", codificar_todo(tokenizador, cuentos[corte_c:]))
    # En la segunda etapa se mezclan algunos cuentos para que no los olvide.
    charla = dialogos[:corte_d] * 2 + propias + sumas + cuentos[:600]
    orden = np.random.default_rng(0).permutation(len(charla))
    np.save(DATOS / "charla_estudio.npy", codificar_todo(tokenizador, [charla[i] for i in orden]))
    np.save(DATOS / "charla_validacion.npy", codificar_todo(tokenizador, dialogos[corte_d:]))

    for nombre in ("cuentos_estudio", "cuentos_validacion", "charla_estudio", "charla_validacion"):
        print(f"  {nombre}: {len(np.load(DATOS / f'{nombre}.npy')):,} tokens")
    print("Todo listo para entrenar.")


if __name__ == "__main__":
    preparar()
