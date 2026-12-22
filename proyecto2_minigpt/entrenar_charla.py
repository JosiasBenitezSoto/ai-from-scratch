"""Entrena el GPT que charla. Pensado para dejarlo toda la noche.

Etapa 1: estudia cuentos y aprende español sencillo (casi todo el tiempo).
Etapa 2: parte de ese modelo y aprende a conversar (unos minutos).

Si se corta, al ejecutarlo otra vez sigue donde estaba.
"""

import ctypes
import sys

import numpy as np
import torch

from datos_charla import CARPETA_CHARLA, CARPETA_CUENTOS, DATOS, TOKENIZADOR, VOCABULARIO
from entrenar import entrenar
from modelo import Config
from tokenizador import Tokenizador

CONFIG = Config(vocabulario=VOCABULARIO, contexto=256)
LOTE = 16  # 16 trozos de 256 tokens: lo mismo que 32 de 128
PASOS_CUENTOS = 28000
PASOS_CHARLA = 1500  # más pasos porque ahora hay el doble de charlas


def cargar(nombre):
    ruta = DATOS / f"{nombre}.npy"
    if not ruta.exists():
        raise SystemExit("Faltan los datos: ejecuta antes datos_charla.py")
    return torch.from_numpy(np.load(ruta).astype(np.int64))


def evitar_suspension():
    """Pide a Windows que no suspenda el PC mientras dure este programa."""
    if sys.platform == "win32":
        CONTINUO, SISTEMA = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(CONTINUO | SISTEMA)


def main():
    evitar_suspension()
    tokenizador = Tokenizador.cargar(TOKENIZADOR) if TOKENIZADOR.exists() else None
    comunes = dict(tokenizador=tokenizador, config=CONFIG, lote=LOTE, rapido=True)

    print("=== Etapa 1 de 2: cuentos ===", flush=True)
    entrenar(
        cargar("cuentos_estudio"), cargar("cuentos_validacion"),
        carpeta=CARPETA_CUENTOS, pasos=PASOS_CUENTOS, cada=250,
        ejemplo="Un día, una niña", **comunes,
    )
    print("\n=== Etapa 2 de 2: conversaciones ===", flush=True)
    entrenar(
        cargar("charla_estudio"), cargar("charla_validacion"),
        carpeta=CARPETA_CHARLA, pasos=PASOS_CHARLA, cada=50, tasa=3e-4,
        ejemplo="— Hola\n—", partir_de=CARPETA_CUENTOS / "mejor.pt", **comunes,
    )
    print("\n¡Listo! Para hablar con él: chat.py moderno")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPausado. Ejecútalo otra vez para seguir desde el último checkpoint.")
