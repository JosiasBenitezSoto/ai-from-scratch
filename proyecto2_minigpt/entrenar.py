"""Entrena el mini GPT con Don Quijote.

Se puede parar con Ctrl+C: al volver a ejecutarlo sigue desde el último
checkpoint. Para empezar de cero hay que borrar la carpeta checkpoints/.
"""

import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from generar import generar
from modelo import Config, MiniGPT
from texto import cargar_texto
from tokenizador import Tokenizador

PASOS = 2000
LOTE = 32  # trozos de texto que mira antes de cada ajuste
CADA = 100  # cada cuántos pasos mide, guarda y enseña una muestra
TASA_MAXIMA = 1e-3
CALENTAMIENTO = 100  # pasos en que la tasa sube poco a poco
CARPETA = Path(__file__).resolve().parent.parent / "checkpoints"


def tasa_en(paso, pasos):
    """Sube al principio y luego baja suavemente: pasitos finos al final."""
    if paso < CALENTAMIENTO:
        return TASA_MAXIMA * (paso + 1) / CALENTAMIENTO
    avance = (paso - CALENTAMIENTO) / max(1, pasos - CALENTAMIENTO)
    return TASA_MAXIMA * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * avance)))


def recortar(numeros, inicios, contexto):
    """Saca trozos del libro. El objetivo es el mismo texto corrido un lugar."""
    entrada = torch.stack([numeros[i : i + contexto] for i in inicios])
    objetivo = torch.stack([numeros[i + 1 : i + contexto + 1] for i in inicios])
    return entrada, objetivo


@torch.no_grad()
def medir(modelo, numeros, lotes=10):
    """Pérdida en la parte del libro que no estudia. Usa siempre los mismos trozos."""
    modelo.eval()
    contexto = modelo.config.contexto
    inicios = torch.linspace(0, len(numeros) - contexto - 1, lotes * LOTE).long()
    total = sum(
        modelo(*recortar(numeros, grupo, contexto))[1].item()
        for grupo in inicios.split(LOTE)
    )
    modelo.train()
    return total / lotes


def guardar(ruta, contenido):
    """Escribe en un archivo temporal y lo cambia de nombre al terminar.

    Si se corta la luz a mitad, el checkpoint anterior sigue intacto.
    """
    ruta.parent.mkdir(exist_ok=True)
    temporal = ruta.with_suffix(".tmp")
    torch.save(contenido, temporal)
    os.replace(temporal, ruta)


def entrenar(pasos=PASOS, cada=CADA, carpeta=CARPETA):
    tokenizador = Tokenizador.cargar()
    numeros = torch.tensor(tokenizador.codificar(cargar_texto()))
    corte = int(len(numeros) * 0.9)
    estudio, validacion = numeros[:corte], numeros[corte:]

    torch.manual_seed(0)
    modelo = MiniGPT(Config())
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=TASA_MAXIMA, weight_decay=0.1)
    contexto = modelo.config.contexto
    paso, mejor = 0, float("inf")

    ultimo = carpeta / "ultimo.pt"
    if ultimo.exists():
        estado = torch.load(ultimo)
        modelo.load_state_dict(estado["modelo"])
        optimizador.load_state_dict(estado["optimizador"])
        torch.set_rng_state(estado["azar"])  # para seguir con el mismo azar
        paso, mejor = estado["paso"], estado["mejor"]
        print(f"Reanudando desde el paso {paso}", flush=True)

    inicio, perdidas = time.perf_counter(), []
    while paso < pasos:
        for grupo in optimizador.param_groups:
            grupo["lr"] = tasa_en(paso, pasos)

        # El ciclo de siempre: forward, pérdida, backpropagation y ajuste.
        inicios = torch.randint(0, len(estudio) - contexto, (LOTE,))
        _, perdida = modelo(*recortar(estudio, inicios, contexto))
        optimizador.zero_grad()
        perdida.backward()
        # Si un gradiente sale enorme, se encoge para no dar un salto brusco.
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizador.step()
        perdidas.append(perdida.item())
        paso += 1

        if paso % cada == 0 or paso == pasos:
            azar = torch.get_rng_state()  # la muestra no debe alterar el azar
            nota = medir(modelo, validacion)
            if nota < mejor:
                mejor = nota
                guardar(
                    carpeta / "mejor.pt",
                    {"modelo": modelo.state_dict(), "config": asdict(modelo.config), "paso": paso},
                )
            guardar(
                ultimo,
                {
                    "modelo": modelo.state_dict(),
                    "optimizador": optimizador.state_dict(),
                    "azar": azar,
                    "paso": paso,
                    "mejor": mejor,
                },
            )
            ritmo = (time.perf_counter() - inicio) / len(perdidas)
            print(
                f"\nPaso {paso}/{pasos}   estudio = {sum(perdidas) / len(perdidas):.3f}   "
                f"validación = {nota:.3f}   faltan {ritmo * (pasos - paso) / 60:.0f} min"
            )
            muestra = generar(modelo, tokenizador.codificar("Don Quijote"), 40)
            print("  " + " ".join(tokenizador.decodificar(muestra).split()), flush=True)
            torch.set_rng_state(azar)
            inicio, perdidas = time.perf_counter(), []

    print(f"\nTerminado. Mejor pérdida de validación: {mejor:.3f}")
    return modelo


if __name__ == "__main__":
    try:
        entrenar()
    except KeyboardInterrupt:
        print("\nPausado. Ejecútalo otra vez para seguir desde el último checkpoint.")
