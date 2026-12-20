"""Genera texto con el mini GPT, un token cada vez."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def elegir_siguiente(modelo, numeros, temperatura, mejores):
    """Elige al azar el próximo token, según las probabilidades del modelo."""
    # Solo puede mirar los últimos 128 tokens.
    entrada = torch.tensor([numeros[-modelo.config.contexto :]])
    puntos, _ = modelo(entrada)
    # Nos interesa la última posición: lo que viene después del texto.
    puntos = puntos[0, -1] / temperatura
    if mejores is not None:
        # Descarta todo lo que no esté entre los más probables: con -infinito,
        # softmax les da 0 %. Es el mismo truco que impide ver el futuro.
        minimo = puntos.topk(mejores).values[-1]
        puntos = puntos.masked_fill(puntos < minimo, float("-inf"))
    return torch.multinomial(F.softmax(puntos, dim=-1), 1).item()


def generar_tokens(modelo, numeros, cantidad, temperatura=0.8, mejores=None):
    """Va entregando tokens nuevos, uno a uno, para mostrarlos según salen.

    temperatura: con valores bajos elige casi siempre lo más probable; con
    valores altos se arriesga más.
    mejores: si se indica, solo elige entre esa cantidad de tokens.
    """
    entrenando = modelo.training
    modelo.eval()  # apaga el dropout mientras escribe
    numeros = list(numeros)
    try:
        for _ in range(cantidad):
            numeros.append(elegir_siguiente(modelo, numeros, temperatura, mejores))
            yield numeros[-1]
    finally:
        modelo.train(entrenando)


def generar(modelo, numeros, cantidad, temperatura=0.8, mejores=None):
    """Continúa una lista de tokens y devuelve la lista completa."""
    return list(numeros) + list(
        generar_tokens(modelo, numeros, cantidad, temperatura, mejores)
    )
