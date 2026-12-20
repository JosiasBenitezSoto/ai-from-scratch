"""Genera texto con el mini GPT, un token cada vez."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def generar(modelo, numeros, cantidad, temperatura=0.8):
    """Continúa una lista de tokens y devuelve la lista completa.

    temperatura: con valores bajos elige casi siempre lo más probable; con
    valores altos se arriesga más.
    """
    entrenando = modelo.training
    modelo.eval()  # apaga el dropout mientras escribe
    numeros = list(numeros)
    for _ in range(cantidad):
        # Solo puede mirar los últimos 128 tokens.
        entrada = torch.tensor([numeros[-modelo.config.contexto :]])
        puntos, _ = modelo(entrada)
        # Nos interesa la última posición: lo que viene después del texto.
        probabilidades = F.softmax(puntos[0, -1] / temperatura, dim=-1)
        numeros.append(torch.multinomial(probabilidades, 1).item())
    modelo.train(entrenando)
    return numeros
