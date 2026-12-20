"""Comprueba que el transformer está bien armado, antes de entrenarlo en serio."""

import math

import torch
import torch.nn.functional as F

from modelo import Atencion, Config, MiniGPT
from texto import cargar_texto
from tokenizador import Tokenizador


def comprobar_perdida_inicial():
    """Sin entrenar debe adivinar al azar: pérdida cercana a ln(1024) = 6.93."""
    modelo = MiniGPT(Config()).eval()
    datos = torch.randint(0, 1024, (4, 129))
    _, perdida = modelo(datos[:, :-1], datos[:, 1:])
    print(f"Parámetros: {modelo.contar_parametros():,}")
    print(f"Pérdida inicial: {perdida.item():.2f} (al azar sería {math.log(1024):.2f})")
    assert abs(perdida.item() - math.log(1024)) < 0.3


def comprobar_causalidad():
    """Si cambia el token 60, lo predicho antes no se mueve y lo de después sí."""
    modelo = MiniGPT(Config()).eval()
    texto = torch.randint(0, 1024, (1, 128))
    cambiado = texto.clone()
    cambiado[0, 60] = (cambiado[0, 60] + 1) % 1024
    with torch.no_grad():
        diferencia = (modelo(texto)[0] - modelo(cambiado)[0]).abs().amax(dim=-1)[0]
    assert diferencia[:60].max() < 1e-5
    assert diferencia[60:].min() > 1e-5
    print("No ve el futuro: correcto")


def comprobar_atencion():
    """Nuestra atención debe dar lo mismo que la que trae PyTorch."""
    atencion = Atencion(Config()).eval()
    x = torch.randn(2, 50, 256)
    q, k, v = (atencion.repartir(f(x)) for f in (atencion.consulta, atencion.clave, atencion.valor))
    oficial = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    oficial = atencion.proyeccion(oficial.transpose(1, 2).reshape(2, 50, 256))
    assert torch.allclose(atencion(x), oficial, atol=1e-5)
    print("Atención igual a la de PyTorch: correcto")


def comprobar_que_aprende(pasos=150):
    """Debe poder memorizar un trozo pequeño del libro."""
    tokenizador = Tokenizador.cargar()
    inicio = "En un lugar de la Mancha"
    libro = cargar_texto()
    trozo = libro[libro.index(inicio) :][:400]
    numeros = torch.tensor([tokenizador.codificar(trozo)[:65]])
    entrada, objetivo = numeros[:, :-1], numeros[:, 1:]

    modelo = MiniGPT(Config(dropout=0))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3)
    for paso in range(pasos + 1):
        puntos, perdida = modelo(entrada, objetivo)
        if paso % 50 == 0:
            print(f"  paso {paso:3d}   pérdida = {perdida.item():.4f}")
        optimizador.zero_grad()
        perdida.backward()
        if paso == 0:
            # La culpa debe llegar a todas las piezas del modelo.
            assert all(p.grad is not None and p.grad.any() for p in modelo.parameters())
        optimizador.step()

    aciertos = (puntos.argmax(dim=-1) == objetivo).float().mean().item()
    print(f"Memoriza 64 tokens: {aciertos:.0%} de aciertos")
    assert aciertos == 1


if __name__ == "__main__":
    torch.manual_seed(0)
    comprobar_perdida_inicial()
    comprobar_causalidad()
    comprobar_atencion()
    comprobar_que_aprende()
    print("Todo correcto.")
