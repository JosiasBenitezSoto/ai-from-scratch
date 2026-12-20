"""Mini GPT: un transformer que adivina el siguiente token.

Nombres de las formas en los comentarios:
  B = textos del lote, T = tokens de cada texto, C = números por token (256)
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocabulario: int = 1024  # tokens distintos que conoce
    contexto: int = 128  # cuántos tokens puede mirar hacia atrás
    capas: int = 4
    cabezas: int = 4
    embedding: int = 256  # números que describen cada token
    dropout: float = 0.1  # parte que se apaga al azar al entrenar


class Atencion(nn.Module):
    """Cada token mira a los anteriores y mezcla la información que le interesa."""

    def __init__(self, config):
        super().__init__()
        assert config.embedding % config.cabezas == 0
        self.cabezas = config.cabezas
        # De cada token salen tres versiones:
        self.consulta = nn.Linear(config.embedding, config.embedding)  # qué busco
        self.clave = nn.Linear(config.embedding, config.embedding)  # qué ofrezco
        self.valor = nn.Linear(config.embedding, config.embedding)  # qué entrego
        self.proyeccion = nn.Linear(config.embedding, config.embedding)
        self.dropout = nn.Dropout(config.dropout)

        # Triángulo de unos: la fila i tiene 1 en las columnas que puede mirar.
        # Con 3 tokens: [1,0,0], [1,1,0], [1,1,1]
        triangulo = torch.tril(torch.ones(config.contexto, config.contexto))
        self.register_buffer("permitido", triangulo.bool(), persistent=False)

    def repartir(self, x):
        """Divide los C números entre las cabezas: (B, T, C) -> (B, cabezas, T, C/cabezas)."""
        B, T, C = x.shape
        return x.view(B, T, self.cabezas, C // self.cabezas).transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape
        q = self.repartir(self.consulta(x))
        k = self.repartir(self.clave(x))
        v = self.repartir(self.valor(x))

        # 1. Puntuación de cada pareja de tokens: consulta de uno por clave del
        #    otro. Se divide para que los números no crezcan con el tamaño.
        puntos = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])  # (B, cabezas, T, T)
        # 2. Prohibido mirar al futuro: -infinito se vuelve 0 % con softmax.
        puntos = puntos.masked_fill(~self.permitido[:T, :T], float("-inf"))
        # 3. Porcentajes de atención: cada fila suma 1.
        pesos = F.softmax(puntos, dim=-1)
        # 4. Mezcla de los valores según esos porcentajes.
        mezcla = self.dropout(pesos) @ v

        # Volvemos a juntar lo que encontró cada cabeza.
        mezcla = mezcla.transpose(1, 2).reshape(B, T, C)
        return self.dropout(self.proyeccion(mezcla))


class RedInterna(nn.Module):
    """Red de una capa oculta, como la de XOR, que procesa cada token por separado."""

    def __init__(self, config):
        super().__init__()
        self.capas = nn.Sequential(
            nn.Linear(config.embedding, 4 * config.embedding),
            nn.GELU(),  # hace el papel de la sigmoide, pero aprende mejor
            nn.Linear(4 * config.embedding, config.embedding),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.capas(x)


class Bloque(nn.Module):
    """Atención (los tokens se comunican) y luego red interna (cada uno piensa)."""

    def __init__(self, config):
        super().__init__()
        self.norma1 = nn.LayerNorm(config.embedding)
        self.atencion = Atencion(config)
        self.norma2 = nn.LayerNorm(config.embedding)
        self.red = RedInterna(config)

    def forward(self, x):
        # "x +" conserva lo que ya se sabía y le suma lo nuevo. Además deja un
        # camino directo para que la culpa llegue a las primeras capas.
        x = x + self.atencion(self.norma1(x))
        x = x + self.red(self.norma2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tokens = nn.Embedding(config.vocabulario, config.embedding)
        self.posiciones = nn.Embedding(config.contexto, config.embedding)
        self.dropout = nn.Dropout(config.dropout)
        self.bloques = nn.Sequential(*[Bloque(config) for _ in range(config.capas)])
        self.norma = nn.LayerNorm(config.embedding)
        self.salida = nn.Linear(config.embedding, config.vocabulario, bias=False)
        self.apply(self.iniciar)

    @staticmethod
    def iniciar(pieza):
        """Pesos iniciales pequeños, para empezar sin preferir ningún token."""
        if isinstance(pieza, (nn.Linear, nn.Embedding)):
            nn.init.normal_(pieza.weight, mean=0, std=0.02)
        if isinstance(pieza, nn.Linear) and pieza.bias is not None:
            nn.init.zeros_(pieza.bias)

    def forward(self, entrada, objetivo=None):
        """entrada: números de token, con forma (B, T).

        Devuelve las puntuaciones del siguiente token en cada posición y, si
        recibe objetivo (el texto corrido un lugar), también la pérdida.
        """
        B, T = entrada.shape
        # Qué token es + en qué lugar está.
        x = self.tokens(entrada) + self.posiciones(torch.arange(T, device=entrada.device))
        x = self.bloques(self.dropout(x))
        puntos = self.salida(self.norma(x))  # (B, T, vocabulario)

        if objetivo is None:
            return puntos, None
        # Softmax y -ln(probabilidad del token correcto), igual que en MNIST.
        perdida = F.cross_entropy(puntos.reshape(B * T, -1), objetivo.reshape(B * T))
        return puntos, perdida

    def contar_parametros(self):
        return sum(p.numel() for p in self.parameters())
