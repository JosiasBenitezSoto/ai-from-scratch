"""Examen del GPT que charla: sumas y frases escritas de distintas formas.

python probar_charla.py              examina el modelo de checkpoints/charla
python probar_charla.py charla_v1    examina otro, por ejemplo el anterior

Siempre elige el token más probable, sin azar, así el examen da siempre lo
mismo y se pueden comparar dos modelos con justicia.
"""

import re
import sys

import torch

from charlas_propias import SUMAS_RESERVADAS
from chat import cargar_modelo
from datos_charla import FIN, RAIZ, TOKENIZADOR
from tokenizador import Tokenizador

# La misma pregunta escrita bien y como en un chat. Las de la última fila no
# aparecen en los datos de estudio.
PAREJAS = [
    ("Hola", "hola"),
    ("¿Cómo estás?", "Como estas"),
    ("¿Cómo te llamas?", "como te llamas"),
    ("¿Qué haces?", "q haces"),
    ("¿Quién te creó?", "quien te creo"),
    ("Me gusta el Fortnite", "me gusta el fortnite"),
]


@torch.no_grad()
def responder(modelo, tokenizador, frase, largo=40):
    """Respuesta más probable a una frase, hasta el final de la línea."""
    numeros = tokenizador.codificar(f"— {frase}\n—")
    nuevos = []
    for _ in range(largo):
        puntos, _ = modelo(torch.tensor([numeros[-modelo.config.contexto :]]))
        siguiente = puntos[0, -1].argmax().item()
        if siguiente == FIN:
            break
        numeros.append(siguiente)
        nuevos.append(siguiente)
        if "\n" in tokenizador.decodificar(nuevos):
            break
    return tokenizador.decodificar(nuevos).strip()


def examen_de_sumas(modelo, tokenizador):
    vistas, escondidas = [], []
    for a in range(11):
        for b in range(11):
            respuesta = responder(modelo, tokenizador, f"¿Cuánto es {a}+{b}?")
            numeros = re.findall(r"\d+", respuesta)
            # La respuesta puede ser "Son 7." o "3 más 4 son 7.": vale el último número.
            acierto = bool(numeros) and int(numeros[-1]) == a + b
            if (a, b) in SUMAS_RESERVADAS:
                escondidas.append((a, b, respuesta, acierto))
            else:
                vistas.append(acierto)
    print(f"Sumas que estudió:    {sum(vistas)} de {len(vistas)} bien")
    print(f"Sumas escondidas:     {sum(e[3] for e in escondidas)} de {len(escondidas)} bien")
    for a, b, respuesta, acierto in escondidas:
        print(f"  {a}+{b} = {a + b:<3} responde: {respuesta:<22} {'bien' if acierto else 'mal'}")


def main():
    carpeta = RAIZ / "checkpoints" / (sys.argv[1] if len(sys.argv) > 1 else "charla")
    modelo = cargar_modelo(carpeta)
    tokenizador = Tokenizador.cargar(TOKENIZADOR)
    print(f"Modelo: {carpeta.name}\n")
    examen_de_sumas(modelo, tokenizador)
    print()
    for bien, chat in PAREJAS:
        for frase in (bien, chat):
            print(f"  {frase:<22} -> {responder(modelo, tokenizador, frase)}")
        print()


if __name__ == "__main__":
    main()
