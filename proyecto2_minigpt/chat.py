"""Chat en consola con el mini GPT.

python chat.py            habla con el modelo de Don Quijote
python chat.py moderno    habla con el que aprendió a charlar
"""

import codecs
import sys

import torch

from entrenar import CARPETA
from generar import generar_tokens
from modelo import Config, MiniGPT
from tokenizador import Tokenizador

MEJORES = 40  # solo elige entre los 40 tokens más probables
LARGO_MAXIMO = 120  # tokens por respuesta

AYUDA = """Escribe algo y te responderá.

  /sigue TEXTO   continúa tu texto en vez de responderte
  /temp NÚMERO   cuánto se arriesga: 0.3 prudente, 0.8 normal, 1.3 alocado
  /nuevo         olvida la conversación
  /ayuda         muestra esto otra vez
  /salir         termina (también Ctrl+C)"""


def cargar_modelo(carpeta=CARPETA):
    ruta = carpeta / "mejor.pt"
    if not ruta.exists():
        raise SystemExit(f"Todavía no hay modelo en {carpeta.name}: hay que entrenarlo antes.")
    estado = torch.load(ruta)
    modelo = MiniGPT(Config(**estado["config"]))
    modelo.load_state_dict(estado["modelo"])
    return modelo.eval()


def escribir_respuesta(modelo, tokenizador, texto, temperatura, final):
    """Muestra la continuación según se genera, hasta que aparece el final."""
    # Una "ñ" puede llegar partida en dos tokens: este decodificador espera a
    # tener la letra completa antes de entregarla.
    decodificador = codecs.getincrementaldecoder("utf-8")(errors="replace")
    respuesta = ""
    for numero in generar_tokens(
        modelo, tokenizador.codificar(texto), LARGO_MAXIMO, temperatura, MEJORES
    ):
        if numero == 0:
            break  # el modelo moderno usa el token 0 para decir "he terminado"
        nuevo = decodificador.decode(tokenizador.vocabulario[numero])
        respuesta += nuevo
        if final in respuesta.lstrip():
            break
        # El libro corta las líneas cada 70 letras; aquí las mostramos seguidas.
        print(nuevo.replace("\n", " "), end="", flush=True)
    print("\n")
    return respuesta.rstrip()


def main():
    if "moderno" in sys.argv[1:]:
        from datos_charla import CARPETA_CHARLA, TOKENIZADOR

        modelo, tokenizador = cargar_modelo(CARPETA_CHARLA), Tokenizador.cargar(TOKENIZADOR)
        final = "\n"  # en sus diálogos, cada frase ocupa una línea
    else:
        modelo, tokenizador = cargar_modelo(), Tokenizador.cargar()
        final = "\n\n"  # en el libro, cada personaje habla en un párrafo
    temperatura = 0.8
    conversacion = ""
    print(AYUDA + "\n")

    while True:
        mensaje = input("Tú: ").strip()
        orden, _, resto = mensaje.partition(" ")
        resto = resto.strip()

        if not mensaje:
            continue
        if orden == "/salir":
            break
        if orden == "/ayuda":
            print(AYUDA + "\n")
        elif orden == "/nuevo":
            conversacion = ""
            print("Conversación olvidada.\n")
        elif orden == "/temp":
            try:
                valor = float(resto.replace(",", "."))
            except ValueError:
                valor = 0
            if 0.1 <= valor <= 2:
                temperatura = valor
                print(f"Temperatura: {temperatura}\n")
            else:
                print("Debe ser un número entre 0.1 y 2\n")
        elif orden == "/sigue":
            if resto:
                print(f"GPT: {resto}", end="")
                escribir_respuesta(modelo, tokenizador, resto, temperatura, "\n\n")
            else:
                print("Falta el texto. Ejemplo: /sigue En un lugar\n")
        elif orden.startswith("/"):
            print("No conozco esa orden. Escribe /ayuda\n")
        else:
            # En los textos que estudió, cada personaje empieza con una raya.
            # Imitamos ese formato: tu frase, y una raya para que siga él.
            conversacion += f"— {mensaje}{final}—"
            print("GPT: —", end="")
            conversacion += (
                escribir_respuesta(modelo, tokenizador, conversacion, temperatura, final)
                + final
            )


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    print("\n¡Hasta luego!")
