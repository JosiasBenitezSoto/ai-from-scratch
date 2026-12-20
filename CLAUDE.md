# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Objetivo

IA construida desde cero en Python como proyecto de aprendizaje. El usuario es el supervisor y Claude programa, pero la meta principal es que el usuario **entienda todo**, no solo que funcione. Ante la duda entre código compacto y código claro, gana el claro. Responder siempre en español.

## Reglas de trabajo

1. **Antes de cada paso:** explicar el plan en palabras sencillas y **esperar la aprobación** del usuario. No escribir código del paso antes de eso.
2. **Después de cada paso:** explicar el código como si fuera la primera vez que lo ve. Usar ejemplos con números reales para forward, pérdida, backpropagation y atención, no solo fórmulas.
3. **Preguntas al final del día:** no hacerlas al acabar cada paso. Anotar 2 o 3 por paso en **Preguntas pendientes** y hacerlas cuando el usuario diga que se va a dormir. Quitarlas de la lista cuando las responda.
4. **Antes de cualquier entrenamiento largo:** estimar cuánto tardará en este PC, midiendo unas pocas iteraciones reales.
5. Usar el entorno virtual `.venv` y escribir los comentarios del código en español.
6. Al terminar cada paso: actualizar la sección **Progreso** de este archivo, hacer commit y subirlo a GitHub (`origin`, rama `master`). El repositorio es público: no subir datos personales ni textos con derechos de autor.

## Plan

### Proyecto 1: Reconocedor de dígitos (`proyecto1_digitos/`)

1. Red neuronal solo con NumPy (sin librerías de IA) que aprenda XOR.
2. Ampliarla para entrenar con MNIST. Meta: más de 96 % de precisión en el set de prueba. Guardar los pesos en un archivo.
3. Ventana con Pygame: se dibuja un número con el mouse y la red dice cuál es y con qué confianza.

### Proyecto 2: Mini GPT con PyTorch (`proyecto2_minigpt/`, al terminar el 1)

1. Tokenizador BPE propio, entrenado con texto en español.
2. Transformer: embeddings, self-attention causal, bloques transformer y layer norm. Configuración base: 4 capas, 4 cabezas, embedding 256, contexto 128 (reducirla si tarda demasiado).
3. Entrenamiento con un libro en español de dominio público (por ejemplo, Don Quijote de Project Gutenberg), con checkpoints para pausar y reanudar.
4. Generación de texto y chat en consola.

### Proyecto 3: Traductor de hebreo bíblico a español (`proyecto3_traductor/`, al terminar el 2)

1. Descargar el texto hebreo del Antiguo Testamento (Westminster Leningrad Codex, de Open Scriptures) y la Reina-Valera 1909 (dominio público). **Nunca usar versiones con derechos de autor.**
2. Alinear versículo por versículo y revisar las diferencias de numeración.
3. Limpiar el texto: quitar la cantilación y probar con y sin vocales.
4. Entrenar un modelo de traducción (encoder-decoder) reutilizando lo aprendido en el mini GPT.
5. Separar algunos libros completos que el modelo nunca vea durante el entrenamiento y usarlos solo para medir si de verdad traduce o solo memoriza.
6. Mostrar ejemplos lado a lado: hebreo original, traducción del modelo y Reina-Valera 1909.

Ojo al elegir los libros del punto 5: hay pasajes casi repetidos entre libros (Reyes y Crónicas, 2 Samuel 22 y Salmo 18). Si uno queda en entrenamiento y el otro en prueba, la medida sale inflada.

Inspiración en C++, solo como referencia: [red de dígitos](https://github.com/danielblazquez916/neural-network-cpp) y [mini GPT](https://github.com/danielblazquez916/mini-gpt-cpp).

## Entorno

- Windows, Python 3.13, Ryzen 7 8845HS (8 núcleos), 16 GB de RAM (unos 13,8 utilizables). La gráfica es integrada (Radeon 780M), sin CUDA: **todo se entrena en CPU**.
- El proyecto está fuera de OneDrive a propósito; no moverlo ahí.
- `data/`, `checkpoints/` y los modelos de PyTorch (`*.pt`, `*.pth`) están excluidos de Git.

Comandos desde la raíz, en PowerShell (no hace falta activar el entorno):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # instalar dependencias
.\.venv\Scripts\python.exe proyecto1_digitos\xor.py         # entrenar XOR (1 s)
.\.venv\Scripts\python.exe proyecto1_digitos\comprobar_gradientes.py   # ejecutar tras cambiar red.py
.\.venv\Scripts\python.exe proyecto1_digitos\entrenar_mnist.py   # entrenar MNIST (20 s); --estimar solo mide el tiempo
.\.venv\Scripts\python.exe proyecto1_digitos\ventana.py          # ventana para dibujar
.\.venv\Scripts\python.exe proyecto2_minigpt\tokenizador.py            # entrenar el tokenizador (10 s)
.\.venv\Scripts\python.exe proyecto2_minigpt\comprobar_tokenizador.py  # ejecutar tras cambiarlo
.\.venv\Scripts\python.exe proyecto2_minigpt\comprobar_modelo.py       # ejecutar tras cambiar modelo.py (10 s)
.\.venv\Scripts\python.exe proyecto2_minigpt\entrenar.py               # entrenar el GPT (35 min); si se corta, reanuda solo
.\.venv\Scripts\python.exe proyecto2_minigpt\chat.py                   # hablar con el GPT (necesita checkpoints/mejor.pt)
.\.venv\Scripts\python.exe proyecto2_minigpt\datos_charla.py          # bajar (300 MB) y preparar los datos para charlar
.\.venv\Scripts\python.exe proyecto2_minigpt\entrenar_charla.py       # GPT que charla (toda la noche); reanuda solo
.\.venv\Scripts\python.exe proyecto2_minigpt\chat.py moderno          # hablar con ese modelo
```

Al añadir una librería, fijar su versión en `requirements.txt`. Instalar cada una solo cuando el paso la necesite.

## Arquitectura

`proyecto1_digitos/red.py` contiene la red y los demás scripts la importan. Cada fila es un ejemplo y cada columna una neurona. `backward` usa las salidas que guardó el último `forward`, y su `delta` inicial (`predicción - correcto`) solo vale para dos parejas: sigmoide con `perdida` y softmax con `perdida_softmax`. Si se añade otra, hay que revisarlo.

`datos.py` descarga MNIST a `data/` y aparta 5.000 imágenes de validación. Los ajustes se deciden con la validación; la prueba solo se mide al final. `entrenar_mnist.py` guarda `pesos_mnist.npz` (sí va en Git) y su `crear_red()` construye la red con los tamaños correctos para cargarlo.

La red espera filas de 784 números entre 0 y 1, con trazo claro sobre fondo negro. Un dibujo a mano hay que pasarlo antes por `preparar_dibujo` (`dibujo.py`), que lo recorta, lo reduce a 20 x 20 y lo centra por su centro de masa como MNIST; sin eso la red falla casi siempre. `crear_unos`, en el mismo archivo, dibuja unos con rayita y base para el entrenamiento, porque en MNIST casi no hay.

`mi_letra.py` es el modo enseñar: guarda los dibujos corregidos en `data/mi_letra.npz` y ajusta la red mezclándolos con MNIST para que no olvide. Siempre parte de `pesos_mnist.npz` y guarda en `data/pesos_mi_letra.npz`, que la ventana usa si existe. Esos dos archivos son del usuario: las pruebas deben usar rutas temporales.

`proyecto2_minigpt/texto.py` descarga Don Quijote a `data/` sin los textos legales. `tokenizador.py` es BPE sobre bytes UTF-8 (tokens 0 a 255 = bytes, del 256 en adelante = uniones) y une solo dentro de cada palabra con su espacio delante. `tokenizador.json` guarda solo las uniones, en orden. Reentrenarlo cambia el significado de los números, así que invalida cualquier modelo ya entrenado.

`modelo.py` es el transformer, con la atención escrita a mano a propósito: no cambiarla por la de PyTorch, aunque sea más rápida. Velocidad medida con la configuración base: cerca de 1 s por paso con lote de 32, es decir, unos 3 minutos por vuelta al 90 % del libro.

`entrenar.py` guarda en `checkpoints/` (fuera de Git) `ultimo.pt`, para reanudar, y `mejor.pt`, el de menor pérdida de validación y el que hay que usar para generar. La validación es el último 10 % del libro. Reanudar da exactamente el mismo modelo que no parar. `chat.py` imita los diálogos del libro: cada frase es un párrafo que empieza con "— ", y la respuesta termina en la primera línea en blanco.

**GPT que charla** (ampliación del Proyecto 2): `datos_charla.py` prepara cuentos sencillos, diálogos cotidianos y las frases de `charlas_propias.py`. `entrenar_charla.py` estudia primero los cuentos (`checkpoints/cuentos/`) y luego las conversaciones (`checkpoints/charla/`). Usa otro tokenizador y otra configuración (vocabulario 2.048, contexto 256), así que sus modelos no son compatibles con los del Quijote. `SUMAS_RESERVADAS` no se enseñan nunca: sirven para ver si suma o memoriza. Los entrenamientos largos los lanza el usuario a mano.

## Progreso

- [x] Configuración del proyecto (venv, Git, CLAUDE.md, NumPy)
- [x] Proyecto 1, Paso 1: XOR (red 2-4-1, pérdida final 0,0024 en 5000 vueltas)
- [x] Proyecto 1, Paso 2: MNIST (red 784-128-10, 97,12 % en prueba, 10 épocas en unos 20 s)
- [x] Proyecto 1, Paso 3: Ventana con Pygame (con modo enseñar para aprender la letra del usuario. Corregido el fallo con los 1 con rayita y base: 3.000 unos de ejemplo y pincel más fino)
- [x] Proyecto 2, Paso 1: Tokenizador BPE (1.024 tokens; el libro queda en 788.544 tokens)
- [x] Proyecto 2, Paso 2: Transformer (3.716.608 parámetros; se mantiene la configuración base)
- [x] Proyecto 2, Paso 3: Entrenamiento (2.000 pasos; pérdida de validación 3,172)
- [x] Proyecto 2, Paso 4: Generación y chat
- [ ] Ampliación del Proyecto 2: GPT que charla (scripts listos y probados en miniatura; falta que el usuario lance el entrenamiento)
- [ ] Proyecto 3, Paso 1: Descargar los textos
- [ ] Proyecto 3, Paso 2: Alinear versículos
- [ ] Proyecto 3, Paso 3: Limpiar el hebreo
- [ ] Proyecto 3, Paso 4: Entrenar el traductor
- [ ] Proyecto 3, Paso 5: Medir con libros nunca vistos
- [ ] Proyecto 3, Paso 6: Ejemplos lado a lado

## Preguntas pendientes

Paso 2 (MNIST):

1. ¿Por qué medimos la nota final con imágenes que la red nunca vio, y no con las de entrenamiento?
2. Si la red da 50 % al dígito correcto en una imagen y 90 % en otra, ¿cuál tiene mayor pérdida?
3. Para un 3, la red da 0,20 a la neurona del 8. ¿Cuál es la culpa (delta) de esa neurona, y su puntuación debe subir o bajar?

Paso 3 (ventana):

1. ¿Por qué recortamos y centramos el dibujo antes de dárselo a la red?
2. Si dibujas una letra A, ¿qué responderá la red y por qué no puede decir "no es un número"?

Proyecto 2, Paso 1 (tokenizador):

1. ¿Por qué " caballero" es un solo token y "computadora" necesita cuatro?
2. Si la pareja más repetida es "q" + "ue", ¿qué hace BPE con ella?

Proyecto 2, Paso 2 (transformer):

1. ¿Por qué cada token solo puede mirar hacia atrás?
2. Sin entrenar, la pérdida es cercana a 6,93. ¿Qué está haciendo el modelo en ese momento?

Proyecto 2, Paso 3 (entrenamiento):

1. ¿Por qué apartamos el último 10 % del libro?
2. La pérdida bajó de 6,9 a 3,17. ¿Qué significa eso con tus palabras?

Proyecto 2, Paso 4 (chat):

1. ¿Qué cambia en las respuestas si subes la temperatura de 0.3 a 1.3?
2. ¿Por qué este GPT no puede responder cuál es la capital de Francia?

Modo enseñar:

1. Al aprender tu letra, ¿por qué mezclamos también imágenes de MNIST en cada lote?
