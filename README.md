# ai-from-scratch

**Mi propia IA desde cero en Python: de XOR a un traductor de hebreo bíblico.**

Este es un proyecto de aprendizaje. La meta no es solo que funcione, sino **entender cada pieza**: cómo una red pasa de números al azar a reconocer un dibujo, escribir como Cervantes o conversar. Yo superviso, decido y aprendo; el código lo escribe [Claude Code](https://claude.com/claude-code) y me lo explica paso a paso.

Todo se entrena en un portátil normal, **sin tarjeta gráfica dedicada**.

## El recorrido

| | Proyecto | Qué hace | Estado |
|---|---|---|---|
| 1 | **Reconocedor de dígitos** | Dibujas un número y la red dice cuál es | ✅ 97,1 % de aciertos en MNIST |
| 2 | **Mini GPT** | Escribe texto al estilo de *Don Quijote* | ✅ Funciona, con chat en consola |
| 2b | **Un GPT que charla** | Conversa en español actual | ✅ Charla sencilla y casi suma (75 de 114) |
| 3 | **Traductor de hebreo bíblico** | Del hebreo al español | 🔨 Paso 1 de 6: textos reunidos |

---

## Proyecto 1: Reconocedor de dígitos

Una red neuronal hecha **solo con NumPy**, sin librerías de IA.

![Ventana del reconocedor de dígitos](imagenes/ventana.png)

**Paso 1: XOR.** El problema más pequeño que una sola neurona no puede resolver. La red tiene 17 números ajustables y aprende en un segundo. Aquí está todo lo esencial:

1. **Forward:** la red da una respuesta.
2. **Pérdida:** se mide cuánto se equivocó.
3. **Backpropagation:** se calcula cuánta culpa tiene cada peso.
4. **Ajuste:** cada peso se mueve un poquito para equivocarse menos.

**Paso 2: MNIST.** Las mismas matemáticas, con 101.770 números ajustables y 55.000 dígitos escritos a mano. Entrena en unos 20 segundos.

**Paso 3: la ventana.** Dibujas con el mouse y la red responde en vivo.

**Lo que aprendí aquí: una IA solo sabe lo que ha visto.** Mi 1, con rayita y base, lo tomaba por un 8, porque en MNIST casi todos los 1 son un simple palo. Se arregló con mejores ejemplos, sin tocar las matemáticas. Ahora la ventana tiene un modo para **enseñarle tu propia letra**: si falla, pulsas el número correcto, y aprende en unos segundos.

## Proyecto 2: Mini GPT

Un transformer como los de los chats modernos, pero diminuto: **3,7 millones** de números ajustables. Usa PyTorch, con la **atención escrita a mano** para poder entenderla.

**Paso 1: tokenizador BPE.** Convierte el texto en números. Empieza con letras sueltas y une las parejas más repetidas. Descubrió solo que "que" es una pieza importante del español.

**Paso 2: transformer.** Cada palabra mira a las anteriores y decide a cuáles hacer caso. Comprobamos que no puede ver el futuro y que su atención da lo mismo que la de PyTorch.

**Paso 3: entrenamiento.** Estudió *Don Quijote* durante unos 35 minutos:

| Paso | Pérdida | Qué escribía |
|---|---|---|
| 8 | 6,62 | "migoeg conoar escu las tan" |
| 600 | 3,73 | "reparte y supo sabio, pues, con un poco espalca" |
| 2.000 | 3,17 | "Don Quijote, y el cura quiso despierto que supiese" |

**Paso 4: chat.** Responde como un personaje del libro:

> **Tú:** 2+2
> **GPT:** — Yo llegaré yo —respondió don Quijote—, pero, o como se ha de hacer una ye apalfa…

No sabe sumar ni entiende la pregunta. Solo adivina qué vendría después en la novela.

### Un GPT que charla

¿Qué hace falta para una conversación normal? **Otros datos.** El mismo tipo de modelo estudiará primero cuentos sencillos, para aprender español actual, y después diálogos cotidianos.

Estudió unas 6 horas en una noche, casi todo con cuentos. Ya escribe cuentos coherentes en español actual:

> Un día, una niña llamada Sofía estaba jugando con su pelota. Era roja y grande. Sofía quería jugar con la pelota. La pelota estaba muy lejos.

Y conversa:

> **Tú:** Hola
> **GPT:** — ¡Hola! ¿Cómo estás?
> **Tú:** Estoy triste porque perdí mi perro
> **GPT:** — Lo siento mucho. ¿Quieres contarme qué pasó?
> **Tú:** ¿Cuál es la capital de Francia?
> **GPT:** — Escribí en un proyecto para dormir.

**El experimento de las sumas salió mal, y eso también enseña.** Le enseñamos sumas del 0 al 10 y escondimos siete. Respondió "Son 7." a casi todo: acertó 8 de las 114 que vio y 0 de las 7 escondidas. **No memorizó ni aprendió a sumar: solo aprendió cómo suena una respuesta.** Cada suma apareció apenas unas pocas veces, perdida entre miles de frases.

**Segundo intento: arreglar y sumar.** Al charlar con él aparecieron dos fallos. Si escribía "hola" o "como estas", en minúscula y sin tildes, respondía cualquier cosa. El motivo está en el tokenizador: "Hola" es un solo token muy conocido, pero "hola" se parte en `h` + `ola`, y "como estas" en cinco trozos que casi nunca había visto juntos. El otro fallo eran las sumas.

Repetí solo la etapa de conversación (30 minutos), sin tocar las 6 horas de cuentos ni el tokenizador, con dos cambios en los datos:

1. Lo que dice la persona se escribe a veces como en un chat de verdad: en minúscula, sin tildes o sin signos ("¿Cómo estás?" → "como estas").
2. 12.000 charlas cortas solo de sumas, con las mismas siete siempre escondidas.

El examen elige siempre la palabra más probable, para comparar los dos modelos con justicia:

| Prueba | Antes | Después |
|---|---|---|
| Sumas que estudió | 9 de 114 | **75 de 114** |
| Fallos que se pasan en 1 | 16 | 37 |
| Fallos que se pasan en más de 1 | 89 | **2** |
| Sumas escondidas | 0 de 7 | 1 de 7 (las otras 6, a 1 de distancia) |
| "como estas" | "¡Hola! ¿Cómo estás?" | "¡Muy bien! ¿Y qué hiciste hoy?" |
| "hola", 20 veces con azar como en el chat | 6 saludos; el resto, "¡Me alegra hacerte reír!" y otras | **19 saludos** |
| "q tal", 20 veces con azar | 8 saludos | **20 saludos** |

**Ahora calcula "a ojo".** Acierta siempre lo fácil, sumar 0 o sumar 10, porque basta con copiar una cifra. En lo demás casi siempre da el número correcto o el de al lado. Con las escondidas pasa igual: para 3 + 8 dice 12 y para 6 + 7 dice 14. Ha aprendido una idea del tamaño del resultado, pero no la regla exacta de sumar.

Lo que no arregló: "me gusta el fortnite" sigue recibiendo una respuesta de deportes, porque nunca vio esa palabra.

## Proyecto 3: Traductor de hebreo bíblico a español

El siguiente reto, con un modelo *encoder-decoder*: una parte lee el versículo hebreo y la otra escribe en español.

1. Reunir el texto hebreo (Westminster Leningrad Codex) y la Reina-Valera 1909, que es de dominio público.
2. Alinear los versículos, porque la numeración no siempre coincide.
3. Limpiar el hebreo y probar con y sin vocales.
4. Entrenar el traductor.
5. Medirlo con **libros completos que nunca haya visto**, para saber si traduce o solo memoriza.
6. Mostrar lado a lado el hebreo, la traducción del modelo y la Reina-Valera 1909.

Solo se usarán textos libres de derechos. Será un ejercicio de aprendizaje, **no una traducción fiable para estudiar la Biblia**.

### Paso 1: los textos

[`textos.py`](proyecto3_traductor/textos.py) descarga los dos textos (33 MB, en 5 segundos) y los deja en el mismo formato: una línea por versículo, con libro, capítulo, número y texto.

> **Génesis 1:1**
> בְּרֵאשִׁ֖ית בָּרָ֣א אֱלֹהִ֑ים אֵ֥ת הַשָּׁמַ֖יִם וְאֵ֥ת הָאָֽרֶץ׃
> EN el principio crió Dios los cielos y la tierra.

Leer el hebreo tuvo sus trucos. Cada palabra viene partida en trozos (`בְּ/רֵאשִׁית`, "en" + "principio") y hay que unirlos. Además, a veces el texto escrito (*ketiv*) dice una cosa y la tradición manda leer otra (*qere*). Uso el *qere*, que es lo que siguen las traducciones.

**Las cuentas no cuadran: 23.213 versículos en hebreo y 23.129 en español.** Coinciden 27 de los 39 libros. La mayor diferencia está en los Salmos (2.527 frente a 2.461): en hebreo, el título de muchos salmos ("Salmo de David") es el versículo 1, y la Reina-Valera lo pega al primer versículo. En otros libros el mismo texto lleva otro número: el versículo que en hebreo es Génesis 32:1, en la Reina-Valera es 31:55. Ordenar esto es el Paso 2.

---

## Pruébalo

Hecho con Python 3.13 en Windows. Desde PowerShell:

```powershell
git clone https://github.com/JosiasBenitezSoto/ai-from-scratch.git
cd ai-from-scratch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Dígitos.** La red ya viene entrenada, así que puedes dibujar directamente:

```powershell
.\.venv\Scripts\python.exe proyecto1_digitos\ventana.py
```

**Mini GPT.** El modelo no está en el repositorio, hay que entrenarlo antes. Si se corta, al repetir el comando sigue donde estaba:

```powershell
.\.venv\Scripts\python.exe proyecto2_minigpt\entrenar.py
.\.venv\Scripts\python.exe proyecto2_minigpt\chat.py
```

**GPT que charla.** Descarga unos 300 MB y entrena toda una noche:

```powershell
.\.venv\Scripts\python.exe proyecto2_minigpt\datos_charla.py
.\.venv\Scripts\python.exe proyecto2_minigpt\entrenar_charla.py
.\.venv\Scripts\python.exe proyecto2_minigpt\chat.py moderno
.\.venv\Scripts\python.exe proyecto2_minigpt\probar_charla.py    # examen de sumas y de escritura
```

### Por dónde leer el código

| Archivo | Qué vas a encontrar |
|---|---|
| [`red.py`](proyecto1_digitos/red.py) | La red neuronal completa, con backpropagation |
| [`comprobar_gradientes.py`](proyecto1_digitos/comprobar_gradientes.py) | Cómo saber si las matemáticas están bien |
| [`mi_letra.py`](proyecto1_digitos/mi_letra.py) | Cómo aprende tu letra sin olvidar lo demás |
| [`tokenizador.py`](proyecto2_minigpt/tokenizador.py) | De texto a números |
| [`modelo.py`](proyecto2_minigpt/modelo.py) | El transformer y la atención |
| [`entrenar.py`](proyecto2_minigpt/entrenar.py) | El entrenamiento, con pausa y reanudación |

Los comentarios están en español y pensados para quien lo ve por primera vez.

## Fuentes y agradecimientos

- **Inspiración:** [neural-network-cpp](https://github.com/danielblazquez916/neural-network-cpp) y [mini-gpt-cpp](https://github.com/danielblazquez916/mini-gpt-cpp), de danielblazquez916.
- **Dígitos:** MNIST, en la copia que publica TensorFlow.
- **Don Quijote:** [Project Gutenberg](https://www.gutenberg.org/ebooks/2000).
- **Cuentos:** [multilingual_tinystories](https://huggingface.co/datasets/robrenaud/multilingual_tinystories), de robrenaud (Apache 2.0).
- **Diálogos:** [Everyday English Conversations](https://huggingface.co/datasets/lin-says/everyday-english-conversations), de Lin Says (CC BY 4.0).
- **Hebreo:** Westminster Leningrad Codex (dominio público), en los archivos del [Open Scriptures Hebrew Bible Project](https://github.com/openscriptures/morphhb). Su análisis de cada palabra tiene licencia CC BY 4.0.
- **Español:** Reina-Valera 1909 (dominio público), de [eBible.org](https://ebible.org/find/details.php?id=spaRV1909).
