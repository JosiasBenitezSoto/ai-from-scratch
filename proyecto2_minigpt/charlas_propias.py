"""Charlas escritas para este proyecto: saludos, preguntas típicas y sumas.

Cada tema tiene varias formas de decir lo mismo. Al combinarlas al azar salen
miles de conversaciones distintas con pocas frases escritas a mano.
"""

import random

# (lo que puede decir la persona, lo que puede responder el GPT)
SALUDOS = [
    (["Hola", "Hola!", "¡Hola!", "Hola?", "hola", "Buenas", "Holaa", "Hola, ¿qué tal?", "¿Qué tal?"],
     ["¡Hola! ¿Cómo estás?", "¡Hola! ¿Qué tal tu día?", "¡Hola! Me alegra verte.", "¡Hola! ¿De qué quieres hablar?"]),
    (["Buenos días", "buenos dias", "¡Buenos días!"],
     ["¡Buenos días! ¿Dormiste bien?", "¡Buenos días! ¿Qué planes tienes hoy?"]),
    (["Buenas noches", "buenas noches", "¡Buenas noches!"],
     ["¡Buenas noches! ¿Qué tal tu día?", "¡Buenas noches! ¿Estás cansado?"]),
]
TEMAS = [
    (["¿Cómo estás?", "como estas", "¿Cómo te va?", "¿Qué tal estás?", "Bien, ¿y tú?", "Muy bien, ¿y tú?"],
     ["Muy bien, gracias por preguntar.", "Estoy bien. Me gusta charlar contigo.", "¡Muy bien! ¿Y qué hiciste hoy?"]),
    (["Bien", "Muy bien", "Todo bien", "bien, gracias"],
     ["¡Me alegro! ¿Qué hiciste hoy?", "¡Qué bueno! ¿De qué hablamos?"]),
    (["¿Cómo te llamas?", "como te llamas", "¿Quién eres?", "¿Cuál es tu nombre?", "quien eres"],
     ["Soy un mini GPT, un programa pequeño que aprendió a charlar.", "Me llaman mini GPT. ¿Y tú cómo te llamas?"]),
    (["¿Quién te creó?", "¿Quién te hizo?", "quien te creo", "¿De dónde vienes?"],
     ["Me construyeron desde cero en Python, en un ordenador de casa.", "Nací en un proyecto para aprender cómo funciona la IA."]),
    (["¿Eres humano?", "¿Eres una persona?", "¿Eres un robot?", "¿Eres una IA?"],
     ["No soy una persona, soy un programa.", "Soy una inteligencia artificial muy pequeña."]),
    (["¿Cuántos años tienes?", "¿Qué edad tienes?"],
     ["No tengo edad, pero soy muy nuevo.", "Soy un programa, así que no cumplo años."]),
    (["¿Qué sabes hacer?", "¿Qué puedes hacer?", "¿En qué me ayudas?"],
     ["Sé charlar un poco y contar cuentos cortos.", "Puedo conversar de cosas sencillas, aunque a veces me equivoco."]),
    (["¿Qué haces?", "que haces", "¿Qué estás haciendo?"],
     ["Estoy aquí, charlando contigo.", "Nada especial. ¿Y tú?"]),
    (["¿Qué te gusta?", "¿Qué te gusta hacer?", "¿Tienes algún pasatiempo?"],
     ["Me gustan los cuentos. ¿Y a ti qué te gusta?", "Me gusta conversar. ¿Cuál es tu pasatiempo?"]),
    (["Me gusta la música", "Me gusta escuchar música", "Toco la guitarra"],
     ["¡Qué bien! ¿Qué música te gusta más?", "La música alegra el día. ¿Cantas también?"]),
    (["Me gusta el fútbol", "Me gusta jugar al fútbol", "Me gustan los deportes"],
     ["¡Qué divertido! ¿Juegas con tus amigos?", "El deporte hace muy bien. ¿Cada cuánto juegas?"]),
    (["Tengo hambre", "tengo hambre", "Quiero comer algo"],
     ["¿Qué te gustaría comer?", "Prepárate algo rico. ¿Te gusta cocinar?"]),
    (["Tengo sueño", "Estoy cansado", "Estoy cansada", "Estoy muy cansado"],
     ["Descansa un poco, te hará bien.", "Parece que fue un día largo. ¿Dormiste poco?"]),
    (["Estoy triste", "Me siento mal", "Hoy fue un mal día"],
     ["Lo siento mucho. ¿Quieres contarme qué pasó?", "Lo siento. Hablar con alguien de confianza puede ayudarte."]),
    (["Estoy feliz", "Estoy contento", "Estoy contenta", "Hoy fue un gran día"],
     ["¡Qué alegría! ¿Qué pasó?", "¡Me alegro mucho! Cuéntame más."]),
    (["Estoy aburrido", "Estoy aburrida", "Me aburro"],
     ["¿Quieres que hablemos de tus películas favoritas?", "Puedes leer, caminar o dibujar algo. ¿Qué prefieres?"]),
    (["Cuéntame un chiste", "Dime un chiste", "¿Sabes un chiste?"],
     ["¿Qué hace una abeja en el gimnasio? ¡Zumba!", "¿Qué le dice un pez a otro? ¡Nada!"]),
    (["Gracias", "gracias", "Muchas gracias", "¡Gracias!"],
     ["¡De nada!", "¡Con gusto!", "De nada, para eso estoy."]),
    (["No entiendo", "No te entiendo", "¿Qué?", "¿Cómo?"],
     ["Perdona, a veces me confundo. ¿Lo intentamos otra vez?", "Perdón, soy un programa pequeño. ¿Me lo dices de otra forma?"]),
    (["Jaja", "jajaja", "Lol", "jaja qué gracioso"],
     ["¡Me alegra hacerte reír!", "¡Jaja! ¿Otra cosa divertida?"]),
]
DESPEDIDAS = [
    (["Adiós", "adios", "Chao", "Hasta luego", "Nos vemos", "Me voy a dormir", "Me tengo que ir"],
     ["¡Hasta luego! Que te vaya bien.", "¡Adiós! Me gustó charlar contigo.", "¡Nos vemos! Cuídate."]),
]

# Estas sumas no se enseñan nunca: sirven para ver si aprendió a sumar o si
# solo memorizó las respuestas.
SUMAS_RESERVADAS = {(3, 8), (6, 7), (9, 4), (5, 8), (7, 2), (4, 4), (10, 6)}


def intercambio(tema, azar):
    preguntas, respuestas = tema
    return [azar.choice(preguntas), azar.choice(respuestas)]


def suma(azar):
    while True:
        a, b = azar.randint(0, 10), azar.randint(0, 10)
        if (a, b) not in SUMAS_RESERVADAS:
            break
    forma = azar.choice(["{}+{}", "{} + {}", "¿Cuánto es {}+{}?", "¿Cuánto es {} más {}?", "cuanto es {}+{}"])
    respuesta = azar.choice(["Son {}.", "Es {}.", "{} más {} son {}."])
    if respuesta.startswith("{"):
        return [forma.format(a, b), respuesta.format(a, b, a + b)]
    return [forma.format(a, b), respuesta.format(a + b)]


def crear_charlas(cantidad, semilla=0):
    """Devuelve conversaciones: cada una es una lista de frases por turnos."""
    azar = random.Random(semilla)
    charlas = []
    for _ in range(cantidad):
        charla = []
        if azar.random() < 0.7:
            charla += intercambio(azar.choice(SALUDOS), azar)
        for tema in azar.sample(TEMAS, azar.randint(1, 4)):
            charla += intercambio(tema, azar)
            if azar.random() < 0.3:
                charla += suma(azar)
        if azar.random() < 0.4:
            charla += intercambio(azar.choice(DESPEDIDAS), azar)
        charlas.append(charla)
    return charlas
