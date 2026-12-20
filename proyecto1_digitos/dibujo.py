"""Dibujos a mano: pintar trazos, darles el formato de MNIST y crear unos de ejemplo."""

import numpy as np
import pygame

TAMANO_LIENZO = 560


def pintar_linea(lienzo, desde, hasta, radio):
    """Pinta círculos muy juntos entre dos puntos.

    El mouse avisa a saltos: sin rellenar el hueco, el trazo saldría a puntos.
    """
    inicio, fin = pygame.Vector2(desde), pygame.Vector2(hasta)
    pasos = max(1, int(inicio.distance_to(fin) // 4))
    for i in range(pasos + 1):
        pygame.draw.circle(lienzo, (255, 255, 255), inicio.lerp(fin, i / pasos), radio)


def preparar_dibujo(lienzo):
    """Convierte el dibujo en una fila de 784 números, con el formato de MNIST.

    La red solo conoce dígitos que caben en un cuadro de 20 x 20 y están
    centrados en una imagen de 28 x 28. Si le diéramos el dibujo tal cual,
    pequeño o en una esquina, fallaría mucho más. Devuelve None si está vacío.
    """
    # Pygame ordena (columna, fila); .T lo pasa a (fila, columna).
    pixeles = pygame.surfarray.array3d(lienzo)[:, :, 0].T
    filas = np.flatnonzero(pixeles.any(axis=1))
    columnas = np.flatnonzero(pixeles.any(axis=0))
    if len(filas) == 0:
        return None

    # 1. Recortar justo alrededor del trazo.
    arriba, izquierda = int(filas[0]), int(columnas[0])
    alto = int(filas[-1]) - arriba + 1
    ancho = int(columnas[-1]) - izquierda + 1
    recorte = lienzo.subsurface((izquierda, arriba, ancho, alto))

    # 2. Reducir para que el lado más largo mida 20, sin deformar.
    escala = 20 / max(alto, ancho)
    nuevo = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    pequeno = pygame.surfarray.array3d(pygame.transform.smoothscale(recorte, nuevo))
    pequeno = pequeno[:, :, 0].T / 255
    alto, ancho = pequeno.shape

    # 3. Colocar su centro de masa (el punto de equilibrio de la tinta) en el
    #    centro de la imagen de 28 x 28.
    tinta = pequeno.sum()
    centro_fila = (pequeno.sum(axis=1) @ np.arange(alto)) / tinta
    centro_columna = (pequeno.sum(axis=0) @ np.arange(ancho)) / tinta
    fila = int(np.clip(round(14 - centro_fila), 0, 28 - alto))
    columna = int(np.clip(round(14 - centro_columna), 0, 28 - ancho))

    imagen = np.zeros((28, 28))
    imagen[fila : fila + alto, columna : columna + ancho] = pequeno
    return imagen.reshape(1, 784)


def crear_unos(cantidad, semilla):
    """Dibuja unos con rayita, con base o con ambas, como se escriben en español.

    En MNIST casi todos los 1 son un simple palo, así que la red no conocía
    estas formas. Cada uno sale con tamaño, inclinación y grosor distintos.
    """
    azar = np.random.default_rng(semilla)
    lienzo = pygame.Surface((TAMANO_LIENZO, TAMANO_LIENZO), depth=24)
    imagenes = []
    for i in range(cantidad):
        lienzo.fill((0, 0, 0))
        alto = azar.uniform(130, 420)
        radio = azar.uniform(9, 22)
        inclinacion = azar.uniform(-0.05, 0.35) * alto
        centro = TAMANO_LIENZO / 2
        punta = np.array([centro + inclinacion / 2, centro - alto / 2])
        pie = np.array([centro - inclinacion / 2, centro + alto / 2])

        trazos = [(punta, pie)]
        forma = i % 3  # 0 = rayita, 1 = base, 2 = las dos
        if forma in (0, 2):
            rayita = np.array([-azar.uniform(0.2, 0.6), azar.uniform(0.15, 0.45)]) * alto
            trazos.append((punta + rayita, punta))
        if forma in (1, 2):
            izquierda = np.array([-azar.uniform(0.2, 0.45), azar.uniform(-0.05, 0.05)]) * alto
            derecha = np.array([azar.uniform(0.2, 0.45), azar.uniform(-0.05, 0.05)]) * alto
            trazos += [(pie + izquierda, pie), (pie, pie + derecha)]

        for desde, hasta in trazos:
            pintar_linea(lienzo, desde.tolist(), hasta.tolist(), radio)
        imagenes.append(preparar_dibujo(lienzo))
    return np.concatenate(imagenes)
