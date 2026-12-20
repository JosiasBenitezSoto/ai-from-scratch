"""Ventana para dibujar un número con el mouse y ver qué cree la red que es."""

import numpy as np
import pygame

from entrenar_mnist import ARCHIVO_PESOS, crear_red

ANCHO, ALTO = 900, 600
LIENZO = pygame.Rect(20, 20, 560, 560)  # zona donde se dibuja
VISTA = pygame.Rect(610, 20, 112, 112)  # lo que recibe la red, ampliado 4 veces
BOTON = pygame.Rect(610, 530, 260, 50)
RADIO = 22  # grosor del pincel

FONDO = (24, 26, 32)
PANEL = (44, 48, 58)
TEXTO = (235, 235, 240)
TENUE = (150, 155, 168)
ACENTO = (90, 170, 255)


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


class Aplicacion:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Reconocedor de dígitos")
        self.pantalla = pygame.display.set_mode((ANCHO, ALTO))
        self.letra = pygame.font.SysFont("segoeui", 20)
        self.letra_grande = pygame.font.SysFont("segoeui", 84, bold=True)

        self.red = crear_red()
        self.red.cargar(ARCHIVO_PESOS)

        self.lienzo = pygame.Surface(LIENZO.size, depth=24)
        self.anterior = None  # último punto del trazo; None si no se dibuja
        self.borrar()

    def borrar(self):
        self.lienzo.fill((0, 0, 0))
        self.entrada = None
        self.probabilidades = None

    def pintar_hasta(self, punto):
        """Pinta círculos muy juntos desde el punto anterior hasta este.

        El mouse avisa a saltos: sin rellenar el hueco, el trazo saldría a puntos.
        """
        inicio = pygame.Vector2(self.anterior)
        fin = pygame.Vector2(punto)
        pasos = max(1, int(inicio.distance_to(fin) // 4))
        for i in range(pasos + 1):
            pygame.draw.circle(
                self.lienzo, (255, 255, 255), inicio.lerp(fin, i / pasos), RADIO
            )
        self.anterior = punto
        self.reconocer()

    def reconocer(self):
        self.entrada = preparar_dibujo(self.lienzo)
        if self.entrada is not None:
            self.probabilidades = self.red.forward(self.entrada)[0]

    def manejar(self, evento):
        """Responde a un evento. Devuelve False cuando hay que cerrar."""
        if evento.type == pygame.QUIT:
            return False
        if evento.type == pygame.KEYDOWN:
            if evento.key == pygame.K_ESCAPE:
                return False
            if evento.key in (pygame.K_c, pygame.K_SPACE):
                self.borrar()
        elif evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
            if BOTON.collidepoint(evento.pos):
                self.borrar()
            elif LIENZO.collidepoint(evento.pos):
                self.anterior = self.en_lienzo(evento.pos)
                self.pintar_hasta(self.anterior)
        elif evento.type == pygame.MOUSEMOTION and self.anterior is not None:
            self.pintar_hasta(self.en_lienzo(evento.pos))
        elif evento.type == pygame.MOUSEBUTTONUP and evento.button == 1:
            self.anterior = None
        return True

    @staticmethod
    def en_lienzo(pos):
        """Pasa de coordenadas de la ventana a coordenadas del lienzo."""
        return pos[0] - LIENZO.x, pos[1] - LIENZO.y

    def escribir(self, texto, x, y, color=TEXTO, letra=None):
        self.pantalla.blit((letra or self.letra).render(texto, True, color), (x, y))

    def mostrar(self):
        self.pantalla.fill(FONDO)
        self.pantalla.blit(self.lienzo, LIENZO)
        pygame.draw.rect(self.pantalla, TENUE, LIENZO, width=2)

        pygame.draw.rect(self.pantalla, (0, 0, 0), VISTA)
        if self.entrada is None:
            self.escribir("Dibuja un número aquí", LIENZO.x + 180, LIENZO.y + 265, TENUE)
        else:
            grises = (self.entrada.reshape(28, 28).T * 255).astype(np.uint8)
            vista = pygame.surfarray.make_surface(np.stack([grises] * 3, axis=2))
            self.pantalla.blit(pygame.transform.scale(vista, VISTA.size), VISTA)
        pygame.draw.rect(self.pantalla, TENUE, VISTA, width=1)
        self.escribir("Lo que ve la red", VISTA.x, VISTA.bottom + 4, TENUE)

        ganador = None
        if self.probabilidades is not None:
            ganador = int(self.probabilidades.argmax())
            self.escribir(str(ganador), 770, 0, ACENTO, self.letra_grande)
            self.escribir(f"Confianza: {self.probabilidades[ganador]:.1%}", 732, 106)

        # Una barra por dígito con su probabilidad.
        for digito in range(10):
            y = 178 + digito * 34
            p = 0 if self.probabilidades is None else self.probabilidades[digito]
            color = ACENTO if digito == ganador else TENUE
            self.escribir(str(digito), 612, y - 4, color)
            pygame.draw.rect(self.pantalla, PANEL, (636, y, 170, 20))
            pygame.draw.rect(self.pantalla, color, (636, y, round(170 * p), 20))
            self.escribir(f"{p:.1%}", 814, y - 4, color)

        pygame.draw.rect(self.pantalla, PANEL, BOTON, border_radius=8)
        self.escribir("Borrar (tecla C)", BOTON.x + 62, BOTON.y + 11)
        pygame.display.flip()

    def ejecutar(self):
        reloj = pygame.time.Clock()
        abierta = True
        while abierta:
            for evento in pygame.event.get():
                abierta = self.manejar(evento) and abierta
            self.mostrar()
            reloj.tick(60)
        pygame.quit()


if __name__ == "__main__":
    Aplicacion().ejecutar()
