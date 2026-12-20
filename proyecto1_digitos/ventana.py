"""Ventana para dibujar un número con el mouse y ver qué cree la red que es."""

import numpy as np
import pygame

from dibujo import pintar_linea, preparar_dibujo
from entrenar_mnist import ARCHIVO_PESOS, crear_red

ANCHO, ALTO = 900, 600
LIENZO = pygame.Rect(20, 20, 560, 560)  # zona donde se dibuja
VISTA = pygame.Rect(610, 20, 112, 112)  # lo que recibe la red, ampliado 4 veces
BOTON = pygame.Rect(610, 530, 260, 50)
RADIO = 14  # grosor del pincel

FONDO = (24, 26, 32)
PANEL = (44, 48, 58)
TEXTO = (235, 235, 240)
TENUE = (150, 155, 168)
ACENTO = (90, 170, 255)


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
        pintar_linea(self.lienzo, self.anterior, punto, RADIO)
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
