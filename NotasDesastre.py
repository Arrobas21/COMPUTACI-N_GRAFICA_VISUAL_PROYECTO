"""Modulo de notas tipo Post-it en la esquina superior derecha."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import math
import os
import random
from collections import deque
from dataclasses import dataclass

import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COMPILE_STATUS,
    GL_DEPTH_TEST,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_LINEAR,
    GL_LINK_STATUS,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLE_STRIP,
    GL_TRUE,
    GL_UNSIGNED_BYTE,
    GL_VERTEX_SHADER,
    glActiveTexture,
    glAttachShader,
    glBindBuffer,
    glBindTexture,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glCompileShader,
    glCreateProgram,
    glCreateShader,
    glDisable,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenTextures,
    glGenVertexArrays,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glShaderSource,
    glTexImage2D,
    glTexParameteri,
    glUniform1f,
    glUniform1i,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
)


@dataclass(frozen=True)
class NotaDesastre:
    """Datos de una nota de desastre."""

    id: str
    categoria: str
    texto: str
    color_fondo: tuple[int, int, int]
    color_franja: tuple[int, int, int]
    contexto: str


NOTAS_DESASTRE: tuple[NotaDesastre, ...] = (
    NotaDesastre(
        id="sismo_calma",
        categoria="SISMO",
        texto="Mantén la calma. Aléjate de ventanas y vidrios que puedan romperse.",
        color_fondo=(255, 243, 148),
        color_franja=(242, 214, 72),
        contexto="interior",
    ),
    NotaDesastre(
        id="evacuacion_senales",
        categoria="EVACUACIÓN",
        texto="Sigue las señales verdes luminosas hacia la salida más cercana.",
        color_fondo=(187, 247, 208),
        color_franja=(110, 224, 152),
        contexto="general",
    ),
    NotaDesastre(
        id="escaleras_baranda",
        categoria="ESCALERAS",
        texto="Baja por tu derecha sujetando la baranda. No corras ni empujes.",
        color_fondo=(186, 230, 253),
        color_franja=(108, 198, 242),
        contexto="escaleras",
    ),
    NotaDesastre(
        id="humo_agachate",
        categoria="HUMO / FUEGO",
        texto="Si hay humo, agáchate cerca del suelo y cubre nariz y boca.",
        color_fondo=(254, 215, 170),
        color_franja=(246, 168, 96),
        contexto="interior",
    ),
    NotaDesastre(
        id="precaucion_pertenencias",
        categoria="PRECAUCIÓN",
        texto="No regreses por mochilas ni objetos. Tu prioridad es salir a salvo.",
        color_fondo=(254, 205, 211),
        color_franja=(244, 138, 154),
        contexto="general",
    ),
    NotaDesastre(
        id="zona_segura",
        categoria="ZONA SEGURA",
        texto="Si no puedes avanzar, ubícate en la Zona Segura amarilla junto a columnas.",
        color_fondo=(221, 214, 254),
        color_franja=(176, 160, 244),
        contexto="interior",
    ),
    NotaDesastre(
        id="ruta_despejada",
        categoria="RUTA LIBRE",
        texto="No bloquees puertas ni pasillos; mantén el flujo ordenado de salida.",
        color_fondo=(217, 249, 157),
        color_franja=(162, 214, 78),
        contexto="general",
    ),
    NotaDesastre(
        id="exterior_punto",
        categoria="PUNTO SEGURO",
        texto="Al salir del pabellón, aléjate de muros, postes y cables eléctricos.",
        color_fondo=(165, 243, 252),
        color_franja=(84, 212, 228),
        contexto="exterior",
    ),
    NotaDesastre(
        id="replicas_alerta",
        categoria="RÉPLICAS",
        texto="Tras un sismo fuerte, prepárate para réplicas y sigue indicaciones.",
        color_fondo=(254, 240, 199),
        color_franja=(240, 200, 102),
        contexto="exterior",
    ),
    NotaDesastre(
        id="apoyo_orden",
        categoria="APOYO",
        texto="Ayuda a quien lo necesite sin ponerte en riesgo ni detener el paso.",
        color_fondo=(253, 214, 192),
        color_franja=(240, 158, 118),
        contexto="general",
    ),
)


def _esta_en_exterior(pos: tuple[float, float, float]) -> bool:
    x, _, z = pos
    return x < -1.5 or x > 29.0 or z > 2.5 or z < -13.5


class GestorNotasDesastre:
    """Cambia las notas segun avanza el jugador."""

    def __init__(
        self,
        posicion_inicial: tuple[float, float, float] | None = None,
        info_spawn: dict | None = None,
        distancia_cambio: float = 9.0,
        tiempo_cambio: float = 14.0,
    ):
        self.distancia_cambio = distancia_cambio
        self.tiempo_cambio = tiempo_cambio
        self.historial: deque[str] = deque(maxlen=5)
        self.tiempo_en_nota = 0.0
        self.distancia_desde_nota = 0.0
        self.tiempo_anim = 0.0
        self.duracion_anim = 0.25

        base_pos = (0.0, 1.6, 26.0) if posicion_inicial is None else posicion_inicial
        pos = tuple(float(v) for v in base_pos)
        self.pos_anterior = pos
        self.y_referencia = pos[1]
        self.estaba_exterior = _esta_en_exterior(pos)

        contexto_ini = "exterior" if self.estaba_exterior else "interior"
        if info_spawn and info_spawn.get("piso") in ("Piso 2", "Piso 3", "Piso 4"):
            contexto_ini = "interior"

        self.nota_actual = self._elegir_nota(contexto_ini)
        self.historial.append(self.nota_actual.id)

    @property
    def progreso_entrada(self) -> float:
        if self.duracion_anim <= 0.0:
            return 1.0
        return min(1.0, self.tiempo_anim / self.duracion_anim)

    def _elegir_nota(self, contexto_preferido: str | None = None) -> NotaDesastre:
        candidatas = [n for n in NOTAS_DESASTRE if n.id not in self.historial]
        if not candidatas:
            actual_id = getattr(getattr(self, "nota_actual", None), "id", None)
            candidatas = [n for n in NOTAS_DESASTRE if n.id != actual_id]
            if not candidatas:
                candidatas = list(NOTAS_DESASTRE)

        if contexto_preferido:
            prioritarias = [n for n in candidatas if n.contexto == contexto_preferido]
            if not prioritarias and contexto_preferido != "general":
                prioritarias = [n for n in candidatas if n.contexto in (contexto_preferido, "general")]
            if prioritarias:
                return random.choice(prioritarias)

        return random.choice(candidatas)

    def siguiente_nota(self, contexto: str | None = None) -> NotaDesastre:
        """Muestra una nueva nota distinta a las recientes."""
        self.nota_actual = self._elegir_nota(contexto)
        self.historial.append(self.nota_actual.id)
        self.tiempo_en_nota = 0.0
        self.distancia_desde_nota = 0.0
        self.tiempo_anim = 0.0
        return self.nota_actual

    def actualizar(self, dt: float, posicion: tuple[float, float, float]) -> None:
        """Cambia de nota segun distancia, escaleras, exterior o tiempo."""
        self.tiempo_en_nota += dt
        self.tiempo_anim = min(self.duracion_anim, self.tiempo_anim + dt)

        x, y, z = float(posicion[0]), float(posicion[1]), float(posicion[2])
        dx = x - self.pos_anterior[0]
        dz = z - self.pos_anterior[2]
        dy = y - self.pos_anterior[1]
        self.pos_anterior = (x, y, z)

        paso = math.hypot(dx, dz)
        if paso < 2.5:  # Evita contar cambios bruscos de posicion
            self.distancia_desde_nota += paso

        en_exterior = _esta_en_exterior((x, y, z))
        cambio_a_exterior = en_exterior and not self.estaba_exterior
        self.estaba_exterior = en_exterior

        en_escaleras = abs(y - self.y_referencia) > 0.65 or (abs(dy) > 0.015 and paso > 0.01)

        if cambio_a_exterior and self.tiempo_en_nota >= 2.0:
            self.y_referencia = y
            self.siguiente_nota("exterior")
            return

        if en_escaleras and self.nota_actual.contexto != "escaleras" and self.tiempo_en_nota >= 3.5:
            self.y_referencia = y
            self.siguiente_nota("escaleras")
            return

        if self.distancia_desde_nota >= self.distancia_cambio and self.tiempo_en_nota >= 4.0:
            self.y_referencia = y
            self.siguiente_nota("exterior" if en_exterior else None)
            return

        if self.tiempo_en_nota >= self.tiempo_cambio:
            self.y_referencia = y
            self.siguiente_nota("exterior" if en_exterior else None)


# Estructuras para dibujar texto con Windows GDI
_BITMAPINFOHEADER_FIELDS = [
    ("biSize", wt.DWORD),
    ("biWidth", wt.LONG),
    ("biHeight", wt.LONG),
    ("biPlanes", wt.WORD),
    ("biBitCount", wt.WORD),
    ("biCompression", wt.DWORD),
    ("biSizeImage", wt.DWORD),
    ("biXPelsPerMeter", wt.LONG),
    ("biYPelsPerMeter", wt.LONG),
    ("biClrUsed", wt.DWORD),
    ("biClrImportant", wt.DWORD),
]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = _BITMAPINFOHEADER_FIELDS


class _RGBQUAD(ctypes.Structure):
    _fields_ = [
        ("rgbBlue", wt.BYTE),
        ("rgbGreen", wt.BYTE),
        ("rgbRed", wt.BYTE),
        ("rgbReserved", wt.BYTE),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", _RGBQUAD * 1)]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", wt.LONG),
        ("top", wt.LONG),
        ("right", wt.LONG),
        ("bottom", wt.LONG),
    ]


_GDI_LISTO = False
if os.name == "nt":
    _gdi32 = ctypes.windll.gdi32
    _user32 = ctypes.windll.user32

    _gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
    _gdi32.CreateCompatibleDC.restype = wt.HDC
    _gdi32.DeleteDC.argtypes = [wt.HDC]
    _gdi32.DeleteDC.restype = wt.BOOL
    _gdi32.CreateDIBSection.argtypes = [
        wt.HDC,
        ctypes.POINTER(_BITMAPINFO),
        wt.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wt.HANDLE,
        wt.DWORD,
    ]
    _gdi32.CreateDIBSection.restype = wt.HBITMAP
    _gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    _gdi32.SelectObject.restype = wt.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
    _gdi32.DeleteObject.restype = wt.BOOL
    _gdi32.CreateFontW.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD,
        wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.LPCWSTR,
    ]
    _gdi32.CreateFontW.restype = wt.HFONT
    _gdi32.SetBkMode.argtypes = [wt.HDC, ctypes.c_int]
    _gdi32.SetBkMode.restype = ctypes.c_int
    _gdi32.SetTextColor.argtypes = [wt.HDC, wt.COLORREF]
    _gdi32.SetTextColor.restype = wt.COLORREF
    _user32.DrawTextW.argtypes = [wt.HDC, wt.LPCWSTR, ctypes.c_int, ctypes.POINTER(_RECT), wt.UINT]
    _user32.DrawTextW.restype = ctypes.c_int
    _GDI_LISTO = True


def _renderizar_mascara_texto_gdi(
    ancho: int,
    alto: int,
    texto: str,
    rect: tuple[int, int, int, int],
    tam_fuente: int,
    negrita: bool = False,
) -> np.ndarray:
    """Dibuja el texto en blanco sobre negro para usarlo como mascara."""
    if not _GDI_LISTO:
        return np.zeros((alto, ancho), dtype=np.uint8)

    bmi = _BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = ancho
    bmi.bmiHeader.biHeight = -alto
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0

    hdc = _gdi32.CreateCompatibleDC(None)
    bits = ctypes.c_void_p()
    hbmp = _gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
    old_bmp = _gdi32.SelectObject(hdc, hbmp)

    hfont = _gdi32.CreateFontW(
        -tam_fuente, 0, 0, 0,
        700 if negrita else 500,
        0, 0, 0,
        1,
        0, 0,
        4,
        0,
        "Segoe UI",
    )
    old_font = _gdi32.SelectObject(hdc, hfont)

    ctypes.memset(bits, 0, ancho * alto * 4)
    _gdi32.SetBkMode(hdc, 1)
    _gdi32.SetTextColor(hdc, 0x00FFFFFF)

    rc = _RECT(rect[0], rect[1], rect[2], rect[3])
    # Dibuja texto con salto de linea automatico
    _user32.DrawTextW(hdc, texto, -1, ctypes.byref(rc), 0x10 | 0x800)

    buf = (ctypes.c_ubyte * (ancho * alto * 4)).from_address(bits.value)
    img = np.frombuffer(buf, dtype=np.uint8).reshape((alto, ancho, 4)).copy()

    _gdi32.SelectObject(hdc, old_font)
    _gdi32.DeleteObject(hfont)
    _gdi32.SelectObject(hdc, old_bmp)
    _gdi32.DeleteObject(hbmp)
    _gdi32.DeleteDC(hdc)

    return img[:, :, 2]


def _crear_imagen_postit(nota: NotaDesastre, ancho: int = 492, alto: int = 184) -> np.ndarray:
    """Crea la imagen del Post-it con su color y texto."""
    canvas = np.zeros((alto, ancho, 4), dtype=np.float32)

    pad_r = 8
    pad_b = 10
    card_w = ancho - pad_r
    card_h = alto - pad_b
    doblez = 24
    franja_h = 46

    yy, xx = np.mgrid[0:alto, 0:ancho]

    # Sombra detras del Post-it
    sh_x = xx - 5
    sh_y = yy - 6
    en_sombra = (sh_x >= 0) & (sh_x < card_w) & (sh_y >= 0) & (sh_y < card_h)
    en_sombra &= (sh_x + sh_y <= card_w + card_h - doblez + 2)
    canvas[en_sombra, :3] = 0.0
    canvas[en_sombra, 3] = 72.0

    # Fondo del Post-it
    en_carta = (xx >= 0) & (xx < card_w) & (yy >= 0) & (yy < card_h)
    diag = (card_w - xx) + (card_h - yy)
    en_carta &= diag >= doblez

    bg = np.array(nota.color_fondo, dtype=np.float32)
    franja = np.array(nota.color_franja, dtype=np.float32)
    borde = np.clip(franja * 0.72, 0, 255)

    canvas[en_carta, :3] = bg
    canvas[en_carta, 3] = 246.0

    # Franja superior de color
    en_franja = en_carta & (yy < franja_h)
    canvas[en_franja, :3] = franja

    en_sep = en_carta & (yy >= franja_h) & (yy < franja_h + 2)
    canvas[en_sep, :3] = borde

    # Esquina inferior derecha doblada
    en_triangulo = en_carta & (xx >= card_w - doblez) & (yy >= card_h - doblez)
    en_triangulo &= (xx - (card_w - doblez)) + (yy - (card_h - doblez)) <= doblez
    canvas[en_triangulo, :3] = np.clip(franja * 0.92, 0, 255)

    # Borde exterior
    en_borde = en_carta & (
        (xx < 2) | (xx >= card_w - 2) | (yy < 2) | (yy >= card_h - 2) | ((diag >= doblez) & (diag < doblez + 2))
    )
    canvas[en_borde, :3] = borde

    # Punto decorativo en la franja
    cx, cy, cr = 24.0, franja_h * 0.5, 6.5
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    en_punto = dist2 <= cr * cr
    canvas[en_punto, :3] = np.array([34.0, 40.0, 52.0], dtype=np.float32)

    # Pinta titulo y texto sobre el papel
    masc_titulo = _renderizar_mascara_texto_gdi(
        ancho, alto, nota.categoria, (40, 11, card_w - 18, franja_h - 4), tam_fuente=22, negrita=True
    )
    masc_cuerpo = _renderizar_mascara_texto_gdi(
        ancho, alto, nota.texto, (22, franja_h + 14, card_w - 26, card_h - 14), tam_fuente=25, negrita=False
    )

    tinta_titulo = np.array([28.0, 33.0, 45.0], dtype=np.float32)
    tinta_cuerpo = np.array([35.0, 41.0, 54.0], dtype=np.float32)
    mascara_papel = en_carta.astype(np.float32)

    a_t = ((masc_titulo.astype(np.float32) / 255.0) * mascara_papel)[..., None]
    canvas[..., :3] = canvas[..., :3] * (1.0 - a_t) + tinta_titulo * a_t

    a_c = ((masc_cuerpo.astype(np.float32) / 255.0) * mascara_papel)[..., None]
    canvas[..., :3] = canvas[..., :3] * (1.0 - a_c) + tinta_cuerpo * a_c

    return np.clip(canvas, 0, 255).astype(np.uint8)


_VS_HUD = """#version 330 core
layout(location=0) in vec2 aPos;
layout(location=1) in vec2 aUV;
uniform mat4 uProj;
out vec2 vUV;
void main() {
    vUV = aUV;
    gl_Position = uProj * vec4(aPos, 0.0, 1.0);
}
"""

_FS_HUD = """#version 330 core
in vec2 vUV;
uniform sampler2D uTex;
uniform float uAlpha;
out vec4 FragColor;
void main() {
    vec4 tex = texture(uTex, vUV);
    FragColor = vec4(tex.rgb, tex.a * uAlpha);
}
"""


def _compilar_hud(vs_src: str, fs_src: str) -> int:
    def compilar(tipo: int, src: str) -> int:
        s = glCreateShader(tipo)
        glShaderSource(s, src)
        glCompileShader(s)
        if not glGetShaderiv(s, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(s).decode())
        return s

    prog = glCreateProgram()
    glAttachShader(prog, compilar(GL_VERTEX_SHADER, vs_src))
    glAttachShader(prog, compilar(GL_FRAGMENT_SHADER, fs_src))
    glLinkProgram(prog)
    if not glGetProgramiv(prog, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(prog).decode())
    return prog


class RenderizadorNotaPostit:
    """Dibuja la nota Post-it arriba a la derecha."""

    ANCHO_BASE = 246.0
    ALTO_BASE = 92.0
    MARGEN_DER = 16.0
    MARGEN_SUP = 16.0

    def __init__(self):
        self.prog = _compilar_hud(_VS_HUD, _FS_HUD)
        self.loc_proj = glGetUniformLocation(self.prog, "uProj")
        self.loc_tex = glGetUniformLocation(self.prog, "uTex")
        self.loc_alpha = glGetUniformLocation(self.prog, "uAlpha")

        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, 4 * 4 * 4, None, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, ctypes.c_void_p(8))

        self.tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)

        self._id_cache: str | None = None

    def _actualizar_textura(self, nota: NotaDesastre) -> None:
        if nota.id == self._id_cache:
            return
        img = _crear_imagen_postit(nota, ancho=492, alto=184)
        h, w, _ = img.shape
        glBindTexture(GL_TEXTURE_2D, self.tex)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, img)
        self._id_cache = nota.id

    def dibujar(self, ancho_pantalla: int, alto_pantalla: int, nota: NotaDesastre, progreso_entrada: float = 1.0) -> None:
        """Dibuja la nota en la esquina superior derecha."""
        if ancho_pantalla <= 0 or alto_pantalla <= 0:
            return

        self._actualizar_textura(nota)

        escala = max(0.75, min(1.30, min(ancho_pantalla / 1280.0, alto_pantalla / 720.0)))
        w_card = self.ANCHO_BASE * escala
        h_card = self.ALTO_BASE * escala
        margen_x = self.MARGEN_DER * escala
        margen_y = self.MARGEN_SUP * escala

        # Entra suavemente desde la derecha
        ease = 1.0 - (1.0 - max(0.0, min(1.0, progreso_entrada))) ** 3
        desplazamiento_x = (1.0 - ease) * 26.0 * escala

        x1 = float(ancho_pantalla) - margen_x + desplazamiento_x
        x0 = x1 - w_card
        y0 = margen_y
        y1 = y0 + h_card

        # Convierte pixeles de pantalla a coordenadas OpenGL
        proj = np.array([
            [2.0 / ancho_pantalla, 0.0, 0.0, -1.0],
            [0.0, -2.0 / alto_pantalla, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float32)

        verts = np.array([
            [x0, y0, 0.0, 0.0],
            [x1, y0, 1.0, 0.0],
            [x0, y1, 0.0, 1.0],
            [x1, y1, 1.0, 1.0],
        ], dtype=np.float32)

        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glUseProgram(self.prog)
        glUniformMatrix4fv(self.loc_proj, 1, GL_TRUE, proj)
        glUniform1i(self.loc_tex, 0)
        glUniform1f(self.loc_alpha, float(ease))

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.tex)

        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
