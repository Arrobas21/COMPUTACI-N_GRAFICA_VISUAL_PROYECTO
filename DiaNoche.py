"""Modulo simple de dia y noche (sol, luna y estrellas)."""
from __future__ import annotations

import ctypes
import math
import os
import random
from dataclasses import dataclass

import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_COMPILE_STATUS,
    GL_DEPTH_TEST,
    GL_FALSE,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_LINK_STATUS,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POINTS,
    GL_PROGRAM_POINT_SIZE,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_TRIANGLE_STRIP,
    GL_TRUE,
    GL_VERTEX_SHADER,
    glAttachShader,
    glBindBuffer,
    glBindVertexArray,
    glBlendFunc,
    glBufferData,
    glCompileShader,
    glCreateProgram,
    glCreateShader,
    glDepthMask,
    glDisable,
    glDrawArrays,
    glEnable,
    glEnableVertexAttribArray,
    glGenBuffers,
    glGenVertexArrays,
    glGetProgramInfoLog,
    glGetProgramiv,
    glGetShaderInfoLog,
    glGetShaderiv,
    glGetUniformLocation,
    glLinkProgram,
    glShaderSource,
    glUniform4fv,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
)


def _normalizar(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-8 else (0.0, 1.0, 0.0)


@dataclass(frozen=True)
class IluminacionDiaNoche:
    """Colores de cielo y luz para dia o noche."""

    estado: str
    es_dia: bool
    dir_luz: tuple[float, float, float]
    color_luz: tuple[float, float, float]
    amb_suelo: tuple[float, float, float]
    amb_cielo: tuple[float, float, float]
    cielo: tuple[float, float, float]


# Configuracion fija para el modo Dia (con sol) y el modo Noche (con luna y estrellas)
_LUZ_DIA = IluminacionDiaNoche(
    estado="Día",
    es_dia=True,
    dir_luz=_normalizar((0.4, 0.8, 0.45)),
    color_luz=(0.85, 0.81, 0.72),
    amb_suelo=(0.30, 0.28, 0.26),
    amb_cielo=(0.45, 0.52, 0.62),
    cielo=(0.62, 0.74, 0.88),
)

_LUZ_NOCHE = IluminacionDiaNoche(
    estado="Noche",
    es_dia=False,
    dir_luz=_normalizar((-0.3, 0.8, 0.4)),
    color_luz=(0.30, 0.38, 0.58),
    amb_suelo=(0.11, 0.12, 0.18),
    amb_cielo=(0.18, 0.22, 0.34),
    cielo=(0.04, 0.06, 0.14),
)

_POS_SOL = _normalizar((-0.58, 0.40, -0.70))
_POS_LUNA = _normalizar((-0.56, 0.42, -0.70))


class SistemaDiaNoche:
    """Elige al azar entre dia o noche al momento de spawnear."""

    def __init__(self, estado_inicial: str | None = None):
        eleccion = (estado_inicial or os.environ.get("DIA_NOCHE", "")).strip().lower()
        if eleccion in ("dia", "día"):
            self.es_dia = True
        elif eleccion == "noche":
            self.es_dia = False
        else:
            # Al iniciar elige al azar dia o noche
            self.es_dia = random.choice((True, False))

    @property
    def nombre_estado(self) -> str:
        return "Día" if self.es_dia else "Noche"

    def alternar(self) -> str:
        """Cambia entre dia y noche."""
        self.es_dia = not self.es_dia
        return self.nombre_estado

    def obtener_iluminacion(self) -> IluminacionDiaNoche:
        """Devuelve la luz y color de cielo del modo actual."""
        return _LUZ_DIA if self.es_dia else _LUZ_NOCHE


_VS_ASTRO = """#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec2 aUV;
uniform mat4 uVP;
out vec2 vUV;
void main() {
    vUV = aUV;
    gl_Position = uVP * vec4(aPos, 1.0);
}
"""

_FS_ASTRO = """#version 330 core
in vec2 vUV;
uniform vec4 uColor;
out vec4 FragColor;
void main() {
    float r = length(vUV);
    if (r > 1.0) discard;
    float borde = smoothstep(1.0, 0.78, r);
    FragColor = vec4(uColor.rgb, uColor.a * borde);
}
"""

_VS_ESTRELLAS = """#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
void main() {
    gl_Position = uVP * vec4(aPos, 1.0);
    gl_PointSize = 2.6;
}
"""

_FS_ESTRELLAS = """#version 330 core
out vec4 FragColor;
void main() {
    vec2 c = gl_PointCoord - vec2(0.5);
    if (dot(c, c) > 0.25) discard;
    FragColor = vec4(0.95, 0.97, 1.0, 0.92);
}
"""


def _compilar_programa(vs_src: str, fs_src: str) -> int:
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


class RenderizadorCielo:
    """Dibuja el sol de dia, o la luna y las estrellas de noche."""

    def __init__(self, num_estrellas: int = 180):
        self.prog_astro = _compilar_programa(_VS_ASTRO, _FS_ASTRO)
        self.loc_vp_astro = glGetUniformLocation(self.prog_astro, "uVP")
        self.loc_color_astro = glGetUniformLocation(self.prog_astro, "uColor")

        self.prog_estrellas = _compilar_programa(_VS_ESTRELLAS, _FS_ESTRELLAS)
        self.loc_vp_est = glGetUniformLocation(self.prog_estrellas, "uVP")

        # Cuadro para dibujar el sol o la luna
        self.vao_astro = glGenVertexArrays(1)
        self.vbo_astro = glGenBuffers(1)
        glBindVertexArray(self.vao_astro)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_astro)
        glBufferData(GL_ARRAY_BUFFER, 4 * 5 * 4, None, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 20, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 20, ctypes.c_void_p(12))

        # Puntos fijos de estrellas en el cielo
        rng = random.Random(2026)
        estrellas = []
        for _ in range(num_estrellas):
            az = rng.uniform(0.0, 2.0 * math.pi)
            el = rng.uniform(0.05, math.pi * 0.48)
            r = 140.0
            x = r * math.cos(el) * math.cos(az)
            y = r * math.sin(el)
            z = r * math.cos(el) * math.sin(az)
            estrellas.append([x, y, z])

        arr_est = np.array(estrellas, dtype=np.float32)
        self.num_estrellas = len(arr_est)
        self.vao_est = glGenVertexArrays(1)
        self.vbo_est = glGenBuffers(1)
        glBindVertexArray(self.vao_est)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_est)
        glBufferData(GL_ARRAY_BUFFER, arr_est.nbytes, arr_est, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, ctypes.c_void_p(0))

    def _dibujar_astro(
        self,
        vp_cielo: np.ndarray,
        direccion: tuple[float, float, float],
        radio: float,
        color: tuple[float, float, float, float],
    ) -> None:
        d = np.array(direccion, dtype=np.float32)
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(d[1]) > 0.98 else np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(ref, d)
        right /= np.linalg.norm(right)
        up = np.cross(d, right)

        centro = d * 120.0
        verts = np.array(
            [
                [*(centro + right * (sx * radio) + up * (sy * radio)), sx, sy]
                for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))
            ],
            dtype=np.float32,
        )

        glUseProgram(self.prog_astro)
        glUniformMatrix4fv(self.loc_vp_astro, 1, GL_TRUE, vp_cielo)
        glUniform4fv(self.loc_color_astro, 1, np.array(color, dtype=np.float32))

        glBindVertexArray(self.vao_astro)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_astro)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4)

    def dibujar(self, vp_cielo: np.ndarray, ilum: IluminacionDiaNoche) -> None:
        """Dibuja el sol si es de dia, o estrellas y luna si es de noche."""
        glDisable(GL_DEPTH_TEST)
        glDepthMask(GL_FALSE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        if ilum.es_dia:
            # Dibuja el sol
            self._dibujar_astro(vp_cielo, _POS_SOL, radio=7.5, color=(1.0, 0.95, 0.72, 1.0))
        else:
            # Dibuja las estrellas
            glEnable(GL_PROGRAM_POINT_SIZE)
            glUseProgram(self.prog_estrellas)
            glUniformMatrix4fv(self.loc_vp_est, 1, GL_TRUE, vp_cielo)
            glBindVertexArray(self.vao_est)
            glDrawArrays(GL_POINTS, 0, self.num_estrellas)
            glDisable(GL_PROGRAM_POINT_SIZE)

            # Dibuja la luna
            self._dibujar_astro(vp_cielo, _POS_LUNA, radio=6.0, color=(0.93, 0.95, 1.0, 1.0))

        glDisable(GL_BLEND)
        glDepthMask(GL_TRUE)
        glEnable(GL_DEPTH_TEST)
