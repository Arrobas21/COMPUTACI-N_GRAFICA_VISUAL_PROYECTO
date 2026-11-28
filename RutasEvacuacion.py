"""Rutas de evacuación sobre suelos reales + colisiones del pabellón.

Solo usa los datos exportados por Blender. No modifica la física del jugador.
El punto exterior incluido es PROVISIONAL, pendiente de validación del plan
institucional de evacuación.
"""
from __future__ import annotations

from collections import defaultdict
import heapq
import math
import os

import numpy as np


class NavegadorEvacuacion:
    """Campo de distancias hacia un destino, calculado una vez con Dijkstra.

    Rejilla 3D: dos puntos con el mismo X/Z pero distinto piso son nodos
    distintos; solo se conecta una diferencia de altura <= 0.23 m por paso.
    Esto permite seguir peldaños sin teletransportarse entre plantas.
    """

    PASO = 0.24  # menor que la huella de los peldaños (0.36 m)
    RADIO = 0.30
    ALTO_CUERPO = 1.80
    DESNIVEL_ENLACE = 0.231

    def __init__(self, triangulos: np.ndarray, nombres: np.ndarray,
                 cajas: np.ndarray, destino=(13.5, 0.0, 5.5)):
        self.tri = np.asarray(triangulos, dtype=np.float32)
        self.nombres = np.asarray(nombres)
        self.cajas = np.asarray(cajas, dtype=np.float32)
        if self.tri.ndim != 3 or self.tri.shape[1:] != (3, 3):
            raise ValueError("Los suelos deben tener forma (N,3,3)")
        if len(self.tri) != len(self.nombres):
            raise ValueError("Los triángulos y sus nombres no coinciden")
        if self.cajas.ndim != 2 or self.cajas.shape[1] != 6:
            raise ValueError("Las colisiones deben tener forma (N,6)")

        self.x0 = math.floor(float(self.tri[:, :, 0].min()))
        self.z0 = math.floor(float(self.tri[:, :, 2].min()))
        self._indice_colisiones = self._indexar_colisiones()
        self.nodos = self._rasterizar_suelos()
        self.por_celda = defaultdict(list)
        for clave in self.nodos:
            self.por_celda[clave[:2]].append(clave)

        self.destino_solicitado = tuple(float(v) for v in destino)
        self.destino_nodo = self.nodo_cercano(self.destino_solicitado, 1.0, radio_celdas=5)
        if self.destino_nodo is None:
            raise ValueError("No se encontró suelo libre cerca del destino exterior")
        if math.dist(self.nodos[self.destino_nodo], self.destino_solicitado) > 1.25:
            raise ValueError("El destino exterior no coincide con una superficie transitable")
        self.destino = self.nodos[self.destino_nodo]
        self.distancias, self.siguiente = self._calcular_campo()
        if len(self.distancias) < 200:
            raise ValueError("El destino no está conectado con el pabellón")

    def _indexar_colisiones(self):
        """Índice horizontal de cajas. Se consultan solo celdas de 1 metro."""
        indice = defaultdict(list)
        for i, b in enumerate(self.cajas):
            xmin = math.floor(float(b[0] - self.RADIO))
            xmax = math.floor(float(b[3] + self.RADIO))
            zmin = math.floor(float(b[2] - self.RADIO))
            zmax = math.floor(float(b[5] + self.RADIO))
            for ix in range(xmin, xmax + 1):
                for iz in range(zmin, zmax + 1):
                    indice[(ix, iz)].append(i)
        return indice

    def _hay_obstaculo(self, p):
        """Mismo criterio horizontal círculo/AABB que usa main.py."""
        x, y, z = p  # y=suelo, no altura de ojos
        indices = self._indice_colisiones.get((math.floor(x), math.floor(z)))
        if not indices:
            return False
        b = self.cajas[indices]
        m = ((b[:, 1] < y + self.ALTO_CUERPO) & (b[:, 4] > y + 0.10)
             & (b[:, 0] < x + self.RADIO) & (b[:, 3] > x - self.RADIO)
             & (b[:, 2] < z + self.RADIO) & (b[:, 5] > z - self.RADIO))
        b = b[m]
        if not len(b):
            return False
        qx = np.clip(x, b[:, 0], b[:, 3])
        qz = np.clip(z, b[:, 2], b[:, 5])
        return bool(np.any((x-qx)**2 + (z-qz)**2 < self.RADIO**2))

    def _rasterizar_suelos(self):
        puntos = {}
        # No permitir que el terreno exterior genere un suelo falso debajo
        # del pabellón. La losa y los peldaños reales son la única navegación
        # válida en la huella del edificio.
        footprint = (0.0, 32.0, -7.6, 2.8)
        for tri, nombre in zip(self.tri, self.nombres):
            a, b, c = tri
            xmin, xmax = float(min(tri[:, 0])), float(max(tri[:, 0]))
            zmin, zmax = float(min(tri[:, 2])), float(max(tri[:, 2]))
            ix0 = math.ceil((xmin - self.x0) / self.PASO - 1e-5)
            ix1 = math.floor((xmax - self.x0) / self.PASO + 1e-5)
            iz0 = math.ceil((zmin - self.z0) / self.PASO - 1e-5)
            iz1 = math.floor((zmax - self.z0) / self.PASO + 1e-5)
            den = ((b[2]-c[2])*(a[0]-c[0]) + (c[0]-b[0])*(a[2]-c[2]))
            if abs(float(den)) < 1e-8:
                continue
            es_terreno = "terreno" in str(nombre).lower()
            for ix in range(ix0, ix1 + 1):
                x = self.x0 + ix * self.PASO
                for iz in range(iz0, iz1 + 1):
                    z = self.z0 + iz * self.PASO
                    if (es_terreno and footprint[0] <= x <= footprint[1]
                            and footprint[2] <= z <= footprint[3]):
                        continue
                    u = ((b[2]-c[2])*(x-c[0]) + (c[0]-b[0])*(z-c[2])) / den
                    v = ((c[2]-a[2])*(x-c[0]) + (a[0]-c[0])*(z-c[2])) / den
                    w = 1.0-u-v
                    if min(u, v, w) < -1e-5:
                        continue
                    y = float(u*a[1] + v*b[1] + w*c[1])
                    clave = (ix, iz, round(y, 2))
                    puntos[clave] = (x, y, z)
        return {clave: p for clave, p in puntos.items() if not self._hay_obstaculo(p)}

    def nodo_cercano(self, posicion, tolerancia_y=0.70, radio_celdas=4):
        x, y, z = (float(v) for v in posicion)  # y = suelo
        ix = round((x-self.x0)/self.PASO)
        iz = round((z-self.z0)/self.PASO)
        mejor = (float("inf"), None)
        for dx in range(-radio_celdas, radio_celdas+1):
            for dz in range(-radio_celdas, radio_celdas+1):
                for clave in self.por_celda.get((ix+dx, iz+dz), ()):  # piso correcto
                    p = self.nodos[clave]
                    des = abs(y-p[1])
                    if des > tolerancia_y:
                        continue
                    dis = math.hypot(x-p[0], z-p[2]) + 1.6*des
                    if dis < mejor[0]:
                        mejor = (dis, clave)
        return mejor[1]

    def _vecinos(self, clave):
        ix, iz, _ = clave
        p = self.nodos[clave]
        for dx, dz in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            for vecino in self.por_celda.get((ix+dx, iz+dz), ()):
                q = self.nodos[vecino]
                if abs(q[1]-p[1]) > self.DESNIVEL_ENLACE:
                    continue
                if dx and dz:
                    # No cortar esquinas atravesando diagonales de paredes.
                    if not any(abs(self.nodos[k][1]-p[1]) <= self.DESNIVEL_ENLACE
                               for k in self.por_celda.get((ix+dx, iz), ())):
                        continue
                    if not any(abs(self.nodos[k][1]-p[1]) <= self.DESNIVEL_ENLACE
                               for k in self.por_celda.get((ix, iz+dz), ())):
                        continue
                mitad = tuple((a+b)/2.0 for a,b in zip(p,q))
                if self._hay_obstaculo(mitad):
                    continue
                yield vecino, math.dist(p,q)

    def _calcular_campo(self):
        dist = {self.destino_nodo: 0.0}
        proximo = {}
        heap = [(0.0, self.destino_nodo)]
        while heap:
            d, clave = heapq.heappop(heap)
            if d > dist[clave] + 1e-8:
                continue
            for vecino, coste in self._vecinos(clave):
                nd = d+coste
                if nd < dist.get(vecino, float('inf'))-1e-8:
                    dist[vecino] = nd
                    proximo[vecino] = clave
                    heapq.heappush(heap, (nd, vecino))
        return dist, proximo

    def ruta_desde(self, posicion_pies, limite_nodos=1200):
        """Retorna lista de (x,y,z) desde la posición actual hasta el destino."""
        clave = self.nodo_cercano(posicion_pies)
        if clave is None or clave not in self.distancias:
            return []
        ruta = []
        for _ in range(limite_nodos):
            ruta.append(self.nodos[clave])
            if clave == self.destino_nodo:
                return ruta
            clave = self.siguiente.get(clave)
            if clave is None:
                return []
        return []

    def distancia_restante(self, posicion_pies):
        clave = self.nodo_cercano(posicion_pies)
        return self.distancias.get(clave) if clave is not None else None


def configurar_destino():
    """Permite sustituir el punto exterior provisional mediante RUTA_DESTINO=x,y,z."""
    dato = os.environ.get("RUTA_DESTINO", "").strip()
    if not dato:
        return (13.5, 0.0, 5.5)
    try:
        partes = tuple(float(v.strip()) for v in dato.split(","))
        if len(partes) != 3:
            raise ValueError("Se necesitan X,Y,Z")
        return partes
    except ValueError as exc:
        raise ValueError("RUTA_DESTINO debe ser X,Y,Z (ej. 13.5,0,5.5)") from exc


class RenderizadorFlechas:
    """Un solo VAO/VBO, un solo dibujo por frame, sin transparencia."""

    VERTEX = """#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uVP;
void main() { gl_Position = uVP * vec4(aPos, 1.0); }
"""
    FRAGMENT = """#version 330 core
uniform vec4 uColor;
out vec4 FragColor;
void main() { FragColor = uColor; }
"""

    def __init__(self, navegador: NavegadorEvacuacion):
        # Importación diferida: la navegación también se puede probar sin GPU.
        from OpenGL.GL import (
            GL_ARRAY_BUFFER, GL_COMPILE_STATUS, GL_DYNAMIC_DRAW, GL_FALSE,
            GL_FLOAT, GL_FRAGMENT_SHADER, GL_LINK_STATUS, GL_TRIANGLES,
            GL_TRUE, GL_VERTEX_SHADER, glAttachShader, glBindBuffer,
            glBindVertexArray, glBufferData, glCompileShader, glCreateProgram,
            glCreateShader, glDrawArrays, glEnableVertexAttribArray,
            glGenBuffers, glGenVertexArrays, glGetProgramInfoLog,
            glGetProgramiv, glGetShaderInfoLog, glGetShaderiv,
            glGetUniformLocation, glLinkProgram, glShaderSource,
            glUniform4fv, glUniformMatrix4fv, glUseProgram,
            glVertexAttribPointer,
        )
        import ctypes
        self.gl = {
            "GL_ARRAY_BUFFER": GL_ARRAY_BUFFER,
            "GL_DYNAMIC_DRAW": GL_DYNAMIC_DRAW,
            "GL_TRIANGLES": GL_TRIANGLES,
            "GL_FLOAT": GL_FLOAT,
            "GL_FALSE": GL_FALSE,
            "GL_TRUE": GL_TRUE,
            "bindbuffer": glBindBuffer,
            "bindvao": glBindVertexArray,
            "bufferdata": glBufferData,
            "drawarrays": glDrawArrays,
            "uniform_matrix": glUniformMatrix4fv,
            "uniform_color": glUniform4fv,
            "use_program": glUseProgram,
        }
        def compilar(tipo, fuente):
            shader = glCreateShader(tipo)
            glShaderSource(shader, fuente)
            glCompileShader(shader)
            if not glGetShaderiv(shader, GL_COMPILE_STATUS):
                raise RuntimeError(glGetShaderInfoLog(shader).decode(errors="replace"))
            return shader
        programa = glCreateProgram()
        glAttachShader(programa, compilar(GL_VERTEX_SHADER, self.VERTEX))
        glAttachShader(programa, compilar(GL_FRAGMENT_SHADER, self.FRAGMENT))
        glLinkProgram(programa)
        if not glGetProgramiv(programa, GL_LINK_STATUS):
            raise RuntimeError(glGetProgramInfoLog(programa).decode(errors="replace"))
        self.programa = programa
        self.loc_vp = glGetUniformLocation(programa, "uVP")
        self.loc_color = glGetUniformLocation(programa, "uColor")
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, 0, None, GL_DYNAMIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, ctypes.c_void_p(0))

        self.nav = navegador
        self.visible = True
        self.num_vertices = 0
        self._clave_anterior = None
        self._ultimo_aviso = False

    @staticmethod
    def _triangulo(a, b, c):
        return [a, b, c]

    def _geometria(self, ruta, pos_pies):
        if len(ruta) < 2:
            return np.zeros((0, 3), dtype=np.float32)
        p = np.asarray(ruta, dtype=np.float32)
        # Mostrar las flechas solo por delante del jugador, a distancia moderada.
        avance = 0.0
        siguiente_flecha = 0.8
        vertices = []
        longitud_max = 18.0
        max_flechas = 18
        for i in range(1, len(p)):
            anterior, actual = p[i-1], p[i]
            avance += float(np.linalg.norm(actual-anterior))
            if avance < siguiente_flecha:
                continue
            if avance > longitud_max or len(vertices)//9 >= max_flechas:
                break
            siguiente_flecha += 1.10
            if abs(float(actual[1]-pos_pies[1])) > 3.2:
                continue
            # En una esquina, orientar la flecha al próximo segmento transitado.
            objetivo = p[min(i+2, len(p)-1)]
            dx, dz = float(objetivo[0]-actual[0]), float(objetivo[2]-actual[2])
            norma = math.hypot(dx,dz)
            if norma < 1e-6:
                dx,dz = float(actual[0]-anterior[0]),float(actual[2]-anterior[2])
                norma = math.hypot(dx,dz)
            if norma < 1e-6:
                continue
            dx/=norma; dz/=norma
            nx,nz = -dz,dx
            centro = np.array([float(actual[0]),float(actual[1])+0.065,float(actual[2])],dtype=np.float32)
            def q(longitud, lado):
                return (centro + np.array([dx*longitud+nx*lado, 0.0,
                                           dz*longitud+nz*lado], dtype=np.float32)).tolist()
            # Flecha = rectángulo de cuerpo + punta triangular (3 triángulos).
            a,b,c,d=q(-.28,-.085),q(-.28,.085),q(.04,-.085),q(.04,.085)
            punta=q(.34,0.)
            vertices.extend(self._triangulo(a,b,c))
            vertices.extend(self._triangulo(b,d,c))
            vertices.extend(self._triangulo(q(-.015,-.20),q(-.015,.20),punta))
        return np.ascontiguousarray(vertices, dtype=np.float32).reshape(-1,3)

    def actualizar(self, posicion_ojos):
        if not self.visible:
            return
        pies = (float(posicion_ojos[0]), float(posicion_ojos[1])-1.70,
                float(posicion_ojos[2]))
        clave = self.nav.nodo_cercano(pies)
        if clave == self._clave_anterior:
            return
        self._clave_anterior = clave
        ruta = self.nav.ruta_desde(pies)
        if not ruta and not self._ultimo_aviso:
            print("AVISO FLECHAS: fuera de un recorrido conectado; no se dibujan indicaciones.")
            self._ultimo_aviso = True
        elif ruta:
            self._ultimo_aviso = False
        verts = self._geometria(ruta, pies)
        self.num_vertices = len(verts)
        self.gl["bindbuffer"](self.gl["GL_ARRAY_BUFFER"], self.vbo)
        self.gl["bufferdata"](self.gl["GL_ARRAY_BUFFER"], verts.nbytes,
                              verts if len(verts) else None, self.gl["GL_DYNAMIC_DRAW"])

    def alternar(self):
        self.visible = not self.visible
        if self.visible:
            self._clave_anterior = None  # recalcular la malla al reactivar
        return self.visible

    def dibujar(self, vp):
        if not self.visible or self.num_vertices == 0:
            return
        self.gl["use_program"](self.programa)
        self.gl["uniform_matrix"](self.loc_vp, 1, self.gl["GL_TRUE"], vp)
        self.gl["uniform_color"](self.loc_color, 1,
                                 np.array((0.06, 1.0, 0.28, 1.0), dtype=np.float32))
        self.gl["bindvao"](self.vao)
        self.gl["drawarrays"](self.gl["GL_TRIANGLES"], 0, self.num_vertices)
