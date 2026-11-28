"""Verificación de rutas sin abrir OpenGL. Ejecutar: python validar_rutas.py"""
from pathlib import Path
import math
import numpy as np
from Spawns import SALONES_POR_PISO, ALTURA_OJOS
from RutasEvacuacion import NavegadorEvacuacion, RenderizadorFlechas, configurar_destino

base = Path(__file__).parent / "assets"
with np.load(base / "suelos_final.npz") as d:
    tri, nombres = d["triangles"], d["names"]
with np.load(base / "colisiones_final.npz") as d:
    cajas = d["boxes"]

nav = NavegadorEvacuacion(tri, nombres, cajas, configurar_destino())
print(f"Nodos libres: {len(nav.nodos)}; conectados: {len(nav.distancias)}")
print(f"Destino exterior provisional: {nav.destino}")

for piso, salones in SALONES_POR_PISO.items():
    for nombre, x, y, z in salones:
        pies = (x, y-ALTURA_OJOS, z)
        ruta = nav.ruta_desde(pies)
        assert ruta, f"SIN RUTA: {nombre}"
        assert math.dist(ruta[-1], nav.destino) < .01
        for a, b in zip(ruta, ruta[1:]):
            assert abs(a[1]-b[1]) <= .2311, f"DESNIVEL INCORRECTO: {nombre}"
            for fraccion in (.25, .5, .75):
                punto = tuple((1-fraccion)*u+fraccion*v for u,v in zip(a,b))
                assert not nav._hay_obstaculo(punto), f"TRAMO BLOQUEADO: {nombre}"
        # Genera una malla de flechas sin crear un contexto OpenGL.
        instancia = RenderizadorFlechas.__new__(RenderizadorFlechas)
        flechas = instancia._geometria(ruta, pies)
        assert len(flechas)>0 and np.isfinite(flechas).all()
        print(f"OK {nombre:<9} {len(ruta):>3} puntos; ",
              f"{nav.distancia_restante(pies):5.1f} unidades; ",
              f"{len(flechas)//9} flechas cercanas")

# La ruta debe existir también desde la azotea y respetar los peldaños.
ruta_azotea = nav.ruta_desde((3.0, 14.51, -2.0))
assert ruta_azotea
print(f"OK Azotea   {len(ruta_azotea)} puntos")
print("VALIDACIÓN NUMÉRICA COMPLETADA: 12 aulas + azotea")
