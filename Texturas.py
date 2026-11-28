"""Generador simple de texturas en memoria para el pabellon 3D.

Crea texturas continuas (sin cortes en los bordes) usando solo NumPy
y las sube a OpenGL. El canal alfa guarda la altura para dar relieve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OpenGL.GL import (
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_REPEAT,
    GL_RGBA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNSIGNED_BYTE,
    glBindTexture,
    glGenTextures,
    glGenerateMipmap,
    glTexImage2D,
    glTexParameteri,
)


@dataclass(frozen=True)
class ConfigMaterial:
    """Propiedades visuales de cada material del escenario."""

    nombre_tex: str
    escala: float = 1.0
    relieve: float = 0.25
    brillo: float = 0.10
    dureza: float = 24.0
    usar_color_malla: bool = True
    variacion_macro: float = 0.0
    es_vidrio: bool = False


def _ruido_suave(tam: int, celdas, rng: np.random.Generator) -> np.ndarray:
    """Crea ruido suave que se repite sin bordes visibles."""
    cy, cx = (celdas, celdas) if isinstance(celdas, int) else celdas
    grid = rng.random((cy, cx), dtype=np.float32)

    py = np.linspace(0.0, cy, tam, endpoint=False, dtype=np.float32)
    px = np.linspace(0.0, cx, tam, endpoint=False, dtype=np.float32)

    iy0 = np.floor(py).astype(np.int32) % cy
    ix0 = np.floor(px).astype(np.int32) % cx
    iy1 = (iy0 + 1) % cy
    ix1 = (ix0 + 1) % cx

    # Curva suave para evitar transiciones bruscas
    fy = py - np.floor(py)
    fx = px - np.floor(px)
    fy = (fy * fy * (3.0 - 2.0 * fy))[:, None]
    fx = (fx * fx * (3.0 - 2.0 * fx))[None, :]

    a = grid[iy0[:, None], ix0[None, :]]
    b = grid[iy0[:, None], ix1[None, :]]
    c = grid[iy1[:, None], ix0[None, :]]
    d = grid[iy1[:, None], ix1[None, :]]
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


def _fbm(tam: int, octavas, semilla: int, estirado=(1.0, 1.0)) -> np.ndarray:
    """Suma varias capas de ruido para formar detalles naturales."""
    rng = np.random.default_rng(semilla)
    total = np.zeros((tam, tam), dtype=np.float32)
    peso = 1.0
    suma = 0.0

    for n in octavas:
        cy = max(2, int(round(n * estirado[0])))
        cx = max(2, int(round(n * estirado[1])))
        total += _ruido_suave(tam, (cy, cx), rng) * peso
        suma += peso
        peso *= 0.5

    return total / suma


def _empaquetar_rgba(rgb: np.ndarray, altura: np.ndarray) -> np.ndarray:
    """Une color RGB (0..1) y mapa de altura (0..1) en imagen RGBA."""
    rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.float32)
    rgba[..., :3] = np.clip(rgb, 0.0, 1.0)
    rgba[..., 3] = np.clip(altura, 0.0, 1.0)
    return (rgba * 255.0).astype(np.uint8)


def _mezclar_colores(t: np.ndarray, c1, c2) -> np.ndarray:
    """Mezcla dos colores RGB segun el valor t (0..1)."""
    a = np.array(c1, dtype=np.float32)
    b = np.array(c2, dtype=np.float32)
    return a + (b - a) * t[..., None]


def _tex_cesped(tam: int = 256) -> np.ndarray:
    """Cesped natural con briznas cruzadas y parches de tono."""
    parches = _fbm(tam, (4, 8, 16), 101)
    briznas1 = _fbm(tam, (24, 48, 96), 102, estirado=(0.45, 2.2))
    briznas2 = _fbm(tam, (24, 48, 96), 103, estirado=(2.2, 0.45))
    grano = _fbm(tam, (64, 128), 104)

    mezcla = np.clip(0.32 * parches + 0.28 * briznas1 + 0.28 * briznas2 + 0.12 * grano, 0.0, 1.0)
    rgb = _mezclar_colores(mezcla, (0.18, 0.34, 0.14), (0.40, 0.57, 0.26))

    # Zonas sutiles de pasto seco o tierra
    seco = np.clip((0.38 - parches) * 1.8, 0.0, 0.38)[..., None]
    rgb = rgb * (1.0 - seco) + np.array([0.36, 0.41, 0.22], dtype=np.float32) * seco

    altura = 0.20 + 0.80 * (0.5 * briznas1 + 0.5 * briznas2)
    return _empaquetar_rgba(rgb, altura)


def _tex_concreto(tam: int = 256) -> np.ndarray:
    """Concreto arquitectonico con grano fino y juntas de losa."""
    nubes = _fbm(tam, (4, 8, 16), 201)
    arena = _fbm(tam, (32, 64, 128), 202)
    base = 0.65 + 0.08 * nubes + 0.08 * arena

    rgb = np.stack([base * 0.98, base, base * 1.03], axis=-1)
    altura = 0.45 + 0.25 * nubes + 0.30 * arena

    # Juntas suaves formando losas cuadradas
    yy, xx = np.mgrid[0:tam, 0:tam]
    paso = tam // 2
    junta = (xx % paso < 2) | (yy % paso < 2)
    rgb[junta] *= 0.78
    altura[junta] = 0.15
    return _empaquetar_rgba(rgb, altura)


def _tex_bloque(tam: int = 256) -> np.ndarray:
    """Bloques grises de escalera con mortero intercalado."""
    yy, xx = np.mgrid[0:tam, 0:tam]
    alto_b = tam // 4
    ancho_b = tam // 2

    fila = yy // alto_b
    x_movido = (xx + (fila % 2) * (ancho_b // 2)) % tam
    col = x_movido // ancho_b

    # Variacion leve de tono por cada bloque
    rng = np.random.default_rng(210)
    tonos = rng.uniform(0.90, 1.08, size=(4, 2)).astype(np.float32)
    tono_bloque = tonos[fila, col]

    grano = _fbm(tam, (16, 32, 64, 128), 211)
    val = (0.27 + 0.08 * grano) * tono_bloque
    rgb = np.stack([val * 0.94, val, val * 1.12], axis=-1)
    altura = 0.55 + 0.40 * grano

    # Lineas de mortero entre bloques
    mortero = (yy % alto_b < 3) | (x_movido % ancho_b < 3)
    rgb[mortero] = np.array([0.19, 0.20, 0.23], dtype=np.float32)
    altura[mortero] = 0.12
    return _empaquetar_rgba(rgb, altura)


def _tex_estuco(tam: int = 256) -> np.ndarray:
    """Textura neutra tipo estuco fino o pintura para muros."""
    suave = _fbm(tam, (8, 16, 32), 301)
    grano = _fbm(tam, (64, 128), 302)
    val = 0.90 + 0.04 * suave + 0.06 * grano
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.40 + 0.25 * suave + 0.35 * grano
    return _empaquetar_rgba(rgb, altura)


def _tex_porcelanato(tam: int = 256) -> np.ndarray:
    """Baldosas de porcelanato claro con vetas suaves y fragua."""
    yy, xx = np.mgrid[0:tam, 0:tam]
    paso = tam // 2
    tile_id = (yy // paso) * 2 + (xx // paso)
    variacion = np.array([0.985, 1.01, 1.00, 0.975], dtype=np.float32)[tile_id]

    onda = np.sin((xx * 0.03 + yy * 0.025) + 4.5 * _fbm(tam, (4, 8, 16), 401))
    veta = 0.5 + 0.5 * onda
    rgb = _mezclar_colores(veta, (0.83, 0.81, 0.77), (0.91, 0.89, 0.85)) * variacion[..., None]
    altura = 0.88 + 0.08 * veta

    fragua = (xx % paso < 2) | (yy % paso < 2)
    rgb[fragua] = np.array([0.69, 0.68, 0.65], dtype=np.float32)
    altura[fragua] = 0.20
    return _empaquetar_rgba(rgb, altura)


def _tex_terrazo(tam: int = 256) -> np.ndarray:
    """Piso terrazo con particulas minerales finas."""
    yy, xx = np.mgrid[0:tam, 0:tam]
    nube = _fbm(tam, (6, 12, 24), 501)
    base = 0.48 + 0.06 * nube
    rgb = np.stack([base * 0.96, base, base * 1.05], axis=-1)
    altura = np.full((tam, tam), 0.78, dtype=np.float32)

    # Piedritas minerales finas repartidas sin cortes en bordes
    rng = np.random.default_rng(502)
    colores_chip = (
        (0.70, 0.70, 0.68),
        (0.58, 0.60, 0.64),
        (0.32, 0.34, 0.38),
        (0.58, 0.53, 0.46),
    )
    for _ in range(340):
        cx = int(rng.integers(0, tam))
        cy = int(rng.integers(0, tam))
        radio = float(rng.uniform(1.0, 2.7))
        dx = np.abs(xx - cx)
        dy = np.abs(yy - cy)
        dx = np.minimum(dx, tam - dx)
        dy = np.minimum(dy, tam - dy)
        masc = (dx * dx + dy * dy) <= (radio * radio)
        color = colores_chip[int(rng.integers(0, len(colores_chip)))]
        rgb[masc] = np.array(color, dtype=np.float32)
        altura[masc] = 0.85

    paso = tam // 2
    fragua = (xx % paso < 2) | (yy % paso < 2)
    rgb[fragua] = np.array([0.39, 0.41, 0.44], dtype=np.float32)
    altura[fragua] = 0.25
    return _empaquetar_rgba(rgb, altura)


def _tex_antideslizante(tam: int = 256) -> np.ndarray:
    """Superficie acanalada antideslizante para gradas."""
    yy, _ = np.mgrid[0:tam, 0:tam]
    ranuras = 0.5 + 0.5 * np.sin(yy * (2.0 * np.pi * 16.0 / tam))
    grano = _fbm(tam, (32, 64), 601)
    val = 0.25 + 0.11 * ranuras + 0.06 * grano
    rgb = np.stack([val * 0.94, val * 0.98, val * 1.04], axis=-1)
    altura = 0.15 + 0.75 * ranuras + 0.10 * grano
    return _empaquetar_rgba(rgb, altura)


def _tex_azotea(tam: int = 256) -> np.ndarray:
    """Membrana impermeabilizante de azotea con uniones."""
    _, xx = np.mgrid[0:tam, 0:tam]
    grano = _fbm(tam, (16, 32, 64, 128), 651)
    val = 0.36 + 0.11 * grano
    rgb = np.stack([val * 0.96, val, val * 1.05], axis=-1)
    altura = 0.35 + 0.55 * grano

    solape = (xx % (tam // 2)) < 3
    rgb[solape] *= 0.84
    altura[solape] = 0.25
    return _empaquetar_rgba(rgb, altura)


def _tex_madera(
    tam: int,
    color_oscuro,
    color_claro,
    semilla: int,
    vertical: bool = False,
) -> np.ndarray:
    """Vetas de madera para puertas, pupitres y escritorio."""
    yy, xx = np.mgrid[0:tam, 0:tam]
    coord = xx if vertical else yy
    estirado = (0.35, 3.2) if vertical else (3.2, 0.35)

    fibra = _fbm(tam, (6, 12, 24, 48), semilla, estirado=estirado)
    onda_base = _fbm(tam, (4, 8, 16), semilla + 1, estirado=estirado)
    anillos = 0.5 + 0.5 * np.sin(coord * (2.0 * np.pi * 5.0 / tam) + 5.0 * onda_base)
    poros = _fbm(tam, (24, 64), semilla + 2, estirado=estirado)

    t = np.clip(0.55 * anillos + 0.35 * fibra + 0.10 * poros, 0.0, 1.0)
    rgb = _mezclar_colores(t, color_oscuro, color_claro)
    altura = 0.30 + 0.45 * anillos + 0.25 * poros
    return _empaquetar_rgba(rgb, altura)


def _tex_metal(tam: int = 256) -> np.ndarray:
    """Metal cepillado neutro para barandas, marcos y gabinetes."""
    cepillado = _fbm(tam, (8, 24, 64), 701, estirado=(3.5, 0.35))
    suave = _fbm(tam, (4, 8), 702)
    val = 0.84 + 0.10 * cepillado + 0.06 * suave
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.40 + 0.50 * cepillado
    return _empaquetar_rgba(rgb, altura)


def _tex_plastico(tam: int = 256) -> np.ndarray:
    """Plastico microtexturado para sillas y carcasa de proyector."""
    micro = _fbm(tam, (32, 64, 128), 801)
    suave = _fbm(tam, (6, 12), 802)
    val = 0.88 + 0.08 * micro + 0.04 * suave
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.30 + 0.65 * micro
    return _empaquetar_rgba(rgb, altura)


def _tex_pizarra(tam: int = 256) -> np.ndarray:
    """Superficie acrilica brillante para pizarras blancas."""
    brillo = _fbm(tam, (4, 8), 851)
    val = 0.96 + 0.04 * brillo
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.85 + 0.10 * brillo
    return _empaquetar_rgba(rgb, altura)


def _tex_led(tam: int = 256) -> np.ndarray:
    """Difusor suave con micropuntos para luminarias y senales."""
    yy, xx = np.mgrid[0:tam, 0:tam]
    patron = 0.5 + 0.5 * np.sin(xx * (2.0 * np.pi * 24.0 / tam)) * np.sin(yy * (2.0 * np.pi * 24.0 / tam))
    val = 0.90 + 0.10 * patron
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.70 + 0.25 * patron
    return _empaquetar_rgba(rgb, altura)


def _tex_vidrio(tam: int = 256) -> np.ndarray:
    """Vidrio limpio con leves reflejos verticales."""
    reflejo = _fbm(tam, (4, 12), 901, estirado=(0.4, 2.5))
    val = 0.90 + 0.10 * reflejo
    rgb = np.stack([val, val, val], axis=-1)
    altura = 0.90 + 0.08 * reflejo
    return _empaquetar_rgba(rgb, altura)


# Relacion entre cada material del archivo .npz y su textura/acabado
CONFIG_MATERIALES: dict[str, ConfigMaterial] = {
    "MAT_Cesped_Exterior": ConfigMaterial("cesped", escala=0.75, relieve=0.40, brillo=0.03, dureza=10.0, usar_color_malla=False, variacion_macro=0.18),
    "MAT_Concreto_Estructural": ConfigMaterial("concreto", escala=0.45, relieve=0.25, brillo=0.08, dureza=16.0, usar_color_malla=False, variacion_macro=0.06),
    "MAT_Bloque_Escalera_Gris": ConfigMaterial("bloque", escala=0.75, relieve=0.55, brillo=0.06, dureza=12.0, usar_color_malla=False),
    "MAT_Muro_Exterior_Crema": ConfigMaterial("estuco", escala=0.90, relieve=0.14, brillo=0.04, dureza=10.0),
    "MAT_Muro_Interior_Blanco": ConfigMaterial("estuco", escala=0.95, relieve=0.08, brillo=0.05, dureza=14.0),
    "MAT_Techo_Interior": ConfigMaterial("estuco", escala=0.80, relieve=0.08, brillo=0.04, dureza=12.0),
    "MAT_Acento_Amarillo_UPN": ConfigMaterial("estuco", escala=0.85, relieve=0.14, brillo=0.10, dureza=18.0),
    "MAT_Zona_Segura_Sismica": ConfigMaterial("estuco", escala=1.40, relieve=0.12, brillo=0.16, dureza=24.0),
    "MAT_Piso_Porcelanato_Aula": ConfigMaterial("porcelanato", escala=0.833, relieve=0.16, brillo=0.36, dureza=48.0, usar_color_malla=False),
    "MAT_Piso_Pasillo_Terrazo": ConfigMaterial("terrazo", escala=0.75, relieve=0.14, brillo=0.30, dureza=42.0, usar_color_malla=False),
    "MAT_Piso_Escalera_Antideslizante": ConfigMaterial("antideslizante", escala=1.60, relieve=0.60, brillo=0.12, dureza=20.0, usar_color_malla=False),
    "MAT_Losa_Azotea_Impermeable": ConfigMaterial("azotea", escala=0.50, relieve=0.35, brillo=0.08, dureza=16.0, usar_color_malla=False),
    "MAT_Madera_Puerta_Cedro": ConfigMaterial("madera_cedro", escala=0.85, relieve=0.32, brillo=0.18, dureza=28.0, usar_color_malla=False),
    "MAT_Melamina_Haya_Pupitre": ConfigMaterial("madera_haya", escala=1.40, relieve=0.18, brillo=0.24, dureza=36.0, usar_color_malla=False),
    "MAT_Melamina_Nogal_Docente": ConfigMaterial("madera_nogal", escala=1.10, relieve=0.18, brillo=0.25, dureza=38.0, usar_color_malla=False),
    "MAT_Metal_Baranda_Acero": ConfigMaterial("metal", escala=1.80, relieve=0.12, brillo=0.65, dureza=72.0),
    "MAT_Marco_Aluminio_Negro": ConfigMaterial("metal", escala=1.80, relieve=0.10, brillo=0.40, dureza=52.0),
    "MAT_Metal_Pintado_Negro": ConfigMaterial("metal", escala=2.00, relieve=0.12, brillo=0.26, dureza=34.0),
    "MAT_Rojo_Extintor_Gabinete": ConfigMaterial("metal", escala=1.60, relieve=0.10, brillo=0.50, dureza=56.0),
    "MAT_Silla_Polipropileno_Azul": ConfigMaterial("plastico", escala=2.40, relieve=0.20, brillo=0.30, dureza=34.0),
    "MAT_Silla_Ejecutiva_Negra": ConfigMaterial("plastico", escala=2.50, relieve=0.25, brillo=0.22, dureza=26.0),
    "MAT_Proyector_Carcasa": ConfigMaterial("plastico", escala=2.00, relieve=0.12, brillo=0.25, dureza=32.0),
    "MAT_Pizarra_Acrilica_Blanca": ConfigMaterial("pizarra", escala=0.70, relieve=0.04, brillo=0.55, dureza=64.0),
    "MAT_Luminaria_LED_Blanca": ConfigMaterial("led", escala=1.60, relieve=0.05, brillo=0.20, dureza=32.0),
    "MAT_Foco_Emergencia": ConfigMaterial("led", escala=2.50, relieve=0.05, brillo=0.25, dureza=36.0),
    "MAT_Senal_Evacuacion_Verde": ConfigMaterial("led", escala=2.20, relieve=0.05, brillo=0.30, dureza=40.0),
    "MAT_Lente_Proyector": ConfigMaterial("led", escala=3.00, relieve=0.02, brillo=0.75, dureza=96.0),
    "MAT_Vidrio_Ventana": ConfigMaterial("vidrio", escala=0.60, relieve=0.03, brillo=0.85, dureza=96.0, es_vidrio=True),
}

_CONFIG_POR_DEFECTO = ConfigMaterial("estuco", escala=0.80, relieve=0.20, brillo=0.10, dureza=20.0)


def _subir_textura_gl(imagen: np.ndarray) -> int:
    """Sube una imagen RGBA a la tarjeta grafica y crea sus mipmaps."""
    tex_id = glGenTextures(1)
    h, w, _ = imagen.shape
    glBindTexture(GL_TEXTURE_2D, tex_id)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, imagen)
    glGenerateMipmap(GL_TEXTURE_2D)
    return tex_id


class GestorTexturas:
    """Administra y entrega las texturas de todos los materiales del escenario."""

    def __init__(self, tam: int = 256):
        imagenes = {
            "cesped": _tex_cesped(tam),
            "concreto": _tex_concreto(tam),
            "bloque": _tex_bloque(tam),
            "estuco": _tex_estuco(tam),
            "porcelanato": _tex_porcelanato(tam),
            "terrazo": _tex_terrazo(tam),
            "antideslizante": _tex_antideslizante(tam),
            "azotea": _tex_azotea(tam),
            "madera_cedro": _tex_madera(tam, (0.27, 0.14, 0.06), (0.48, 0.27, 0.13), 710, vertical=True),
            "madera_haya": _tex_madera(tam, (0.64, 0.46, 0.28), (0.83, 0.66, 0.44), 720, vertical=False),
            "madera_nogal": _tex_madera(tam, (0.19, 0.11, 0.06), (0.37, 0.23, 0.13), 730, vertical=False),
            "metal": _tex_metal(tam),
            "plastico": _tex_plastico(tam),
            "pizarra": _tex_pizarra(tam),
            "led": _tex_led(tam),
            "vidrio": _tex_vidrio(tam),
        }
        self.texturas = {nombre: _subir_textura_gl(img) for nombre, img in imagenes.items()}

    def obtener_material(self, nombre_material: str, color_base: np.ndarray):
        """Devuelve (id_textura, color_final, config) para dibujar una malla."""
        cfg = CONFIG_MATERIALES.get(nombre_material, _CONFIG_POR_DEFECTO)
        tex_id = self.texturas[cfg.nombre_tex]

        if cfg.usar_color_malla:
            color_final = color_base
        else:
            # Conserva la transparencia original pero deja el color completo a la textura
            color_final = np.array([1.0, 1.0, 1.0, float(color_base[3])], dtype=np.float32)

        return tex_id, color_final, cfg
