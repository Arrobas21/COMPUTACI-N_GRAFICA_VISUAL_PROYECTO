"""Simulador de desastre 3D - escenario del Pabellon Universitario (OpenGL 3.3 core).
Controles: WASD mover, mouse mirar, SHIFT correr, F1 wireframe, F2 dia/noche, F3 flechas, N siguiente nota, ESC salir."""
import ctypes
import math
import os
import struct
import sys
import zlib
from pathlib import Path

import glfw
import numpy as np
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COMPILE_STATUS,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FALSE,
    GL_FILL,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_FRONT_AND_BACK,
    GL_LINE,
    GL_LINK_STATUS,
    GL_MULTISAMPLE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGB,
    GL_SRC_ALPHA,
    GL_STATIC_DRAW,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TRIANGLES,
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
    glClear,
    glClearColor,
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
    glPolygonMode,
    glReadPixels,
    glShaderSource,
    glUniform1f,
    glUniform1i,
    glUniform3fv,
    glUniform4fv,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
    glViewport,
)  # noqa: F401

from DiaNoche import RenderizadorCielo, SistemaDiaNoche
from NotasDesastre import GestorNotasDesastre, RenderizadorNotaPostit
from RutasEvacuacion import NavegadorEvacuacion, RenderizadorFlechas, configurar_destino
from Texturas import GestorTexturas

ASSETS = Path(__file__).parent / "assets" / "pabellon_final.npz"
COLISIONES_ASSETS = (
    Path(__file__).parent / "assets" / "colisiones_final.npz"
)

SUELOS_ASSETS = Path(__file__).parent / "assets" / "suelos_final.npz"
ALTURA_OJOS = 1.70
ALTURA_PERSONA = 1.70
RADIO_PERSONA = 0.30
ALTURA_ESCALON = 0.32        # Altura máxima que sube en un paso
GRAVEDAD = 17.0              # Unidades/s²
VELOCIDAD_CAIDA_MAX = 25.0
SUELO_EXTERIOR = -0.10        # Coincide con make_ground()

VS = """#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
uniform mat4 uVP;
out vec3 vN; out vec3 vP;
void main(){ vN = aNormal; vP = aPos; gl_Position = uVP * vec4(aPos, 1.0); }
"""
FS = """#version 330 core
in vec3 vN; in vec3 vP;
uniform vec4 uColor; uniform float uEmit; uniform vec3 uSun; uniform vec3 uEye;
uniform vec3 uSunColor; uniform vec3 uAmbGround; uniform vec3 uAmbSky; uniform vec3 uSkyColor;
uniform sampler2D uTex;
uniform float uTexScale; uniform float uBump; uniform float uSpec; uniform float uShininess;
uniform float uMacro; uniform float uEsVidrio;
out vec4 FragColor;

// Aplica la textura en cualquier cara segun hacia donde mire (triplanar)
vec4 muestreo_triplanar(vec3 p, vec3 n, float escala, out vec3 grad_relieve) {
    vec3 w = max(abs(n) - 0.2, 0.0);
    w = pow(w, vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-5);

    vec4 tx = texture(uTex, p.zy * escala);
    vec4 ty = texture(uTex, p.xz * escala);
    vec4 tz = texture(uTex, p.xy * escala);
    vec4 color_tex = tx * w.x + ty * w.y + tz * w.z;

    // Calcula el relieve comparando el canal alfa con los pixeles vecinos
    float paso = 1.0 / 256.0;
    grad_relieve = vec3(0.0);
    if (abs(n.y) >= abs(n.x) && abs(n.y) >= abs(n.z)) {
        float hx = texture(uTex, p.xz * escala + vec2(paso, 0.0)).a - ty.a;
        float hz = texture(uTex, p.xz * escala + vec2(0.0, paso)).a - ty.a;
        grad_relieve = vec3(hx, 0.0, hz);
    } else if (abs(n.x) >= abs(n.z)) {
        float hz = texture(uTex, p.zy * escala + vec2(paso, 0.0)).a - tx.a;
        float hy = texture(uTex, p.zy * escala + vec2(0.0, paso)).a - tx.a;
        grad_relieve = vec3(0.0, hy, hz);
    } else {
        float hx = texture(uTex, p.xy * escala + vec2(paso, 0.0)).a - tz.a;
        float hy = texture(uTex, p.xy * escala + vec2(0.0, paso)).a - tz.a;
        grad_relieve = vec3(hx, hy, 0.0);
    }
    return color_tex;
}

void main(){
    vec3 n = normalize(vN);
    if(!gl_FrontFacing) n = -n;

    // 1. Color y relieve desde la textura
    vec3 grad = vec3(0.0);
    vec4 tex = muestreo_triplanar(vP, n, uTexScale, grad);

    // Variacion suave a gran escala para evitar que el pasto o piso se vea repetido
    if (uMacro > 0.0) {
        vec4 tex_lejos = texture(uTex, vP.xz * (uTexScale * 0.23) + vec2(0.37, 0.71));
        float onda = 1.0 + uMacro * (sin(vP.x * 0.19 + vP.z * 0.13) * 0.5 + (tex_lejos.a - 0.5));
        tex.rgb *= clamp(onda, 0.80, 1.20);
    }

    // Inclina un poco la normal para dar sensacion de profundidad al material
    grad = clamp(grad - n * dot(grad, n), vec3(-0.35), vec3(0.35));
    vec3 n_relieve = normalize(n - grad * (uBump * 6.0));

    // 2. Luz del sol, luz ambiental del cielo y rebote suave en techos
    float diff = max(dot(n_relieve, uSun), 0.0);
    float hemi = 0.5 + 0.5 * n_relieve.y;
    float rebote = max(-n.y, 0.0) * 0.30;
    vec3 amb = mix(uAmbGround, uAmbSky, hemi) + uAmbSky * rebote;

    vec3 base = uColor.rgb * tex.rgb;
    vec3 col = base * (amb + uSunColor * diff);

    // 3. Brillo segun el tipo de material (piso pulido, metal, madera, etc.)
    vec3 V = normalize(uEye - vP);
    vec3 H = normalize(uSun + V);
    float spec = pow(max(dot(n_relieve, H), 0.0), uShininess) * uSpec;
    float fresnel = pow(1.0 - max(dot(n_relieve, V), 0.0), 4.0);
    col += uSunColor * spec + uSkyColor * (fresnel * uSpec * 0.35);

    // Materiales con luz propia (focos LED y senales verdes)
    col = mix(col, base, uEmit);

    // Reflejo ligero en ventanas de vidrio
    float alpha = uColor.a;
    if (uEsVidrio > 0.5) {
        col = mix(col, uSkyColor * 0.85 + vec3(0.15), fresnel * 0.55);
        alpha = mix(alpha * 0.78, min(0.82, alpha + 0.35), fresnel);
    }

    // 4. Niebla suave a lo lejos
    float d = length(vP - uEye);
    col = mix(col, uSkyColor, clamp((d - 80.0) / 220.0, 0.0, 0.85));
    FragColor = vec4(col, alpha);
}
"""


def compile_program():
    def sh(kind, src):
        s = glCreateShader(kind)
        glShaderSource(s, src)
        glCompileShader(s)
        if not glGetShaderiv(s, GL_COMPILE_STATUS):
            raise RuntimeError(glGetShaderInfoLog(s).decode())
        return s
    p = glCreateProgram()
    glAttachShader(p, sh(GL_VERTEX_SHADER, VS))
    glAttachShader(p, sh(GL_FRAGMENT_SHADER, FS))
    glLinkProgram(p)
    if not glGetProgramiv(p, GL_LINK_STATUS):
        raise RuntimeError(glGetProgramInfoLog(p).decode())
    return p


class Mesh:
    def __init__(self, verts, color, emit, nombre=""):
        self.count = len(verts)
        self.color, self.emit = color, emit
        self.nombre = nombre
        self.vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, verts.nbytes, verts, GL_STATIC_DRAW)
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, ctypes.c_void_p(12))

    def draw(self):
        glBindVertexArray(self.vao)
        glDrawArrays(GL_TRIANGLES, 0, self.count)


def load_scene():
    data = np.load(ASSETS)
    opaque, glass = [], []
    techos = []
    for k in data.files:
        if k.startswith("_c_"):
            continue
        c = data["_c_" + k]
        verts = np.ascontiguousarray(data[k])

        # Las caras inferiores de las losas de piso son techos: darles acabado liso de techo
        if k in ("MAT_Piso_Porcelanato_Aula", "MAT_Piso_Pasillo_Terrazo"):
            tris = verts.reshape(-1, 3, 6)
            es_techo = tris[:, 0, 4] < -0.5
            if np.any(es_techo):
                techos.append(tris[es_techo].reshape(-1, 6))
                verts = np.ascontiguousarray(tris[~es_techo].reshape(-1, 6))

        if len(verts) == 0:
            continue
        m = Mesh(verts, c[:4], c[4], nombre=k)
        (glass if c[3] < 0.99 else opaque).append(m)

    if techos:
        color_techo = np.array([0.84, 0.85, 0.87, 1.0], np.float32)
        opaque.append(Mesh(np.ascontiguousarray(np.vstack(techos)), color_techo, 0.0, nombre="MAT_Techo_Interior"))
    return opaque, glass


def make_ground(size=400.0):
    y = -0.1
    v = [(-size, y, -size), (-size, y, size), (size, y, size), (-size, y, -size), (size, y, size), (size, y, -size)]
    arr = np.array([[*p, 0, 1, 0] for p in v], np.float32)
    return Mesh(arr, np.array([0.33, 0.50, 0.28, 1.0], np.float32), 0.0, nombre="MAT_Cesped_Exterior")


def perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2)
    m = np.zeros((4, 4), np.float32)
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = (far + near) / (near - far), 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def look_dir(eye, d):
    f = d / np.linalg.norm(d)
    s = np.cross(f, [0, 1, 0]); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.identity(4, np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ eye, -u @ eye, f @ eye
    return m


def save_png(path, w, h):
    raw = glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE)
    rows = np.frombuffer(raw, np.uint8).reshape(h, w * 3)[::-1]
    data = b"".join(b"\x00" + r.tobytes() for r in rows)
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))

def cargar_colisiones():
    with np.load(COLISIONES_ASSETS) as datos:
        cajas = datos["boxes"].copy()

    print("Obstáculos cargados:", len(cajas))
    return cajas


def hay_colision(posicion, cajas, radio=0.30):
    x, y, z = posicion

    pies = y - 1.60
    cabeza = y + 0.10

    # 1. Filtrar obstáculos por altura
    filtro_y = (
        (cajas[:, 1] < cabeza) &
        (cajas[:, 4] > pies)
    )

    # 2. Descartar cajas demasiado alejadas
    filtro_x = (
        (cajas[:, 0] < x + radio) &
        (cajas[:, 3] > x - radio)
    )

    filtro_z = (
        (cajas[:, 2] < z + radio) &
        (cajas[:, 5] > z - radio)
    )

    cercanas = cajas[filtro_y & filtro_x & filtro_z]

    if len(cercanas) == 0:
        return False

    # 3. Calcular distancias a las cajas cercanas
    cerca_x = np.clip(
        x, cercanas[:, 0], cercanas[:, 3]
    )

    cerca_z = np.clip(
        z, cercanas[:, 2], cercanas[:, 5]
    )

    dx = x - cerca_x
    dz = z - cerca_z

    # 4. Comprobar si alguna caja colisiona
    return bool(np.any(
        dx * dx + dz * dz < radio * radio
    ))



def cargar_suelos():
    """Lee triángulos exportados de Blender: forma (N,3,3), Y hacia arriba."""
    with np.load(SUELOS_ASSETS) as datos:
        tri = np.asarray(datos["triangles"], dtype=np.float32)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3):
        raise ValueError("suelos_final.npz necesita triangles con forma (N, 3, 3)")
    print("Triángulos de suelo cargados:", len(tri))
    return tri


def altura_superficie(x, z, pies, triangulos, paso_max=ALTURA_ESCALON):
    """Altura alcanzable más alta bajo x,z, sin saltar entre niveles.

    Usa coordenadas baricéntricas para hallar la altura sobre cada triángulo.
    No selecciona suelos más altos que los pies + paso_max.
    """
    mejor = None
    for tri in triangulos:
        a, b, c = tri
        # Rechazo rápido por límites 2D.
        if not (min(a[0], b[0], c[0]) - 1e-5 <= x <= max(a[0], b[0], c[0]) + 1e-5):
            continue
        if not (min(a[2], b[2], c[2]) - 1e-5 <= z <= max(a[2], b[2], c[2]) + 1e-5):
            continue
        den = ((b[2] - c[2]) * (a[0] - c[0])
               + (c[0] - b[0]) * (a[2] - c[2]))
        if abs(float(den)) < 1e-8:
            continue
        u = ((b[2] - c[2]) * (x - c[0])
             + (c[0] - b[0]) * (z - c[2])) / den
        v = ((c[2] - a[2]) * (x - c[0])
             + (a[0] - c[0]) * (z - c[2])) / den
        w = 1.0 - u - v
        if min(u, v, w) < -1e-5:
            continue
        alto = float(u * a[1] + v * b[1] + w * c[1])
        if alto <= pies + paso_max + 1e-4 and (mejor is None or alto > mejor):
            mejor = alto

    # La plataforma verde exterior dibujada con make_ground() está a -0.1.
    # Solo es un soporte de emergencia si no hay suelo exportado encima.
    if mejor is None and pies >= SUELO_EXTERIOR - paso_max:
        mejor = SUELO_EXTERIOR
    return mejor


def main():
    shot = os.environ.get("SHOT")

    # Seleccionar punto de inicio (spawn)
    spawn_inicial = None
    if not shot:
        try:
            from Spawns import mostrar_menu_spawns
            spawn_inicial = mostrar_menu_spawns()
        except Exception as error:
            print(f"Aviso: No se pudo abrir el menu de spawns ({error}). Usando posicion por defecto.")

    if not glfw.init():
        sys.exit("No se pudo iniciar GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.SAMPLES, 4)

    # Sistema de dia y noche aleatorio al momento de spawnear
    sistema_dia_noche = SistemaDiaNoche()
    estado_dia_prev = sistema_dia_noche.nombre_estado
    info_salon = None

    # Titulo de la ventana con el salon seleccionado y el momento del dia
    titulo_base = "Simulador Desastre 3D - Pabellon"
    if spawn_inicial:
        posicion, yaw_inicio, pitch_inicio, info_salon = spawn_inicial
        titulo_base = (
            f"Simulador Desastre 3D - Pabellon "
            f"[{info_salon.get('piso', '')} - {info_salon.get('aula', '')}]"
        )
    titulo_ventana = f"{titulo_base} ({estado_dia_prev})"

    win = glfw.create_window(
        1280, 720,
        titulo_ventana,
        None, None
    )

    if not win:
        glfw.terminate()
        sys.exit("No se pudo crear la ventana OpenGL 3.3")

    glfw.make_context_current(win)
    glfw.swap_interval(1)
    glfw.set_input_mode(win, glfw.CURSOR, glfw.CURSOR_DISABLED)

    # Preparar el escenario y sus texturas
    prog = compile_program()
    gestor_texturas = GestorTexturas()
    cielo = RenderizadorCielo()
    hud_notas = RenderizadorNotaPostit()
    opaque, glass = load_scene()
    ground = make_ground()
    colisiones = cargar_colisiones()
    suelos = cargar_suelos()

    loc = {
        n: glGetUniformLocation(prog, n)
        for n in (
            "uVP", "uColor", "uEmit", "uSun", "uEye",
            "uSunColor", "uAmbGround", "uAmbSky", "uSkyColor",
            "uTex", "uTexScale", "uBump", "uSpec", "uShininess",
            "uMacro", "uEsVidrio",
        )
    }

    glEnable(GL_DEPTH_TEST)
    glEnable(GL_MULTISAMPLE)

    # Posición inicial del jugador
    if spawn_inicial:
        posicion, yaw_inicio, pitch_inicio, info_salon = spawn_inicial
        eye = np.array(posicion, np.float32)
        velocidad_y = 0.0
        yaw = float(yaw_inicio)
        pitch = float(pitch_inicio)
        print(f"Spawn seleccionado: {info_salon.get('descripcion', 'Punto de inicio')}")
    else:
        eye = np.array([0.0, 1.7, 26.0], np.float32)
        eye[1] = SUELO_EXTERIOR + ALTURA_OJOS
        velocidad_y = 0.0
        yaw = -90.0
        pitch = -2.0

    if shot:
        shot, pos, yaw, pitch = shot.split(";")
        eye = np.array(
            [float(c) for c in pos.split(",")],
            np.float32
        )
        yaw, pitch = float(yaw), float(pitch)

    print(f"Ciclo inicial al spawnear: {sistema_dia_noche.nombre_estado}")
    gestor_notas = GestorNotasDesastre(posicion_inicial=eye, info_spawn=info_salon)

    # FLECHAS DE EVACUACIÓN: rutas sobre suelos reales y cajas exportadas.
    # El destino exterior es provisional y debe validarse como zona segura.
    flechas = None
    try:
        with np.load(SUELOS_ASSETS) as datos_suelo:
            nombres_suelo = datos_suelo["names"].copy()
        navegador = NavegadorEvacuacion(
            suelos, nombres_suelo, colisiones,
            destino=configurar_destino(),
        )
        flechas = RenderizadorFlechas(navegador)
        print(f"Rutas: {len(navegador.distancias)} nodos conectados al exterior")
        print(f"Destino exterior provisional: {navegador.destino}")
        dist = navegador.distancia_restante(
            (float(eye[0]), float(eye[1])-ALTURA_OJOS, float(eye[2]))
        )
        if dist is not None:
            print(f"Recorrido estimado desde el spawn: {dist:.1f} unidades")
        print("Flechas de evacuación: activas (F3 para ocultarlas/mostrarlas)")
    except Exception as error:
        # Mantener navegable el simulador si las rutas no se pueden construir.
        print(f"AVISO: las flechas no pudieron inicializarse: {error}")

    frames = 0
    last = glfw.get_time()

    mx = None
    my = None

    wire = False
    f1_prev = False
    f2_prev = False
    n_prev = False
    f3_prev = False

    # Bucle principal del simulador
    while (
        not glfw.window_should_close(win)
        and glfw.get_key(win, glfw.KEY_ESCAPE) != glfw.PRESS
    ):

        now = glfw.get_time()
        dt = min(now - last, 0.1)
        last = now

        glfw.poll_events()

        # ---------------------------------
        # 1. MOVIMIENTO DE LA CÁMARA
        # ---------------------------------

        x, y = glfw.get_cursor_pos(win)

        if mx is not None and not shot:
            yaw += (x - mx) * 0.1
            pitch = max(
                -89.0,
                min(89.0, pitch - (y - my) * 0.1)
            )

        mx, my = x, y

        fwd = np.array([
            math.cos(math.radians(yaw))
            * math.cos(math.radians(pitch)),

            math.sin(math.radians(pitch)),

            math.sin(math.radians(yaw))
            * math.cos(math.radians(pitch))
        ], np.float32)

        flat = np.array(
            [fwd[0], 0, fwd[2]],
            np.float32
        )

        flat /= np.linalg.norm(flat)

        right = np.cross(
            flat, [0, 1, 0]
        ).astype(np.float32)

        # ---------------------------------
        # 2. CONTROLES DEL JUGADOR
        # ---------------------------------

        k = lambda key: (
            glfw.get_key(win, key) == glfw.PRESS
        )

        v = np.zeros(3, np.float32)

        if k(glfw.KEY_W):
            v += flat

        if k(glfw.KEY_S):
            v -= flat

        if k(glfw.KEY_D):
            v += right

        if k(glfw.KEY_A):
            v -= right

        # ---------------------------------
        # 3. VELOCIDAD DEL JUGADOR
        # ---------------------------------

        speed = (
            9.0 if k(glfw.KEY_LEFT_SHIFT)
            else 4.0
        )

        # Evitar mayor velocidad diagonal
        magnitud = np.linalg.norm(v)

        if magnitud > 1.0:
            v /= magnitud

        movimiento = v * speed * dt

        # Movimiento fraccionado, con resolución independiente por eje.
        # Una subida de escalón solo se autoriza si la altura está cerca
        # del suelo actual y no se invade una caja de colisión.
        distancia = max(abs(float(movimiento[0])), abs(float(movimiento[2])))
        pasos = max(1, math.ceil(distancia / 0.07))
        paso = movimiento / pasos

        for _ in range(pasos):
            for eje in (0, 2):
                candidato = eye.copy()
                candidato[eje] += paso[eje]

                pies_actuales = float(eye[1] - ALTURA_OJOS)
                suelo_nuevo = altura_superficie(
                    float(candidato[0]), float(candidato[2]),
                    pies_actuales, suelos, paso_max=1.0
                )

                # Un escalón demasiado alto es un obstáculo, no un teletransporte.
                if (suelo_nuevo is not None
                        and suelo_nuevo - pies_actuales > ALTURA_ESCALON + 1e-4):
                    continue
                if suelo_nuevo is not None and suelo_nuevo > pies_actuales:
                    candidato[1] = suelo_nuevo + ALTURA_OJOS
                # Prohibir colisiones usando altura que tendría el jugador.
                if not hay_colision(candidato, colisiones):
                    eye[:] = candidato
                    if suelo_nuevo is not None and suelo_nuevo >= pies_actuales:
                        velocidad_y = 0.0

        # Física vertical: apoyar los pies si hay suelo bajo ellos;
        # de lo contrario aplicar caída sin atravesar la plataforma.
        pies_actuales = float(eye[1] - ALTURA_OJOS)
        suelo = altura_superficie(
            float(eye[0]), float(eye[2]), pies_actuales, suelos
        )
        if suelo is not None and pies_actuales <= suelo + 0.015 and velocidad_y <= 0:
            eye[1] = suelo + ALTURA_OJOS
            velocidad_y = 0.0
        else:
            velocidad_y = max(velocidad_y - GRAVEDAD * dt, -VELOCIDAD_CAIDA_MAX)
            pies_siguientes = pies_actuales + velocidad_y * dt
            if suelo is not None and pies_siguientes <= suelo:
                eye[1] = suelo + ALTURA_OJOS
                velocidad_y = 0.0
            else:
                eye[1] = pies_siguientes + ALTURA_OJOS

        # ---------------------------------
        # 5. MODO WIREFRAME, DIA/NOCHE Y NOTAS
        # ---------------------------------

        f1 = k(glfw.KEY_F1)
        if f1 and not f1_prev:
            wire = not wire
        f1_prev = f1

        f2 = k(glfw.KEY_F2)
        if f2 and not f2_prev:
            sistema_dia_noche.alternar()
        f2_prev = f2

        tecla_n = k(glfw.KEY_N)
        if tecla_n and not n_prev:
            gestor_notas.siguiente_nota()
        n_prev = tecla_n

        ilum = sistema_dia_noche.obtener_iluminacion()
        if ilum.estado != estado_dia_prev:
            estado_dia_prev = ilum.estado
            glfw.set_window_title(win, f"{titulo_base} ({estado_dia_prev})")

        gestor_notas.actualizar(dt, eye)

        # F3 muestra/oculta flechas. La ruta se actualiza al desplazarse.
        f3 = k(glfw.KEY_F3)
        if flechas is not None:
            if f3 and not f3_prev:
                print("Flechas visibles:" if flechas.alternar() else "Flechas ocultas")
            flechas.actualizar(eye)
        f3_prev = f3

        # ---------------------------------
        # 6. CONFIGURACIÓN DEL RENDERIZADO
        # ---------------------------------

        w, h = glfw.get_framebuffer_size(win)

        glViewport(0, 0, w, max(h, 1))
        glClearColor(ilum.cielo[0], ilum.cielo[1], ilum.cielo[2], 1.0)
        glClear(
            GL_COLOR_BUFFER_BIT |
            GL_DEPTH_BUFFER_BIT
        )

        proj = perspective(70, w / max(h, 1), 0.1, 600)
        vp_cielo = proj @ look_dir(np.zeros(3, np.float32), fwd)
        vp = proj @ look_dir(eye, fwd)

        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        cielo.dibujar(vp_cielo, ilum)

        glPolygonMode(
            GL_FRONT_AND_BACK,
            GL_LINE if wire else GL_FILL
        )

        glUseProgram(prog)

        glUniformMatrix4fv(
            loc["uVP"], 1, GL_TRUE, vp
        )

        glUniform3fv(
            loc["uSun"], 1, np.array(ilum.dir_luz, np.float32)
        )

        glUniform3fv(
            loc["uEye"], 1, eye
        )

        glUniform3fv(
            loc["uSunColor"], 1, np.array(ilum.color_luz, np.float32)
        )

        glUniform3fv(
            loc["uAmbGround"], 1, np.array(ilum.amb_suelo, np.float32)
        )

        glUniform3fv(
            loc["uAmbSky"], 1, np.array(ilum.amb_cielo, np.float32)
        )

        glUniform3fv(
            loc["uSkyColor"], 1, np.array(ilum.cielo, np.float32)
        )

        # ---------------------------------
        # 7. DIBUJAR LOS OBJETOS CON TEXTURA
        # ---------------------------------

        glActiveTexture(GL_TEXTURE0)
        glUniform1i(loc["uTex"], 0)
        tex_actual = None

        def draw(m):
            nonlocal tex_actual
            tex_id, color_final, cfg = gestor_texturas.obtener_material(m.nombre, m.color)
            if tex_id != tex_actual:
                glBindTexture(GL_TEXTURE_2D, tex_id)
                tex_actual = tex_id

            glUniform4fv(loc["uColor"], 1, color_final)
            glUniform1f(loc["uEmit"], m.emit)
            glUniform1f(loc["uTexScale"], cfg.escala)
            glUniform1f(loc["uBump"], cfg.relieve)
            glUniform1f(loc["uSpec"], cfg.brillo)
            glUniform1f(loc["uShininess"], cfg.dureza)
            glUniform1f(loc["uMacro"], cfg.variacion_macro)
            glUniform1f(loc["uEsVidrio"], 1.0 if cfg.es_vidrio else 0.0)
            m.draw()

        draw(ground)

        # Objetos opacos
        for m in opaque:
            draw(m)

        # Objetos transparentes
        glEnable(GL_BLEND)

        glBlendFunc(
            GL_SRC_ALPHA,
            GL_ONE_MINUS_SRC_ALPHA
        )

        glDepthMask(GL_FALSE)

        for m in glass:
            draw(m)

        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

        # Flechas verdes sobre la geometría del suelo, antes del HUD 2D.
        # Siempre rellenas, incluso si F1 activa el modo wireframe.
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        if flechas is not None:
            flechas.dibujar(vp)

        # Dibujar nota Post-it en la esquina superior derecha siempre rellena
        glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
        hud_notas.dibujar(
            w, h,
            gestor_notas.nota_actual,
            1.0 if shot else gestor_notas.progreso_entrada,
        )

        glfw.swap_buffers(win)

        frames += 1

        # Captura automática opcional
        if shot and frames == 3:
            save_png(shot, w, h)
            break

    glfw.terminate()



if __name__ == "__main__":
    main()
