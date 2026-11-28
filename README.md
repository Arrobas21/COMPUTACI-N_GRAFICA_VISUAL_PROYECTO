# Simulador 3D de evacuación universitaria

Proyecto en Python, PyOpenGL y Blender. **Un único punto de entrada:** `main.py`.

## Estructura

```text
SimuladorFinal/
├── main.py                  # Entrada principal: cámara, física y renderizado
├── ejecutador.bat           # Ejecutar en Windows
├── Spawns.py                # Selección del aula inicial
├── DiaNoche.py              # Iluminación de día y noche
├── NotasDesastre.py         # Mensajes de seguridad en pantalla
├── RutasEvacuacion.py       # Cálculo de rutas y flechas dinámicas
├── Texturas.py              # Texturas procedurales para los materiales
├── validar_rutas.py         # Comprobación numérica de rutas
├── requirements.txt
├── assets/
│   ├── pabellon_final.npz
│   ├── colisiones_final.npz
│   └── suelos_final.npz
├── blender/
│   └── PabellonDisenoFinal.blend
└── tools/
    ├── export_blend.py
    ├── export_colisiones.py
    └── export_suelos.py
```

## Ejecutar

Desde CMD en esta carpeta:

```bat
python -m pip install -r requirements.txt
python validar_rutas.py
python main.py
```

También puedes ejecutar `ejecutador.bat` en Windows. `Spawns.py` se importa desde `main.py`, **no** es otra entrada principal.

## Controles

WASD: desplazamiento · Shift: correr · Mouse: cámara · F1: modo alambre · F2: día/noche · F3: flechas · N: otra nota · Esc: salir.

## Archivos de Blender

El proyecto Blender se organiza bajo `blender/`. Los scripts `tools/export_*.py` se ejecutan con Blender y necesitan que se les indique como argumento la ruta al `.blend` cuando se ejecutan por consola; los archivos NPZ existentes ya están exportados. No es necesario volver a exportar para probar el simulador.

## Nota sobre evacuación

El destino `RUTA_DESTINO` predeterminado (`13.5,0,5.5`) es **provisional**. Es una posición alcanzable según la geometría, pero no una zona segura formalmente validada.

## Reorganización

Esta distribución elimina la segunda carpeta `SimuladorFinal/SimuladorFinal/`, que contenía un `main.py` y datos antiguos. No se han reescrito los cálculos de navegación, física o iluminación: `main.py` y los módulos de flechas proceden del parche previamente probado por el usuario; el resto de los módulos proviene del ZIP aportado.

**No se ha modificado tu repositorio GitHub directamente.** Para incorporarlo, crea una rama y copia los archivos de esta carpeta organizada a la raíz del repositorio, comprueba el funcionamiento y confirma los cambios antes de fusionarlos.
