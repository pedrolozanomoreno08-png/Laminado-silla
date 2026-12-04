# Laminado Studio — instrucciones para Claude Code

Programa de escritorio (Python + Qt) que reproduce el flujo de trabajo de un software de
diseño de laminados composite tipo Fibersim, con nombre e interfaz propios (no copiar marcas
ni interfaz literal). Caso de demostración: casco de silla de montar a caballo, solo tejido
preimpregnado. Idioma de la interfaz, el código y la documentación: **español**.

## Requisitos del usuario
- Programa de escritorio con interfaz gráfica (Windows es el destino; .exe con PyInstaller).
- Geometría desde **proyecto de Ansys (.wbpz)**; también .dat/.cdb/.rst, STEP/IGES (gmsh) y STL.
- Funciones imprescindibles: **producibilidad interactiva**, **estrategias de drapeado**,
  **ply book y salidas**, **darts y empalmes**. Objetivo: todas las funciones de Fibersim.
- Muy preciso.

## Pila
Python ≥3.11, numpy, scipy, PySide6, pyvista + pyvistaqt (vista 3D), matplotlib (vista 2D e
imágenes del ply book), ezdxf, shapely, reportlab, xlsxwriter, pyyaml, gmsh (opcional, STEP),
ansys-mapdl-reader (opcional, .rst), pytest, pyinstaller.

## Estado (v1.0.0, todo implementado y probado)
- `geom/` malla, punto más cercano, fast marching (exacto en bordes rectos), cortes por nivel,
  rendijas de darts, superficie extendida.
- `ansys/` lector .wbpz/.dat/.cdb/.rst/STEP/STL con selecciones y unidades.
- `drapeado/` red cinemática (geodésica, plano, proyección, curva de semilla), mínima energía
  (LM con jacobiano analítico en ∇u, ∇v), darts manuales/automáticos con relajación, empalmes.
- `modelo/` materiales, rosetas, contornos (desfase/exceso), capas, secuencias, núcleos, CLT,
  core sample, espesores, proyecto .lam.
- `salidas/` DXF, anidado (ráster + FFT), láser, ply book PDF, Excel, tablas ACP, `todo.py`.
- `gui/` ventana Qt + VTK con picado por clic derecho; `python -m laminado --demo`.
- 34 pruebas pytest (incluye archivos Ansys reales, CLT de libro, empalmes); CI en GitHub compila
  el .exe de Windows (artefacto LaminadoStudio-windows).
- `verificacion/`: esfera analítica, invariancias, archivos Ansys reales, class40, salidas,
  recorrido completo de la interfaz (`recorrido_gui.py`) y regresión de ejemplos
  (`regresion_ejemplos.py`).
- Empalmes: cada trozo conexo es una pieza; piezas redrapeadas desde su centro (geodésica si la
  capa usa curva); empalmes por cizalla aceptados sólo si reducen el área roja y no dejan retales.
- Laminado con espesor: cada capa se drapea sobre la superficie desplazada por el espesor de las
  capas y núcleos que tiene debajo (rampas de terminación y chaflanes); `sentido_laminado` ±1
  (molde macho/hembra); exacto en semicilindro (ancho plano π(R+k·e)); salida superficie_laminado.stl.
- `modelo/cobertura.py`: cobertura completa automática con parches producibles (regiones por tubo,
  relleno voraz, migas absorbidas, roseta por eje local); modo de color «Cobertura (nº de capas)».
  `exceso_borde` (contorno): la selección sigue por la superficie extendida en bordes libres (sin
  rendijas en esquinas suavizadas). Modo `completar`: relanzar sobre una secuencia existente sólo
  cubre lo que falta; comprobación final con el tejido real y parche de cierre en cada hueco
  (con darts si sale rojo).
  Ejemplo: cuadro de bicicleta completo (4 secuencias, 556 parches; hueco residual ≤0,72 mm² en
  astillas de malla; 31 parches pequeños en rojo en los nudos = 0,13 % del área, ~235 mm² sobre
  límite; todas las capas con patrón de corte; ~2 h de cálculo por secuencia).
- Pieza que la red no alcanza / energía plegada: arranque desde aplanado conformal (LSCM) orientado
  con la dirección de la capa (antes el patrón plano de algunos parches pequeños era un punto).
- `patronaje/` (dic 2026): **patrones de corte por secciones**, sin capas (menú Patrones, Ctrl+P).
  `secciones.py` corte plano–triángulo exacto y eje del tubo (punto fijo: centroide de la sección
  perpendicular sobre el eje; llega al borde por bisección). `desarrollo.py` medias secciones (línea de
  partición = extremos en t×a, suavizada), rejilla a igual arco y desarrollo por mínimos cuadrados de
  longitudes (arco exacto a lo ancho, cuerda corregida por curvatura en el resto). `patrones.py` valida
  cada trozo (error de sección, cizalla y diferencia de forma con el tejido simulado a 0°/45° sobre el
  tubo entero) y corta por la mediana de la deformación; variantes por orientación si sólo falla la forma.
  `libres.py` uniones/resto (desarrollo por aristas, corte por planos, contorno suavizado) y
  `patronar_molde`. `salidas.py` DXF, Excel/CSV de precisión y PDF. Cono: arco a 0,05 mm del analítico.
  **Estilo taller** (por defecto, referencia BE CARBON): tubos envolventes (`particion_tubos=False`, costura con
  solape `margen`), cada nudo = componente sin cubrir entera asignada por voto a su zona, con brazos de
  `solape_union`=30 mm sobre los tubos y partida en las dos conchas; solape 20 mm entre piezas de unión; la
  diferencia de forma en uniones sólo se informa (`forma_en_uniones=False`). Detalles no laminables
  (`bordes_de_recorte`: bordes con radio <4 mm y resaltes con curvatura gaussiana concentrada) se excluyen.
  Cuadro del usuario (STEP MDGRZ): tubos = 11 patrones fabricables (cizalla máx. 27°); versiones v1…v9 en
  `/home/claude/modelo_usuario/trabajo/` (scripts de ejecución por zonas reanudables en el scratchpad).
  **Estilo referencia** (v13, el que pidió el usuario): `solo_desarrollo=True` — la pieza es el desarrollo
  geométrico (tipo flat wrap de ACP), sólo se divide si el desarrollo se solapa; deformación y cizalla del
  desarrollo se informan (p98), no se rechazan. Nudos: una pieza grande por mitad con brazos de 40 mm. Cuadro:
  71 piezas (v10b, con simulación del tejido ≤35°: 97 piezas). `cache_resolver` = cálculo reanudable.
- Piezas grandes y planas: red limitada a ~200 000 nodos donde la curvatura lo permite (en class40
  la cizalla pico local baja de 27° a 20°; el área sobre aviso sigue en ~0 %).

## Pendiente / mejoras posibles
- Cobertura: menos parches en los nudos (ahora se fuerzan parches pequeños, algunos de pocos mm²,
  y 31 quedan en rojo) y menos tiempo (~2 h por secuencia en la bici).
- Validar con el .wbpz real del usuario y su ficha de tejido; probar el .exe en Windows.
- Importación en ACP de las tablas de fibra (paso manual, sin probar).

## Notas de entorno
- Las pruebas de interfaz sin pantalla: `xvfb-run -a -s "-screen 0 1400x900x24" python ...`
  (no usar QT_QPA_PLATFORM=offscreen con VTK).
- Commits en español, pequeños y frecuentes.
