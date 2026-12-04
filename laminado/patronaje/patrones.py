"""Patrones de corte por secciones para zonas tubulares de un molde.

Para cada zona (Named Selection tubular):
  eje → estaciones → medias secciones por cada mitad del molde → desarrollo plano.
Cada trozo se valida:
  * desarrollo: residuo de longitudes y deformación de celda (σ1, σ2);
  * tejido: simulación cinemática sobre la superficie del propio trozo a cada orientación pedida
    (0°, 45°…): cizalla máxima frente al aviso del material y diferencia de forma (mm) entre el
    patrón por secciones y el patrón que sale de la simulación (tras alinearlos).
Si un trozo no cumple, se corta por una sección (corte recto perpendicular al eje) y se repite
con cada mitad; los trozos consecutivos solapan ``solape`` mm."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geom.malla import TriMesh
from .desarrollo import Desarrollo, deformacion_celdas, desarrollar, medias_secciones
from .secciones import Eje, seguir_eje


@dataclass
class OpcionesPatronaje:
    apertura: tuple | None = None        # dirección de apertura del molde (None: automática)
    particion: bool = True               # uniones: un patrón por mitad del molde
    particion_tubos: bool = False        # tubos: False = patrón envolvente (toda la vuelta, como en
    #                                      taller); True = un patrón por mitad del molde
    solape_union: float = 30.0           # mm que los patrones de unión entran sobre los tubos (brazos)
    solape_entre_uniones: float = 20.0   # mm de solape entre dos piezas de una misma unión
    forma_en_uniones: bool = False       # uniones: la diferencia de forma con el tejido simulado sólo
    #                                      se informa (la absorben brazos y solapes); True = criterio
    paso_secciones: float = 2.0          # mm entre secciones
    paso_ancho: float = 2.0              # mm entre puntos de la rejilla a lo ancho
    solape: float = 10.0                 # mm de solape entre trozos consecutivos del mismo tubo
    margen_particion: float = 10.0       # mm de vuelta sobre la otra mitad del molde
    orientaciones: tuple = (0.0, 45.0)   # orientaciones del tejido que deben ser fabricables
    cizalla_max: float = 35.0            # grados (límite del material: por encima, «rojo»)
    tolerancia_forma: float = 6.0        # mm: diferencia máx. patrón por secciones / simulación
    #                                      (queda dentro del solape de costura y de los brazos)
    longitud_min_tubo: float = 60.0      # mm: tramos de tubo más cortos los cubren las uniones
    longitud_min: float = 15.0           # mm: trozo más corto admisible (por cizalla)
    longitud_min_remate: float = 10.0    # mm: remates de uniones (sin otra solución) aún más pequeños
    longitud_min_forma: float = 80.0     # mm: por debajo, si sólo falla la forma, no se corta más:
    #                                      patrón exacto para cada orientación (menos piezas)
    paso_eje: float = 4.0                # mm entre secciones al seguir el eje
    h_simulacion: float = 2.5            # mm: celda de la red del tejido en la comprobación
    area_absorber: float = 1500.0        # mm²: piezas de unión menores se intentan unir a una vecina
    tiempo_absorber: float = 900.0       # s como máximo en esa absorción por cada mitad de una zona
    solo_lado: str | None = None         # "I"/"D": uniones de una sola mitad del molde (cálculo en paralelo)
    variantes_orientacion: bool = True   # False: un único patrón por pieza (la forma por orientación sólo se informa)
    radio_contorno: float = 5.0          # mm: radio mínimo del contorno de corte (limpieza de dientes y astillas)
    cache_resolver: str | None = None    # carpeta: resultados intermedios en disco (cálculo reanudable)
    solo_desarrollo: bool = False        # uniones: criterio geométrico del desarrollo, sin simular el tejido
    deformacion_max: float = 5.0         # %: estiramiento/encogimiento admisible del desarrollo (solo_desarrollo)


def estilo_referencia(**cambios) -> "OpcionesPatronaje":
    """Opciones al estilo de un patronaje de taller clásico (p. ej. BE CARBON): cada nudo en una pieza
    grande que abraza las dos conchas con brazos sobre los tubos, tubos envolventes, un patrón por
    pieza y contornos limpios; se admite más cizalla (el laminador asienta el tejido a mano)."""
    base = dict(particion=False, particion_tubos=False, solape_union=40.0, solape_entre_uniones=20.0,
                cizalla_max=50.0, forma_en_uniones=False, variantes_orientacion=False,
                longitud_min=40.0, area_absorber=4000.0, radio_contorno=8.0)
    base.update(cambios)
    return OpcionesPatronaje(**base)


@dataclass
class Patron:
    nombre: str
    zona: str
    lado: str                       # "I"/"D" (o "−"/"+") o "" si envuelve el tubo
    s0: float
    s1: float
    contorno_corte: np.ndarray      # (k, 2) con solapes y vuelta de partición
    contorno_neto: np.ndarray       # (k, 2) zona que cubre sin solapes
    cresta: np.ndarray              # (m, 2) línea media del patrón (referencia de colocación)
    desarrollo: Desarrollo
    informe: dict = field(default_factory=dict)

    @property
    def fabricable(self) -> bool:
        return bool(self.informe.get("fabricable", False))


def apertura_automatica(m: TriMesh) -> np.ndarray:
    """Dirección de menor extensión de la pieza (normal al plano medio): para un cuadro de
    bicicleta, la dirección lateral, que es la de apertura del molde de dos conchas."""
    V = m.V - m.V.mean(0)
    w, U = np.linalg.eigh(np.cov(V.T))
    a = U[:, 0]
    k = int(np.argmax(np.abs(a)))
    return a * np.sign(a[k])


def _alinear(A, B):
    """Mejor colocación rígida de los puntos 2D B sobre A (Kabsch; se admite el reflejo, que sólo
    depende del convenio de cara de la simulación). Devuelve (distancia máxima, función que
    transforma puntos de B al marco de A)."""
    ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
    if ok.sum() < 3:
        return np.inf, None
    if not ok.all():
        A, B = A[ok], B[ok]
    ca, cb = A.mean(0), B.mean(0)
    mejor = None
    for refl in (1.0, -1.0):
        S = np.diag([1.0, refl])
        Bs = (B - cb) @ S
        U, _, Vt = np.linalg.svd(Bs.T @ (A - ca))
        d = np.sign(np.linalg.det(U @ Vt))
        R = U @ np.diag([1, d]) @ Vt
        dist = float(np.linalg.norm(Bs @ R + ca - A, axis=1).max())
        if mejor is None or dist < mejor[0]:
            mejor = (dist, (lambda Q, S=S, R=R: ((np.asarray(Q) - cb) @ S) @ R + ca))
    return mejor


def _contorno(X):
    """Borde de la rejilla plana (M, N, 2) en sentido antihorario."""
    return np.vstack([X[0, :], X[1:, -1], X[-1, -2::-1], X[-2:0:-1, 0]])


def _neto(d: Desarrollo, i0: int, i1: int, X=None):
    """Contorno neto: filas i0..i1 y, en cada fila, entre las fracciones de partición."""
    X = d.X if X is None else X
    izq, der = [], []
    for i in range(i0, i1 + 1):
        fila = X[i]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fila, axis=0), axis=1))]
        f0, f1 = d.filas[i].neta
        izq.append([np.interp(f0 * L[-1], L, fila[:, k]) for k in range(2)])
        der.append([np.interp(f1 * L[-1], L, fila[:, k]) for k in range(2)])
    izq, der = np.array(izq), np.array(der)
    return np.vstack([izq, der[::-1]])


def _cresta(d: Desarrollo, i0, i1, X=None):
    X = d.X if X is None else X
    out = []
    for i in range(i0, i1 + 1):
        fila = X[i]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fila, axis=0), axis=1))]
        f0, f1 = d.filas[i].neta
        out.append([np.interp(0.5 * (f0 + f1) * L[-1], L, fila[:, k]) for k in range(2)])
    return np.array(out)


def evaluar_trozo(d: Desarrollo, i0: int, i1: int, eje: Eje, op: OpcionesPatronaje,
                  molde=None) -> dict:
    """Informe de precisión y producibilidad de un trozo (filas i0..i1 netas).

    ``molde``: Consultor de la superficie sobre la que se simula el tejido (la zona entera, para
    que la red pueda rodear el tubo como el tejido real); por defecto, el propio trozo."""
    from ..drapeado.simular import OpcionesDrapeado, simular_capa
    from ..geom.consulta import Consultor
    inf = {}
    # 1) precisión del desarrollo: cada sección en plano frente a su longitud real
    fila_plana = np.linalg.norm(np.diff(d.X, axis=1), axis=2).sum(1)
    real = np.array([f.longitud for f in d.filas])
    inf["n_secciones"] = int(i1 - i0 + 1)
    inf["error_seccion_max_mm"] = float(np.abs(fila_plana - real)[i0:i1 + 1].max())
    inf["residuo_max_mm"] = d.residuo_max
    m3, m2 = d.malla3d, d.malla2d
    inf["area_3d_mm2"] = m3.area
    inf["area_plana_mm2"] = m2.area
    s1, s2, ciz = deformacion_celdas(d)
    # masa de deformación por fila (para decidir dónde cortar si hay que dividir)
    Nn = d.G.shape[1]
    fila_tri = (m3.F.min(1) // Nn)
    inf["_masa_filas"] = np.bincount(fila_tri, weights=np.abs(s1 - 1) + np.abs(1 - s2),
                                     minlength=d.G.shape[0])
    inf["deformacion_max_%"] = float(100 * max(abs(s1.max() - 1), abs(1 - s2.min())))
    inf["cizalla_desarrollo_max"] = float(ciz.max())
    # 2) tejido: simulación sobre la superficie del trozo a cada orientación
    M, N = d.G.shape[:2]
    Xv = d.X.reshape(-1, 2)
    ic, jc = M // 2, N // 2
    semilla = d.G[ic, jc]
    t = eje.tangente(d.s[ic])
    n = d.filas[ic].N[jc]
    t = t - (t @ n) * n
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    cons = molde if molde is not None else Consultor(m3)
    peor_c, peor_f, motivos = 0.0, 0.0, []
    falla_caras = np.zeros(m3.nf, bool)
    for ang in op.orientaciones:
        a = np.radians(ang)
        dirn = np.cos(a) * t + np.sin(a) * b
        try:
            r = simular_capa(m3, cons, semilla, dirn,
                             OpcionesDrapeado(estrategia="geodesica", h=op.h_simulacion))
        except Exception as e:                                 # noqa: BLE001
            motivos.append(f"simulación a {ang:g}° fallida ({e})")
            continue
        g = np.abs(r.cizalla())
        cub = r.cara_cubierta()
        gmax = float(np.nanmax(g[cub])) if cub.any() else 90.0
        ok_v = np.zeros(m3.nv, bool)
        ok_v[m3.F[cub].ravel()] = True
        dif, transf = _alinear(Xv[ok_v], r.uv[ok_v]) if ok_v.sum() > 3 else (np.inf, None)
        if transf is not None:
            inf[f"_uv_{ang:g}"] = transf(r.uv).reshape(M, N, 2)
        inf[f"cizalla_{ang:g}"] = gmax
        inf[f"diferencia_forma_{ang:g}_mm"] = dif
        inf[f"cubierto_{ang:g}_%"] = float(100 * m3.face_areas[cub].sum() / m3.area)
        peor_c, peor_f = max(peor_c, gmax), max(peor_f, dif)
        falla_caras |= cub & (np.nan_to_num(g, nan=90.0) > op.cizalla_max)
        if gmax > op.cizalla_max:
            motivos.append(f"cizalla {gmax:.1f}° a {ang:g}° (máx {op.cizalla_max:g}°)")
        if dif > op.tolerancia_forma:
            motivos.append(f"forma distinta según se drapee: {dif:.2f} mm a {ang:g}° "
                           f"(tolerancia {op.tolerancia_forma:g} mm)")
        if 100 - inf[f"cubierto_{ang:g}_%"] > 5.0:
            motivos.append(f"el tejido no cubre el {100 - inf[f'cubierto_{ang:g}_%']:.1f} % a {ang:g}°")
    inf["solo_forma"] = bool(motivos) and all(m.startswith("forma") for m in motivos)
    if inf["error_seccion_max_mm"] > op.tolerancia_forma:
        motivos.append(f"forma: sección {inf['error_seccion_max_mm']:.2f} mm más corta o larga en "
                       f"plano que en la pieza (tolerancia {op.tolerancia_forma:g} mm)")
        inf["solo_forma"] = all(m.startswith("forma") for m in motivos)
        inf["fabricable"] = False
    inf["cizalla_max"] = peor_c
    inf["diferencia_forma_max_mm"] = peor_f
    inf["fabricable"] = not motivos
    inf["motivos"] = motivos
    # fila (estación) donde se concentran los fallos, para cortar ahí
    if falla_caras.any():
        filas_cara = (m3.F[falla_caras] // N).min(1)
        inf["_filas_fallo"] = filas_cara
    return inf


def patrones_tubo(m: TriMesh, zona: str, op: OpcionesPatronaje, eje: Eje | None = None,
                  apertura=None, progreso=None, primer_numero: int = 1) -> list[Patron]:
    """Patrones de un tramo tubular de la zona ``m`` (submalla de la zona).

    Sólo se patrona donde las secciones son de tubo limpio (cerradas, estrelladas y con perímetro
    continuo); si en medio hay una unión, salen tramos separados y la unión queda para los
    patrones libres."""
    if eje is None:
        eje = seguir_eje(m, paso=op.paso_eje)
    a = np.asarray(apertura if apertura is not None else op.apertura, float)
    radio = None
    L = eje.longitud
    n_est = max(2, int(round(L / op.paso_secciones)) + 1)
    ss = np.linspace(0.0, L, n_est)                    # estaciones equiespaciadas, la última en L
    from ..geom.consulta import Consultor
    molde = Consultor(m)
    pt = op.particion_tubos
    lados = [(-1, "I"), (+1, "D")] if pt else [(-1, "")]
    out = []
    for lado, etiqueta in lados:
        # ancho de rejilla: el de la media sección más ancha
        prueba = medias_secciones(m, eje, ss[:: max(1, len(ss) // 12)], a, lado, 8,
                                  op.margen_particion, radio, pt)
        if not prueba:
            continue
        ancho = max(f.longitud for f in prueba)
        n_puntos = max(9, int(np.ceil(ancho / op.paso_ancho)) + 1)
        filas = medias_secciones(m, eje, ss, a, lado, n_puntos, op.margen_particion, radio, pt)
        # continuidad del perímetro: una sección que se aparta de sus vecinas (otra parte de la
        # pieza que entra en el plano de corte) no es del tubo
        per = np.array([f.seccion_total for f in filas])
        from scipy.ndimage import median_filter
        ref = median_filter(per, size=9, mode="nearest")
        buenas = np.abs(per - ref) <= 0.08 * ref
        filas = [f for f, b in zip(filas, buenas) if b]
        if len(filas) < 2:
            continue
        S = np.array([f.s for f in filas])
        # tramos de estaciones consecutivas (un hueco = unión o sección no válida) y con la rejilla
        # continua: entre dos secciones vecinas ningún punto de la media sección puede saltar más
        # de 3 veces la separación (si salta, la línea de partición ha cambiado de lóbulo)
        salto = np.array([np.linalg.norm(filas[i + 1].P - filas[i].P, axis=1).max()
                          for i in range(len(filas) - 1)])
        cortes = np.nonzero((np.diff(S) > 1.6 * op.paso_secciones)
                            | (salto > 3.0 * op.paso_secciones + 0.5))[0]
        tramos = np.split(np.arange(len(S)), cortes + 1)
        pendientes = [(S[t[0]], S[t[-1]], t[0], t[-1]) for t in tramos
                      if S[t[-1]] - S[t[0]] >= max(op.longitud_min, op.longitud_min_tubo)]
        trozos = []
        while pendientes:
            sa, sb, r0, r1 = pendientes.pop(0)
            ia = max(r0, int(np.searchsorted(S, sa - op.solape / 2 - 1e-9)))
            ib = min(r1, int(np.searchsorted(S, sb + op.solape / 2 + 1e-9, side="right") - 1))
            i0 = int(np.searchsorted(S, sa - 1e-9)) - ia
            i1 = int(np.searchsorted(S, sb + 1e-9, side="right") - 1) - ia
            d = desarrollar(filas[ia:ib + 1])
            inf = evaluar_trozo(d, i0, i1, eje, op, molde)
            if progreso:
                progreso(f"{zona} {etiqueta}: {sa:.0f}–{sb:.0f} mm "
                         f"{'OK' if inf['fabricable'] else '; '.join(inf['motivos'])}")
            largo = sb - sa
            minimo = op.longitud_min_forma if inf.get("solo_forma") else max(op.longitud_min,
                                                                             op.longitud_min_tubo / 2)
            if not inf["fabricable"] and largo >= 2 * minimo:
                ff = inf.get("_filas_fallo")
                masa = inf.get("_masa_filas")
                if inf["solo_forma"] and masa is not None and masa.sum() > 0:
                    # mediana de la deformación del desarrollo: repartida → a la mitad;
                    # concentrada (p. ej. un abocinamiento) → se aísla esa zona
                    cum = np.cumsum(masa) / masa.sum()
                    sc = float(np.interp(0.5, cum, d.s))
                elif ff is None or not len(ff):
                    sc = 0.5 * (sa + sb)
                else:                              # fallo localizado: se corta en él
                    sc = float(np.median(d.s[ff]))
                # cortar lejos del fallo si está en un extremo: el trozo malo queda corto
                sc = float(np.clip(sc, sa + minimo, sb - minimo))
                pendientes[:0] = [(sa, sc, r0, r1), (sc, sb, r0, r1)]
                continue
            inf.pop("_filas_fallo", None)
            inf.pop("_masa_filas", None)
            if not inf["fabricable"] and inf["solo_forma"] and all(
                    f"_uv_{o:g}" in inf for o in op.orientaciones):
                # superficie no desarrollable a la precisión pedida, pero el tejido la cubre sin
                # pasar de la cizalla: un patrón por orientación (el de la simulación)
                inf["variantes"] = {o: inf[f"_uv_{o:g}"] for o in op.orientaciones}
                inf["fabricable"] = True
                inf["motivos"] = [f"patrón distinto para cada orientación "
                                  f"({', '.join(f'{o:g}°' for o in op.orientaciones)})"]
            elif not inf["fabricable"]:
                # el tubo deja de ser desarrollable (se funde con otro): terreno de la unión; este
                # trozo no se patrona como tubo y lo cubren los patrones libres de la unión
                if progreso:
                    progreso(f"{zona} {etiqueta}: {sa:.0f}–{sb:.0f} mm pasa a los patrones de unión")
                continue
            for ori in op.orientaciones:
                inf.pop(f"_uv_{ori:g}", None)
            trozos.append((sa, sb, d, i0, i1, inf))
        trozos.sort(key=lambda x: x[0])
        for k, (sa, sb, d, i0, i1, inf) in enumerate(trozos, primer_numero):
            nombre = f"{zona}-{etiqueta}{k}" if etiqueta else f"{zona}-{k}"
            var = inf.pop("variantes", None)
            if var:
                for o, X in var.items():
                    out.append(Patron(f"{nombre}-{o:g}°", zona, etiqueta, sa, sb, _contorno(X),
                                      _neto(d, i0, i1, X), _cresta(d, i0, i1, X), d,
                                      dict(inf, orientacion=o)))
            else:
                out.append(Patron(nombre, zona, etiqueta, sa, sb, _contorno(d.X), _neto(d, i0, i1),
                                  _cresta(d, i0, i1), d, inf))
    return out


def patrones_zona_tubular(m: TriMesh, zona: str, op: OpcionesPatronaje, apertura, progreso=None,
                          max_tramos: int = 4) -> list[Patron]:
    """Todos los tramos tubulares de una zona: se sigue un eje, se patrona, y en lo que queda sin
    cubrir (p. ej. el tubo de sillín por encima de la unión con los tirantes) se busca otro."""
    from .libres import cobertura_tubos
    out = []
    resto = np.ones(m.nf, bool)
    for _ in range(max_tramos):
        sub, _, _ = m.submalla(resto)
        if sub.nf < 50:
            break
        try:
            eje = seguir_eje(sub, paso=op.paso_eje)
        except ValueError:
            break
        import re
        nums = [int(m.group(1)) for p in out
                for m in [re.match(rf"^{re.escape(zona)}-[ID]?(\d+)", p.nombre)] if m]
        primero = 1 + max([0] + nums)
        nuevos = patrones_tubo(sub, zona, op, eje=eje, apertura=apertura, progreso=progreso,
                               primer_numero=primero)
        if not nuevos:
            break
        out += nuevos
        nuevo_resto = ~cobertura_tubos(m, out)
        if nuevo_resto.sum() >= 0.97 * resto.sum() or m.face_areas[nuevo_resto].sum() < 0.1 * m.area:
            break
        resto = nuevo_resto
    if not out:
        raise ValueError("ningún tramo de tubo limpio")
    return out
