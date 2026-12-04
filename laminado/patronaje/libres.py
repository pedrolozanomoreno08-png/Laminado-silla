"""Patrones de zonas no tubulares (uniones, punteras…) y patronaje completo de un molde.

Zona libre: se parte por la línea de partición del molde (signo de n·a, la silueta respecto a la
apertura), cada trozo se amplía con el solape (distancia sobre la superficie) y se desarrolla en
plano conservando la longitud de cada arista de la malla (la distancia sobre la superficie,
corregida con la curvatura normal). Se valida como los tubos (deformación del desarrollo,
cizalla del tejido simulado a cada orientación y diferencia de forma) y, si no cumple, se corta
con un plano perpendicular a su dirección principal por la mediana de la deformación."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, dijkstra

from ..geom.malla import TriMesh
from .desarrollo import aplanar_por_longitudes, longitud_sobre_superficie
from .patrones import OpcionesPatronaje, Patron, _alinear, patrones_zona_tubular


@dataclass
class DesarrolloLibre:
    m3: TriMesh
    X: np.ndarray                  # (nv, 2)
    neto: np.ndarray               # máscara de caras netas (sin solape)
    residuo_max: float
    residuo_rms: float

    @property
    def malla3d(self) -> TriMesh:
        return self.m3

    @property
    def malla2d(self) -> TriMesh:
        return TriMesh(np.c_[self.X, np.zeros(len(self.X))], self.m3.F)


def desarrollar_libre(m3: TriMesh, neto) -> DesarrolloLibre:
    E = m3.edges
    Nv = m3.vertex_normals
    l0 = longitud_sobre_superficie(m3.V[E[:, 0]], m3.V[E[:, 1]], Nv[E[:, 0]], Nv[E[:, 1]])
    X = aplanar_por_longitudes(m3, E, l0)
    F = m3.F
    a2, b2 = X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]
    if ((a2[:, 0] * b2[:, 1] - a2[:, 1] * b2[:, 0]) < 0).sum() > 0.5 * m3.nf:
        X[:, 1] *= -1                       # visto desde el lado de las normales, sin reflejo
    r = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) - l0
    # dirección principal del trozo neto según +x
    C = X[np.unique(F[neto])]
    w, U = np.linalg.eigh(np.cov((C - C.mean(0)).T))
    ang = np.arctan2(U[1, -1], U[0, -1])
    R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    X = X @ R.T
    X -= X.min(0)
    return DesarrolloLibre(m3, X, np.asarray(neto, bool), float(np.abs(r).max()),
                           float(np.sqrt((r ** 2).mean())))


def deformacion_libre(d: DesarrolloLibre):
    m3 = d.m3
    F = m3.F
    e1, e2 = m3.V[F[:, 1]] - m3.V[F[:, 0]], m3.V[F[:, 2]] - m3.V[F[:, 0]]
    f1, f2 = d.X[F[:, 1]] - d.X[F[:, 0]], d.X[F[:, 2]] - d.X[F[:, 0]]
    Fm = np.stack([f1, f2], -1)
    det = Fm[:, 0, 0] * Fm[:, 1, 1] - Fm[:, 0, 1] * Fm[:, 1, 0]
    bien = np.abs(det) > 1e-12 * np.maximum(m3.face_areas, 1e-12)
    s1 = np.full(m3.nf, 10.0)              # triángulo aplastado en plano: deformación enorme
    s2 = np.full(m3.nf, 0.1)
    if bien.any():
        J = np.stack([e1, e2], -1)[bien] @ np.linalg.inv(Fm[bien])
        s = np.linalg.svd(J, compute_uv=False)
        s1[bien], s2[bien] = s[:, 0], s[:, 1]
    ciz = np.degrees(np.arcsin(np.clip((s1 ** 2 - s2 ** 2) / (s1 ** 2 + s2 ** 2), -1, 1)))
    return s1, s2, ciz


def contorno_suave(P, paso: float = 0.5, sigma: float = 1.5):
    """Contorno cerrado sin el escalonado de la malla: remuestreo cada ``paso`` mm y suavizado
    gaussiano periódico de ``sigma`` mm (las esquinas se redondean con ese radio)."""
    from scipy.ndimage import gaussian_filter1d
    Q = np.vstack([P, P[:1]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    n = max(16, int(L[-1] / paso))
    u = np.linspace(0, L[-1], n, endpoint=False)
    R = np.c_[np.interp(u, L, Q[:, 0]), np.interp(u, L, Q[:, 1])]
    R = gaussian_filter1d(R, sigma / paso, axis=0, mode="wrap")
    from shapely.geometry import LinearRing
    return np.asarray(LinearRing(R).simplify(0.02).coords)[:-1]


def contorno_de_taller(cc, cn, radio: float = 5.0, holgura: float = 3.0, sigma: float = 2.0,
                       radio_cierre: float | None = None):
    """Contorno de corte limpio, como lo dibujaría un patronista: el borde del desarrollo con su
    solape (``cc``) pierde los dientes y las astillas de la malla con un cierre y una apertura
    morfológicos de ``radio`` mm; nunca se queda a menos de ``holgura`` mm de la zona neta ``cn``.
    Con darts el cierre usa ``radio_cierre`` (pequeño) para no rellenar las aberturas.
    Devuelve (corte, neto) suavizados; el neto sólo se suaviza (es la línea de referencia)."""
    rc = radio if radio_cierre is None else radio_cierre
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    def mayor(g):
        if g.is_empty:
            return None
        gs = getattr(g, "geoms", [g])
        return max(gs, key=lambda x: x.area)

    if len(cc) < 3 or len(cn) < 3:
        return cc, cn
    try:
        C = Polygon(cc).buffer(0)
        Nn = Polygon(cn).buffer(0)
        neto = mayor(Nn)
        if neto is None or C.is_empty:
            return cc, cn
        cerr = C.buffer(rc, join_style=1).buffer(-rc, join_style=1)
        abie = cerr.buffer(-radio, join_style=1).buffer(radio, join_style=1)
        g = mayor(unary_union([abie, neto.buffer(holgura, join_style=1)]))
        # sin agujeros: el corte es un único contorno exterior
        corte = np.asarray(g.exterior.coords)[:-1]
        corte = contorno_suave(corte, paso=0.5, sigma=sigma)
        n_s = contorno_suave(np.asarray(neto.exterior.coords)[:-1], paso=0.5, sigma=sigma)
        # el suavizado no puede comerse la holgura: si el neto se sale, se vuelve a unir
        Pc = Polygon(corte).buffer(0)
        if not Pc.contains(Polygon(n_s).buffer(0.5 * holgura)):
            Pc = mayor(unary_union([Pc, Polygon(n_s).buffer(holgura, join_style=1)]))
            corte = np.asarray(Pc.exterior.coords)[:-1]
        return corte, n_s
    except Exception:
        return cc, cn


def _contorno_caras(X, F, caras):
    """Bucle exterior (2D) del conjunto de caras."""
    sub = TriMesh(np.c_[X, np.zeros(len(X))], F[caras])
    bucles = sub.boundary_loops()
    if not bucles:
        return np.zeros((0, 2))
    polis = [X[b] for b in bucles]
    ar = [abs(0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
          for p in polis]
    return polis[int(np.argmax(ar))]


def lados_suavizados(M: TriMesh, a, G=None, pasadas: int = 4) -> np.ndarray:
    """Mitad del molde de cada cara (−1/+1): signo de n·a, con un filtro de mayoría entre caras
    vecinas para que la línea de partición (donde n·a ≈ 0) no deje caras sueltas al otro lado."""
    G = G if G is not None else _grafo_caras(M)
    v = M.face_normals @ np.asarray(a, float)
    lado = np.where(v >= 0, 1.0, -1.0)
    A = (G > 0).astype(float)
    for _ in range(pasadas):
        suma = A @ lado + lado
        lado = np.where(np.abs(v) > 0.25, np.sign(v), np.where(suma >= 0, 1.0, -1.0))
    return lado


def bordes_de_recorte(M: TriMesh, G=None, ancho: float = 6.0, radio_min: float = 4.0,
                      radio_arista: float = 2.5) -> np.ndarray:
    """Redondeos de los bordes libres de la pieza (bocas de pipa, pedalier, sillín…): caras a menos
    de ``ancho`` mm del borde con radio de curvatura menor que ``radio_min``. Ahí el laminado llega
    hasta el borde y se recorta o mecaniza; no piden patrón propio."""
    G = G if G is not None else _grafo_caras(M)
    ef = M.edge_faces
    ok = ef[:, 1] >= 0
    a, b = ef[ok, 0], ef[ok, 1]
    N, C = M.face_normals, M.face_centroids
    ang = np.arccos(np.clip((N[a] * N[b]).sum(1), -1, 1))
    k = ang / np.maximum(np.linalg.norm(C[a] - C[b], axis=1), 1e-9)
    kf = np.zeros(M.nf)
    np.maximum.at(kf, a, k)
    np.maximum.at(kf, b, k)
    borde = np.zeros(M.nf, bool)
    borde[ef[~ok, 0]] = True
    if not borde.any():
        return np.zeros(M.nf, bool)
    d = _distancia_desde(G, borde, ancho + 1.0)
    rec = (d <= ancho) & (kf > 1.0 / radio_min)
    # aristas vivas en cualquier sitio (resaltes de portabidones, asientos de tornillos…): detalles
    # que ningún tejido copia; se laminan por encima y se mecanizan o resuelven con el inserto
    # (una arista recta es desarrollable: el tejido la dobla; sólo cuenta donde la curvatura
    # gaussiana se concentra, como el anillo de un resalte o la esquina de un asiento)
    V, F = M.V, M.F
    ang = np.zeros(M.nv)
    for k_ in range(3):
        e1 = V[F[:, (k_ + 1) % 3]] - V[F[:, k_]]
        e2 = V[F[:, (k_ + 2) % 3]] - V[F[:, k_]]
        cs = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300)
        np.add.at(ang, F[:, k_], np.arccos(np.clip(cs, -1, 1)))
    Kv = np.abs(2 * np.pi - ang) / np.maximum(M.vertex_areas, 1e-300)
    Kv[M.boundary_vertices_mask] = 0.0
    vivas = (kf > 1.0 / radio_arista) & (Kv[F].max(1) > 1.0 / radio_arista ** 2)
    if vivas.any():
        dv = _distancia_desde(G, vivas, 2.5)
        rec |= dv <= 2.0
    return rec


def _grafo_caras(m: TriMesh):
    ef = m.edge_faces
    ok = (ef[:, 1] >= 0)
    C = m.face_centroids
    w = np.linalg.norm(C[ef[ok, 0]] - C[ef[ok, 1]], axis=1)
    A = sp.coo_matrix((w, (ef[ok, 0], ef[ok, 1])), shape=(m.nf, m.nf))
    return (A + A.T).tocsr()


def _distancia_desde(G, caras, limite):
    d = dijkstra(G, directed=False, indices=np.nonzero(caras)[0], min_only=True, limit=limite)
    return d


def _drapear_mejor(m3, molde, semilla, direccion, neto, op, darts=None):
    """Tejido sobre el trozo: red geodésica desde el centro y, si pasa de la cizalla admisible o no
    cubre, drapeado de mínima energía (el laminador alisando la tela desde el centro). Se queda el
    de menor cizalla máxima en la zona neta. Devuelve (resultado, |cizalla|, cubierto, máx)."""
    from ..drapeado.simular import OpcionesDrapeado, simular_capa
    mejor = (None, None, None, np.inf)
    for estr in ("geodesica", "energia"):
        try:
            r = simular_capa(m3, molde, semilla, direccion,
                             OpcionesDrapeado(estrategia=estr, h=op.h_simulacion, relajar_darts=True),
                             darts=darts)
        except Exception:                                       # noqa: BLE001
            continue
        if r.malla.nf != m3.nf:
            continue
        g = np.abs(r.cizalla())
        cub = r.cara_cubierta()
        sel = cub & neto
        gmax = float(np.nanmax(g[sel])) if sel.any() else 90.0
        if m3.face_areas[sel].sum() < 0.95 * m3.face_areas[neto].sum():
            gmax = max(gmax, 90.0)
        if gmax < mejor[3]:
            mejor = (r, g, cub, gmax)
        if gmax <= op.cizalla_max:
            break
    return mejor


def evaluar_libre(d: DesarrolloLibre, op: OpcionesPatronaje, molde) -> dict:
    from ..drapeado.simular import OpcionesDrapeado, simular_capa
    inf = {}
    m3 = d.m3
    neto = d.neto
    s1, s2, ciz = deformacion_libre(d)
    inf["error_seccion_max_mm"] = d.residuo_max          # aquí: arista más discrepante
    inf["residuo_max_mm"] = d.residuo_max
    inf["area_3d_mm2"] = m3.area
    inf["area_plana_mm2"] = d.malla2d.area
    inf["deformacion_max_%"] = float(100 * max(abs(s1[neto].max() - 1), abs(1 - s2[neto].min())))
    inf["cizalla_desarrollo_max"] = float(ciz[neto].max())
    inf["_masa_caras"] = (np.abs(s1 - 1) + np.abs(1 - s2)) * m3.face_areas
    if getattr(op, "solo_desarrollo", False):
        # criterio geométrico (como un «flat wrap» de ACP o el patronaje de taller clásico): el
        # patrón es el desarrollo; vale si no se solapa y su deformación (lo que el laminador debe
        # estirar o encoger y cizallar a mano) está dentro de los límites, en el 98 % del área
        Fx = d.X[m3.F]
        orient = ((Fx[:, 1, 0] - Fx[:, 0, 0]) * (Fx[:, 2, 1] - Fx[:, 0, 1])
                  - (Fx[:, 1, 1] - Fx[:, 0, 1]) * (Fx[:, 2, 0] - Fx[:, 0, 0]))
        A = m3.face_areas

        def p98(v, m):
            if not m.any():
                return 0.0
            o = np.argsort(v[m])
            c = np.cumsum(A[m][o]) / A[m].sum()
            return float(v[m][o][min(np.searchsorted(c, 0.98), len(o) - 1)])
        eps = np.maximum(np.abs(s1 - 1), np.abs(1 - s2))
        e98, c98 = 100 * p98(eps, neto), p98(ciz, neto)
        volteo = float(100 * A[orient < 0].sum() / A.sum())
        motivos = []
        if c98 > op.cizalla_max:
            motivos.append(f"cizalla del desarrollo {c98:.1f}° (máx {op.cizalla_max:g}°)")
        if e98 > getattr(op, "deformacion_max", 5.0):
            motivos.append(f"deformación del desarrollo {e98:.1f} % (máx {op.deformacion_max:g} %)")
        if volteo > 0.5:
            motivos.append(f"el desarrollo se solapa consigo mismo ({volteo:.1f} %)")
        inf.update(cizalla_max=c98, deformacion_98_pct=e98, diferencia_forma_max_mm=0.0, solapado_pct=volteo,
                   solo_forma=False, fabricable=not motivos, motivos=motivos)
        return inf
    C = m3.face_centroids
    cn = (C[neto] * m3.face_areas[neto, None]).sum(0) / m3.face_areas[neto].sum()
    f0 = np.nonzero(neto)[0][np.argmin(np.linalg.norm(C[neto] - cn, axis=1))]
    semilla = C[f0]
    n = m3.face_normals[f0]
    P = C[neto] - cn
    w, U = np.linalg.eigh((P * m3.face_areas[neto, None]).T @ P)
    t = U[:, -1] - (U[:, -1] @ n) * n
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    motivos = []
    peor_c = peor_f = 0.0
    Xv = d.X
    for ang in op.orientaciones:
        a = np.radians(ang)
        r, g, cub, gmax = _drapear_mejor(m3, molde, semilla, np.cos(a) * t + np.sin(a) * b, neto, op)
        if r is None:
            # trozo de pocos milímetros (la red del tejido no llega a formarse): a esa escala la
            # cizalla es la de su propio desarrollo
            ext = float(np.ptp(C[neto] @ t)) if neto.any() else 0.0
            if ext <= 6 * op.h_simulacion and inf["cizalla_desarrollo_max"] <= op.cizalla_max:
                inf[f"cizalla_{ang:g}"] = inf["cizalla_desarrollo_max"]
                inf[f"diferencia_forma_{ang:g}_mm"] = 0.0
                peor_c = max(peor_c, inf["cizalla_desarrollo_max"])
                continue
            motivos.append(f"simulación a {ang:g}° fallida")
            continue
        sel = cub & neto
        okv = np.zeros(m3.nv, bool)
        okv[m3.F[cub].ravel()] = True
        dif, transf = _alinear(Xv[okv], r.uv[okv]) if okv.sum() > 3 else (np.inf, None)
        if transf is not None:
            inf[f"_uv_{ang:g}"] = transf(r.uv)
        inf[f"cizalla_{ang:g}"] = gmax
        inf[f"diferencia_forma_{ang:g}_mm"] = dif
        cubp = float(100 * m3.face_areas[sel].sum() / m3.face_areas[neto].sum())
        inf[f"cubierto_{ang:g}_%"] = cubp
        peor_c, peor_f = max(peor_c, gmax), max(peor_f, dif)
        if gmax > op.cizalla_max:
            motivos.append(f"cizalla {gmax:.1f}° a {ang:g}° (máx {op.cizalla_max:g}°)")
        if dif > op.tolerancia_forma and getattr(op, "forma_en_uniones", True):
            motivos.append(f"forma distinta según se drapee: {dif:.2f} mm a {ang:g}° "
                           f"(tolerancia {op.tolerancia_forma:g} mm)")
        if 100 - cubp > 5.0:
            motivos.append(f"el tejido no cubre el {100 - cubp:.1f} % a {ang:g}°")
    inf["solo_forma"] = bool(motivos) and all(m.startswith("forma") for m in motivos)
    inf["cizalla_max"] = peor_c
    inf["diferencia_forma_max_mm"] = peor_f
    inf["fabricable"] = not motivos
    inf["motivos"] = motivos
    return inf


def _dividir(caras, lado_a, G, Af, a_min):
    """Parte las caras en dos (máscara ``lado_a``) en trozos conexos; los fragmentos pequeños que
    deja el plano de corte se unen al trozo grande vecino en vez de ser piezas aparte."""
    trozos = []
    for parte in (caras[lado_a], caras[~lado_a]):
        if len(parte) == 0:
            continue
        nn, ll = connected_components(G[parte][:, parte], directed=False)
        trozos += [parte[ll == k] for k in range(nn)]
    trozos.sort(key=lambda t: -Af[t].sum())
    grandes = [t for t in trozos if Af[t].sum() >= a_min] or trozos[:1]
    for t in trozos:
        if any(t is g for g in grandes):
            continue
        # unir al grande con el que comparte más aristas
        mejor, n_mejor = 0, -1
        for k, g in enumerate(grandes):
            n = G[t][:, g].nnz
            if n > n_mejor:
                mejor, n_mejor = k, n
        grandes[mejor] = np.r_[grandes[mejor], t]
    return grandes


def _referencia(m3: TriMesh, neto):
    """Semilla (centro de la zona neta) y dirección principal (0°) de un trozo libre."""
    C = m3.face_centroids
    A = m3.face_areas
    cn = (C[neto] * A[neto, None]).sum(0) / A[neto].sum()
    f0 = np.nonzero(neto)[0][np.argmin(np.linalg.norm(C[neto] - cn, axis=1))]
    n = m3.face_normals[f0]
    P = C[neto] - cn
    w, U = np.linalg.eigh((P * A[neto, None]).T @ P)
    t = U[:, -1] - (U[:, -1] @ n) * n
    t /= np.linalg.norm(t)
    return C[f0], t, np.cross(n, t)


def probar_darts(m3: TriMesh, neto, op: OpcionesPatronaje, molde, masa, max_darts: int = 6):
    """Cortes en V (darts) en un trozo libre que no cabe en la cizalla admisible.

    Cada dart va del borde del trozo (vértice de borde más cercano sobre la superficie) hasta la
    cara de mayor deformación del desarrollo; se simula el tejido con los darts abiertos (red
    continua + relajación por energía, como en las capas). Se añaden darts mientras mejore.
    Devuelve {orientación: ResultadoDrapeado} si con ellos todo el trozo neto es fabricable, o None."""
    from scipy.sparse.csgraph import dijkstra as dj

    from ..drapeado.red import Dart
    from ..drapeado.simular import OpcionesDrapeado, simular_capa
    from ..geom.geodesia import camino_vertices
    semilla, t, b = _referencia(m3, neto)
    borde = np.nonzero(m3.boundary_vertices_mask)[0]
    if len(borde) == 0:
        return None
    darts, mejor, peor_prev, sin_mejora = [], None, np.inf, 0
    masa = np.where(neto, masa, 0.0)
    for k in range(max_darts):
        # no repetir: ni la punta cerca de otra punta ni el arranque cerca de otro arranque
        Cc = m3.face_centroids
        for dd_ in darts:
            masa = np.where(np.linalg.norm(Cc - dd_.puntos[-1], axis=1) < 4.0, 0.0, masa)
        f = int(np.argmax(masa))
        if masa[f] <= 0:
            break
        v = int(m3.F[f, 0])
        dist = dj(m3.adyacencia, indices=v)
        libres_b = borde
        for dd_ in darts:
            libres_b = libres_b[np.linalg.norm(m3.V[libres_b] - dd_.puntos[0], axis=1) > 5.0]
        if len(libres_b) == 0:
            break
        bv = int(libres_b[np.argmin(dist[libres_b])])
        try:
            cam = camino_vertices(m3, bv, v)
        except ValueError:
            break
        if len(cam) < 3:
            break
        darts.append(Dart(m3.V[cam].copy(), f"V{k + 1}", True))
        res, peor = {}, 0.0
        for ang in op.orientaciones:
            a = np.radians(ang)
            r, g, cub, gmax = _drapear_mejor(m3, molde, semilla, np.cos(a) * t + np.sin(a) * b, neto, op,
                                             darts=darts)
            if r is None:
                return mejor
            res[ang] = r
            peor = max(peor, gmax)
            # la deformación que queda guía el siguiente dart
            masa = np.where(neto & cub, np.nan_to_num(g, nan=90.0) * m3.face_areas, 0.0)
        if peor >= peor_prev - 0.5:
            sin_mejora += 1                        # dos darts seguidos sin mejorar: se para
            if sin_mejora >= 2:
                break
        else:
            sin_mejora = 0
            peor_prev = peor
        if peor <= op.cizalla_max:
            mejor = (res, len(darts), peor)
            break
    return mejor


def patrones_libres(M: TriMesh, region, nombre: str, op: OpcionesPatronaje, apertura,
                    molde=None, progreso=None, G=None, recorte=None, ya_cubierto=None) -> list[Patron]:
    """Patrones que cubren las caras ``region`` (máscara sobre el molde ``M``), todos fabricables.

    Cada trozo (por mitad del molde y conexo) se resuelve, por orden, con: un patrón único (el
    desarrollo, si el tejido lo cubre a todas las orientaciones dentro de la cizalla y la forma);
    un patrón por orientación (si sólo difiere la forma); cortes en V; y, si nada basta, se divide
    por un plano perpendicular a su dirección principal por la mediana de la deformación. Al final
    se intenta unir cada trozo con sus vecinos y se acepta la unión si sigue siendo fabricable."""
    from ..geom.consulta import Consultor
    molde = molde if molde is not None else Consultor(M)
    G = G if G is not None else _grafo_caras(M)
    a = np.asarray(apertura, float)
    C = M.face_centroids
    Af = M.face_areas
    lado_cara = lados_suavizados(M, a, G)
    lados = [(-1, "I"), (+1, "D")] if op.particion else [(0, "")]
    if op.particion and getattr(op, "solo_lado", None) in ("I", "D"):
        lados = [x for x in lados if x[1] == op.solo_lado]     # cálculo por mitades (en paralelo)
    todos_comps = []
    for lado, etq in lados:
        base = region & ((lado_cara == lado) if op.particion else True)
        if not base.any():
            continue
        sub_idx = np.nonzero(base)[0]
        n, lab = connected_components(G[sub_idx][:, sub_idx], directed=False)
        todos_comps += [(lado, etq, sub_idx[lab == k]) for k in range(n)]
    a_min = op.longitud_min ** 2

    cache_dir = getattr(op, "cache_resolver", None)

    def resolver(caras, lado, permitir_darts=True):
        """Con ``op.cache_resolver`` (carpeta) cada resultado se guarda en disco y un cálculo
        interrumpido continúa donde se quedó."""
        if not cache_dir:
            return _resolver(caras, lado, permitir_darts)
        import hashlib
        import os
        import pickle
        h = hashlib.sha1(np.sort(np.asarray(caras)).astype(np.int64).tobytes()
                         + f"{nombre}|{lado}|{permitir_darts}".encode()).hexdigest()
        ruta = os.path.join(cache_dir, h + ".pkl")
        if os.path.exists(ruta):
            try:
                with open(ruta, "rb") as fh:
                    return pickle.load(fh)
            except Exception:
                pass
        res = _resolver(caras, lado, permitir_darts)
        os.makedirs(cache_dir, exist_ok=True)
        with open(ruta + ".tmp", "wb") as fh:
            pickle.dump(res, fh)
        os.replace(ruta + ".tmp", ruta)
        return res

    def _resolver(caras, lado, permitir_darts=True):
        """Intenta cubrir las caras con un patrón fabricable. Devuelve un dict con 'ok' y, si se
        consigue, 'patrones' = [(sufijo, X (nv,2), malla, neto_sub, inf)]."""
        neto = np.zeros(M.nf, bool)
        neto[caras] = True
        dist = _distancia_desde(G, neto, max(getattr(op, "solape_entre_uniones", op.solape) / 2,
                                             op.margen_particion, 8.0) + 1.0)
        s_u = getattr(op, "solape_entre_uniones", op.solape) / 2
        ext = neto | ((dist <= s_u) & ((lado_cara == lado) | (not op.particion)))
        if op.particion:
            ext |= (dist <= op.margen_particion) & (lado_cara != lado)
        if recorte is not None:
            ext |= recorte & (dist <= 8.0)          # hasta el borde de la pieza (se recorta)
        if ya_cubierto is not None and op.solape_union > op.solape / 2:
            # brazos: la pieza de unión entra ``solape_union`` mm sobre los tubos (misma mitad)
            d_b = _distancia_desde(G, neto, op.solape_union + 1.0)
            ext |= (d_b <= op.solape_union) & ya_cubierto & ((lado_cara == lado) | (not op.particion))
        ie = np.nonzero(ext)[0]
        nc, lc = connected_components(G[ie][:, ie], directed=False)
        ext[:] = False
        ext[ie[np.isin(lc, np.unique(lc[neto[ie]]))]] = True
        sub, _, caras_sub = M.submalla(ext)
        neto_sub = neto[caras_sub]
        P = C[caras] - C[caras].mean(0)
        w, U = np.linalg.eigh((P * Af[caras, None]).T @ P)
        proy = P @ U[:, -1]
        res = {"ok": False, "proy": proy, "extension": float(np.ptp(proy)), "area": float(Af[caras].sum())}
        d = desarrollar_libre(sub, neto_sub)
        if not np.isfinite(d.X).all():
            res["masa"] = np.ones(len(caras))
            res["motivos"] = ["desarrollo no válido"]
            return res
        inf = evaluar_libre(d, op, molde)
        res["masa"] = inf["_masa_caras"][neto_sub]
        res["motivos"] = inf["motivos"]
        uvs = {o: inf.pop(f"_uv_{o:g}", None) for o in op.orientaciones}
        masa_sub = inf.pop("_masa_caras")
        base_inf = dict(inf, caras_netas=caras)
        res["respaldo"] = ("", d.X, sub, neto_sub, dict(base_inf, fabricable=False))
        uvs_ok = len(uvs) > 1 and all(v is not None and np.isfinite(v).all() for v in uvs.values())
        uvs_ok = uvs_ok and getattr(op, "variantes_orientacion", True)
        if inf["fabricable"] and not (uvs_ok and inf.get("diferencia_forma_max_mm", 0.0) > op.tolerancia_forma):
            res.update(ok=True, patrones=[("", d.X, sub, neto_sub, base_inf)])
            return res
        if inf["fabricable"]:
            # fabricable, pero la forma cambia más que la tolerancia según la orientación del tejido:
            # un patrón exacto (el de la simulación) para cada orientación
            res.update(ok=True, patrones=[
                (f"-{o:g}°", X, sub, neto_sub,
                 dict(base_inf, orientacion=o, motivos=["patrón distinto para cada orientación"]))
                for o, X in uvs.items()])
            return res
        if inf["solo_forma"] and all(v is not None and np.isfinite(v).all() for v in uvs.values()):
            res.update(ok=True, patrones=[
                (f"-{o:g}°" if len(uvs) > 1 else "", X, sub, neto_sub,
                 dict(base_inf, fabricable=True, orientacion=o,
                      motivos=["patrón distinto para cada orientación"])) for o, X in uvs.items()])
            return res
        # trozo grande y muy plegado: los darts no bastan (y cuestan mucho); se divide antes
        sin_arreglo = res["area"] > 4000.0 and inf.get("cizalla_max", 0.0) > 60.0
        con_darts = (probar_darts(sub, neto_sub, op, molde, masa_sub)
                     if permitir_darts and not sin_arreglo
                     and not getattr(op, "solo_desarrollo", False) else None)
        if con_darts is not None:
            res_d, n_d, peor = con_darts
            pats = []
            for o, r in res_d.items():
                inf_d = dict(base_inf, fabricable=True, cizalla_max=peor, darts=n_d, orientacion=o,
                             motivos=[f"{n_d} corte(s) en V (dart); patrón de la simulación a {o:g}°"])
                pats.append((f"-{o:g}°" if len(res_d) > 1 else "", r.uv, r.malla, neto_sub, inf_d))
            if not getattr(op, "variantes_orientacion", True):
                pats = [(("",) + pats[0][1:4] + (dict(pats[0][4], motivos=[f"{n_d} corte(s) en V (dart)"]),))]
            res.update(ok=True, patrones=pats)
        return res

    # grafo de caras sin cruzar aristas marcadas (> 35°): separa caras de una placa de su canto
    ef_ = M.edge_faces
    ok_ = ef_[:, 1] >= 0
    Nf_ = M.face_normals
    suave = ok_.copy()
    suave[ok_] = (Nf_[ef_[ok_, 0]] * Nf_[ef_[ok_, 1]]).sum(1) > np.cos(np.radians(35.0))
    G_suave = sp.coo_matrix((np.ones(suave.sum()), (ef_[suave, 0], ef_[suave, 1])), shape=(M.nf, M.nf))
    G_suave = (G_suave + G_suave.T).tocsr()

    frag_min = max(50.0, 0.15 * min(a_min, 225.0))     # fragmento mínimo al dividir (mm²)

    def por_mitades(caras):
        # último recurso (uniones sin partición): por la línea de partición del molde
        if op.particion:
            return None
        partes = [caras[lado_cara[caras] < 0], caras[lado_cara[caras] > 0]]
        return partes if all(Af[q].sum() >= frag_min for q in partes) else None

    def dividir(caras, res):
        # 1) por las aristas marcadas, si el trozo las cruza (cada cara de la placa por su lado)
        nn, ll = connected_components(G_suave[caras][:, caras], directed=False)
        if nn > 1:
            partes = [caras[ll == k] for k in range(nn)]
            grandes_p = [q for q in partes if Af[q].sum() >= frag_min]
            if len(grandes_p) >= 2:
                resto_p = [q for q in partes if Af[q].sum() < frag_min]
                for q in resto_p:          # fragmentos al trozo grande con más aristas en común
                    k = int(np.argmax([G[q][:, g].nnz for g in grandes_p]))
                    grandes_p[k] = np.r_[grandes_p[k], q]
                return grandes_p
        minimo = op.longitud_min
        proy = res["proy"]
        if res["extension"] < 2 * minimo:
            minimo = getattr(op, "longitud_min_remate", minimo)    # remate pequeño de una unión
            if res["extension"] < 2 * minimo:
                return por_mitades(caras)
        masa = res["masa"]
        if masa.sum() > 0:
            orden = np.argsort(proy)
            cum = np.cumsum(masa[orden]) / masa.sum()
            corte = float(proy[orden][min(np.searchsorted(cum, 0.5), len(orden) - 1)])
        else:
            corte = float(np.median(proy))
        corte = float(np.clip(corte, proy.min() + minimo, proy.max() - minimo))
        partes = _dividir(caras, proy < corte, G, Af, frag_min)
        return partes if len(partes) >= 2 else por_mitades(caras)

    def procesar(lado, etq, comps, k0):
        out = []
        comps = sorted(comps, key=lambda c: -Af[c].sum())
        finales = []                                   # [(caras, resultado)]
        pendientes = list(comps)
        while pendientes:
            caras = pendientes.pop(0)
            res = resolver(caras, lado)
            if progreso:
                progreso(f"{nombre} {etq}: {res['area']:.0f} mm² "
                         + ("OK" if res["ok"] else "; ".join(res["motivos"])[:160]))
            if not res["ok"]:
                partes = dividir(caras, res)
                if partes:
                    pendientes[:0] = partes
                    continue
            finales.append((caras, res))
        # optimización: unir trozos vecinos mientras el resultado siga siendo fabricable
        cambiado = True
        intentos = 0
        probados = set()
        while cambiado and intentos < 2 * len(finales) + 2:
            cambiado = False
            orden = sorted(range(len(finales)), key=lambda k: finales[k][1]["area"])
            for k in orden:
                ck = finales[k][0]
                vecinos = [j for j in range(len(finales)) if j != k and G[ck][:, finales[j][0]].nnz > 0]
                vecinos.sort(key=lambda j: finales[j][1]["area"])
                for j in vecinos[:2]:
                    clave = (int(ck.min()), len(ck), int(finales[j][0].min()), len(finales[j][0]))
                    if clave in probados:
                        continue
                    probados.add(clave)
                    intentos += 1
                    union = np.r_[ck, finales[j][0]]
                    r_u = resolver(union, lado, permitir_darts=False)
                    if r_u["ok"] and len(r_u["patrones"]) <= max(len(finales[k][1].get("patrones", [])),
                                                                 len(finales[j][1].get("patrones", []))):
                        if progreso:
                            progreso(f"{nombre} {etq}: unidos dos trozos en uno de {r_u['area']:.0f} mm²")
                        finales = [f for i_, f in enumerate(finales) if i_ not in (k, j)] + [(union, r_u)]
                        cambiado = True
                        break
                if cambiado:
                    break
        # absorción de piezas pequeñas: cada una se intenta unir a cualquiera de sus vecinas (de la
        # mayor a la menor), esta vez admitiendo darts; menos piezas sueltas en los nudos
        a_abs = getattr(op, "area_absorber", 0.0)
        if a_abs > 0:
            import time
            fin_abs = time.monotonic() + getattr(op, "tiempo_absorber", 900.0)
            hecho = True
            while hecho and time.monotonic() < fin_abs:
                hecho = False
                for k in sorted(range(len(finales)), key=lambda k: finales[k][1]["area"]):
                    if finales[k][1]["area"] >= a_abs or time.monotonic() > fin_abs:
                        break
                    ck = finales[k][0]
                    vecinos = [j for j in range(len(finales)) if j != k and G[ck][:, finales[j][0]].nnz > 0]
                    vecinos.sort(key=lambda j: -G[ck][:, finales[j][0]].nnz)
                    # primero sin darts con las tres vecinas de borde más largo; con darts sólo la primera
                    for j, con_d in [(j, False) for j in vecinos[:3]] + [(j, True) for j in vecinos[:1]]:
                        clave = ("abs", con_d, int(ck.min()), len(ck), int(finales[j][0].min()), len(finales[j][0]))
                        if clave in probados:
                            continue
                        probados.add(clave)
                        union = np.r_[ck, finales[j][0]]
                        r_u = resolver(union, lado, permitir_darts=con_d)
                        if r_u["ok"] and len(r_u["patrones"]) <= max(len(finales[k][1].get("patrones", [])),
                                                                     len(finales[j][1].get("patrones", []))):
                            if progreso:
                                progreso(f"{nombre} {etq}: absorbida una pieza de {finales[k][1]['area']:.0f} mm² "
                                         f"(queda una de {r_u['area']:.0f} mm²)")
                            finales = [f for i_, f in enumerate(finales) if i_ not in (k, j)] + [(union, r_u)]
                            hecho = True
                            break
                    if hecho:
                        break
        finales.sort(key=lambda f: -f[1]["area"])
        for k_pat, (caras, res) in enumerate(finales, k0):
            nom = f"{nombre}-{etq}{k_pat}" if etq else f"{nombre}-{k_pat}"
            patrones = res.get("patrones") or []
            if not res["ok"]:
                if progreso:
                    progreso(f"{nombre} {etq}: {res['area']:.0f} mm² SIN SOLUCIÓN: {'; '.join(res['motivos'])}")
                # se deja constancia con el desarrollo, marcado no fabricable (rojo)
                patrones = [res["respaldo"]] if "respaldo" in res else []
            for suf, X, malla, neto_sub, inf in patrones:
                X = np.asarray(X, float)
                X = X - X.min(0)
                cc = contorno_suave(_contorno_caras(X, malla.F, np.arange(malla.nf)), sigma=0.8)
                cn = contorno_suave(_contorno_caras(X, malla.F, np.nonzero(neto_sub)[0]), sigma=0.8)
                cc, cn = contorno_de_taller(cc, cn, radio=getattr(op, "radio_contorno", 5.0),
                                            holgura=min(3.0, 0.3 * op.solape),
                                            radio_cierre=1.5 if inf.get("darts", 0) else None)
                c0 = cn.mean(0)
                ejeplano = np.array([c0 - [0.4 * np.ptp(cn[:, 0]), 0], c0 + [0.4 * np.ptp(cn[:, 0]), 0]])
                dd = DesarrolloLibre(malla, X, neto_sub, inf.get("residuo_max_mm", 0.0), 0.0)
                out.append(Patron(nom + suf, nombre, etq, 0.0, res["extension"], cc, cn, ejeplano, dd,
                                  dict(inf, area_3d_mm2=res["area"])))
        return out

    # 1) trozos grandes de las dos mitades; 2) restos pequeños sólo si la tela ya cortada (tubos y
    # trozos grandes) no los cubre — un resto pequeño casi siempre queda bajo un solape o una vuelta
    cub = np.zeros(M.nf, bool) if ya_cubierto is None else ya_cubierto.copy()
    pend = [(l_, e_, c) for (l_, e_, c) in todos_comps if not cub[c].all()]
    grandes_c = [x for x in pend if Af[x[2]].sum() >= a_min]
    peques_c = [x for x in pend if Af[x[2]].sum() < a_min]
    out = []
    cuenta = {}
    for lado, etq in lados:
        cs = [c for (l_, e_, c) in grandes_c if l_ == lado]
        if cs:
            nuevos = procesar(lado, etq, cs, 1)
            cuenta[lado] = len({q.nombre.split("-°")[0] for q in nuevos})
            out += nuevos
    if peques_c:
        cub |= cobertura_corte(M, out)
        if op.particion and getattr(op, "solo_lado", None) in ("I", "D"):
            # la otra mitad se calcula aparte: su vuelta de partición (``margen_particion``) tapará
            # las astillas de esta mitad pegadas a la línea de partición
            otra = region & (lado_cara != lados[0][0])
            if otra.any():
                d_o = _distancia_desde(G, otra, op.margen_particion + 1.0)
                cub |= region & (d_o <= 0.8 * op.margen_particion)
        for lado, etq in lados:
            cs = []
            for (l_, e_, c) in peques_c:
                if l_ != lado:
                    continue
                falta = c[~cub[c]]
                if len(falta) == 0 or Af[falta].sum() < 1.0:
                    continue
                n_, lab_ = connected_components(G[falta][:, falta], directed=False)
                cs += [falta[lab_ == k] for k in range(n_)]
            if cs:
                if progreso:
                    progreso(f"{nombre} {etq}: {len(cs)} resto(s) pequeño(s) sin cubrir")
                out += procesar(lado, etq, cs, 1 + cuenta.get(lado, 0) + 50)
    return out


def superficie_neta(p: Patron) -> TriMesh:
    """Superficie 3D que cubre la zona neta del patrón (para dibujarla sobre la pieza)."""
    d = p.desarrollo
    if hasattr(d, "filas"):
        i0 = int(np.searchsorted(d.s, p.s0 - 1e-6))
        i1 = int(np.searchsorted(d.s, p.s1 + 1e-6, side="right") - 1)
        n = d.G.shape[1]
        filas = []
        for i in range(i0, i1 + 1):
            fila = d.G[i]
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fila, axis=0), axis=1))]
            f0, f1 = d.filas[i].neta
            u = np.linspace(f0 * L[-1], f1 * L[-1], n)
            filas.append(np.c_[[np.interp(u, L, fila[:, k]) for k in range(3)]].T)
        from .desarrollo import _triangulos
        G = np.stack(filas)
        F = _triangulos(*G.shape[:2])
        return TriMesh(G.reshape(-1, 3), F[:, ::-1] if d.invertir else F)
    sub, _, _ = d.m3.submalla(d.neto)
    return sub


def cobertura_corte(M: TriMesh, patrones: list[Patron], tol: float = 1.6) -> np.ndarray:
    """Caras del molde que quedan bajo la tela cortada de algún patrón (corte completo)."""
    from scipy.spatial import cKDTree
    if not patrones:
        return np.zeros(M.nf, bool)
    pts = np.vstack([np.vstack([p.desarrollo.malla3d.V, p.desarrollo.malla3d.face_centroids])
                     for p in patrones])
    d, _ = cKDTree(pts).query(M.face_centroids, distance_upper_bound=tol)
    return np.isfinite(d)


def quitar_redundantes(M: TriMesh, patrones: list[Patron], area_max: float = 400.0,
                       progreso=None) -> list[Patron]:
    """Quita los patrones pequeños (zona neta < ``area_max`` mm²) cuya zona neta ya queda entera bajo
    la tela cortada de los demás (solapes y vueltas de partición de las piezas vecinas)."""
    from scipy.spatial import cKDTree

    def pieza(p):
        return p.nombre.rsplit("-", 1)[0] if p.nombre.endswith("°") else p.nombre

    grupos = {}
    for p in patrones:
        grupos.setdefault(pieza(p), []).append(p)
    nubes = {k: np.vstack([g[0].desarrollo.malla3d.V, g[0].desarrollo.malla3d.face_centroids])
             for k, g in grupos.items()}
    netos = {k: superficie_neta(g[0]) for k, g in grupos.items()}
    candidatos = sorted([k for k in grupos if netos[k].area < area_max], key=lambda k: netos[k].area)
    quitados = set()
    for k in candidatos:
        otros = [nubes[j] for j in grupos if j != k and j not in quitados]
        if not otros:
            continue
        P = np.vstack([netos[k].V, netos[k].face_centroids])
        d, _ = cKDTree(np.vstack(otros)).query(P, distance_upper_bound=1.6)
        if np.isfinite(d).all():
            quitados.add(k)
            if progreso:
                progreso(f"{k}: sobra (su zona ya la cubren las piezas vecinas)")
    return [p for p in patrones if pieza(p) not in quitados]


def cobertura_tubos(M: TriMesh, patrones: list[Patron], tol: float = 1.6) -> np.ndarray:
    """Caras del molde cubiertas por la zona neta de los patrones de tubo."""
    from scipy.spatial import cKDTree
    pts = []
    for p in patrones:
        d = p.desarrollo
        if not hasattr(d, "filas"):
            continue
        i0 = int(np.searchsorted(d.s, p.s0 - 1e-6))
        i1 = int(np.searchsorted(d.s, p.s1 + 1e-6, side="right") - 1)
        for i in range(i0, i1 + 1):
            fila = d.G[i]
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fila, axis=0), axis=1))]
            f0, f1 = d.filas[i].neta
            u = np.linspace(f0 * L[-1], f1 * L[-1], max(3, int((f1 - f0) * L[-1] / 1.0)))
            pts.append(np.c_[[np.interp(u, L, fila[:, k]) for k in range(3)]].T)
    if not pts:
        return np.zeros(M.nf, bool)
    arbol = cKDTree(np.vstack(pts))
    d, _ = arbol.query(M.face_centroids, distance_upper_bound=tol)
    return np.isfinite(d)


def patronar_molde(M: TriMesh, zonas_tubo: dict, op: OpcionesPatronaje, zonas_libres=None,
                   progreso=None, tubos_calculados: list | None = None, procesar=None) -> list[Patron]:
    """Patronaje completo: tubos por secciones y el resto con patrones libres.

    ``zonas_tubo``: {nombre: máscara de caras}. ``zonas_libres``: {nombre: máscara} para nombrar
    las zonas restantes (uniones); lo que quede sin zona se llama «RESTO»."""
    from ..geom.consulta import Consultor
    from .patrones import apertura_automatica
    a = np.asarray(op.apertura if op.apertura is not None else apertura_automatica(M), float)
    todos = list(tubos_calculados or [])
    for nombre, caras in ({} if tubos_calculados is not None else zonas_tubo).items():
        sub, _, _ = M.submalla(caras)
        try:
            todos += patrones_zona_tubular(sub, nombre, op, a, progreso=progreso)
        except ValueError as e:
            if progreso:
                progreso(f"{nombre}: no se trata como tubo ({e}); patrón libre")
            zonas_libres = dict(zonas_libres or {}, **{nombre: caras})
    cubierto = cobertura_tubos(M, todos)
    G = _grafo_caras(M)
    resto = ~cubierto
    # tela realmente cortada de los tubos (con solapes y vueltas): lo que queda debajo ya está
    # cubierto aunque no sea zona neta de ningún tubo
    corte_tubos = cobertura_corte(M, todos)
    if resto.any():
        idx = np.nonzero(resto)[0]
        n, lab = connected_components(G[idx][:, idx], directed=False)
        for k in range(n):
            comp = idx[lab == k]
            if corte_tubos[comp].all():
                resto[comp] = False
    recorte = bordes_de_recorte(M, G)
    resto &= ~recorte
    if progreso and recorte.any():
        progreso(f"Bordes de recorte y aristas vivas (sin patrón propio): {M.face_areas[recorte].sum():.0f} mm²")
    nombres = dict(zonas_libres or {})
    molde = Consultor(M)
    # cada trozo conexo de lo que no cubren los tubos va entero a la unión con la que más se solapa
    # (una unión = todo lo que rodea al nudo, no fragmentos por límites de zona)
    regiones = {n: np.zeros(M.nf, bool) for n in list(nombres) + ["RESTO"]}
    if resto.any():
        idx = np.nonzero(resto)[0]
        n_c, lab = connected_components(G[idx][:, idx], directed=False)
        for k in range(n_c):
            comp = idx[lab == k]
            votos = {n: int(c[comp].sum()) for n, c in nombres.items()}
            mejor = max(votos, key=votos.get) if votos and max(votos.values()) > 0 else "RESTO"
            regiones[mejor][comp] = True
    # ``procesar``: sólo estas zonas (para repartir el cálculo en varios procesos); la asignación
    # de caras a zonas es la misma en todos
    for nombre, reg in regiones.items():
        if reg.any() and (procesar is None or nombre in procesar):
            todos += patrones_libres(M, reg, nombre, op, a, molde, progreso, G, recorte, corte_tubos)
    if procesar is None:
        todos = quitar_redundantes(M, todos, progreso=progreso)
    # nombres únicos (son también los nombres de los DXF)
    vistos = {}
    for p in todos:
        if p.nombre in vistos:
            vistos[p.nombre] += 1
            p.nombre = f"{p.nombre}-{chr(ord('a') + vistos[p.nombre] - 1)}"
        else:
            vistos[p.nombre] = 1
    return todos
