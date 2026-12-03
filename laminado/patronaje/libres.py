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


def bordes_de_recorte(M: TriMesh, G=None, ancho: float = 6.0, radio_min: float = 4.0) -> np.ndarray:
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
    return (d <= ancho) & (kf > 1.0 / radio_min)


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
        try:
            r = simular_capa(m3, molde, semilla, np.cos(a) * t + np.sin(a) * b,
                             OpcionesDrapeado(estrategia="geodesica", h=op.h_simulacion))
        except Exception as e:                                  # noqa: BLE001
            motivos.append(f"simulación a {ang:g}° fallida ({e})")
            continue
        g = np.abs(r.cizalla())
        cub = r.cara_cubierta()
        sel = cub & neto
        gmax = float(np.nanmax(g[sel])) if sel.any() else 90.0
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
        if dif > op.tolerancia_forma:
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


def probar_darts(m3: TriMesh, neto, op: OpcionesPatronaje, molde, masa, max_darts: int = 3):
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
    darts, mejor, peor_prev = [], None, np.inf
    masa = np.where(neto, masa, 0.0)
    for k in range(max_darts):
        f = int(np.argmax(masa))
        if masa[f] <= 0:
            break
        v = int(m3.F[f, 0])
        dist = dj(m3.adyacencia, indices=v)
        bv = int(borde[np.argmin(dist[borde])])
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
            try:
                r = simular_capa(m3, molde, semilla, np.cos(a) * t + np.sin(a) * b,
                                 OpcionesDrapeado(estrategia="geodesica", h=op.h_simulacion,
                                                  relajar_darts=True), darts=darts)
            except Exception:                                  # noqa: BLE001
                return mejor
            if r.malla.nf != m3.nf:
                return mejor
            g = np.abs(r.cizalla())
            cub = r.cara_cubierta()
            sel = cub & neto
            gmax = float(np.nanmax(g[sel])) if sel.any() else 90.0
            if 100 * m3.face_areas[sel].sum() / m3.face_areas[neto].sum() < 95:
                gmax = 90.0
            res[ang] = r
            peor = max(peor, gmax)
            # la deformación que queda guía el siguiente dart
            masa = np.where(neto & cub, np.nan_to_num(g, nan=90.0) * m3.face_areas, 0.0)
        if peor >= peor_prev - 0.5:
            break                                  # el dart no mejora: se deja de añadir
        peor_prev = peor
        if peor <= op.cizalla_max:
            mejor = (res, len(darts), peor)
            break
    return mejor


def patrones_libres(M: TriMesh, region, nombre: str, op: OpcionesPatronaje, apertura,
                    molde=None, progreso=None, G=None, recorte=None) -> list[Patron]:
    """Patrones que cubren las caras ``region`` (máscara sobre el molde ``M``)."""
    from ..geom.consulta import Consultor
    molde = molde if molde is not None else Consultor(M)
    G = G if G is not None else _grafo_caras(M)
    a = np.asarray(apertura, float)
    C = M.face_centroids
    Af = M.face_areas
    lado_cara = lados_suavizados(M, a, G)
    out = []
    lados = [(-1, "I"), (+1, "D")] if op.particion else [(0, "")]
    # trozos de cada mitad; los pequeños que quedan dentro de la vuelta de partición o del solape
    # de un trozo grande ya están cubiertos por él y no generan patrón
    todos_comps = []
    for lado, etq in lados:
        base = region & ((lado_cara == lado) if op.particion else True)
        if not base.any():
            continue
        sub_idx = np.nonzero(base)[0]
        n, lab = connected_components(G[sub_idx][:, sub_idx], directed=False)
        todos_comps += [(lado, etq, sub_idx[lab == k]) for k in range(n)]
    a_min = op.longitud_min ** 2
    grandes = np.zeros(M.nf, bool)
    for lado, etq, c in todos_comps:
        if Af[c].sum() >= a_min:
            grandes[c] = True
    if grandes.any():
        dg = _distancia_desde(G, grandes, max(op.margen_particion, op.solape / 2) + 1.0)
    else:
        dg = np.full(M.nf, np.inf)
    for lado, etq in lados:
        base = region & ((lado_cara == lado) if op.particion else True)
        # distancia al borde del trozo: un resto estrecho (todo él a menos de medio solape de su
        # borde) lo cubren los patrones vecinos, que se amplían ese medio solape
        d_borde = _distancia_desde(G, ~base, op.solape / 2 + 1.0) if base.any() else None
        comps = [c for (l_, e_, c) in todos_comps if l_ == lado
                 and (Af[c].sum() >= a_min or not (
                     np.all(dg[c] <= max(op.margen_particion, op.solape / 2))
                     or np.all(d_borde[c] <= op.solape / 2)))]
        comps.sort(key=lambda c: -Af[c].sum())
        k_pat = 0
        pendientes = [c for c in comps]
        while pendientes:
            caras = pendientes.pop(0)
            neto = np.zeros(M.nf, bool)
            neto[caras] = True
            dist = _distancia_desde(G, neto, max(op.solape / 2, op.margen_particion) + 1.0)
            ext = neto | ((dist <= op.solape / 2) & ((lado_cara == lado) | (not op.particion)))
            if op.particion:
                ext |= (dist <= op.margen_particion) & (lado_cara != lado)
            if recorte is not None:
                ext |= recorte & (dist <= 8.0)          # hasta el borde de la pieza (se recorta)
            # sólo la parte de la ampliación conectada a la zona neta
            ie = np.nonzero(ext)[0]
            nc, lc = connected_components(G[ie][:, ie], directed=False)
            buenas = np.unique(lc[neto[ie]])
            ext[:] = False
            ext[ie[np.isin(lc, buenas)]] = True
            sub, _, caras_sub = M.submalla(ext)
            neto_sub = neto[caras_sub]
            d = desarrollar_libre(sub, neto_sub)
            if not np.isfinite(d.X).all():
                inf = {"fabricable": False, "solo_forma": False, "motivos": ["desarrollo no válido"],
                       "_masa_caras": sub.face_areas.copy()}
            else:
                inf = evaluar_libre(d, op, molde)
            P = C[caras] - C[caras].mean(0)
            w, U = np.linalg.eigh((P * Af[caras, None]).T @ P)
            eje = U[:, -1]
            proy = P @ eje
            extension = float(np.ptp(proy))
            if progreso:
                progreso(f"{nombre} {etq}: {Af[caras].sum():.0f} mm² "
                         f"{'OK' if inf['fabricable'] else '; '.join(inf['motivos'])}")
            minimo = op.longitud_min_forma if inf.get("solo_forma") else op.longitud_min
            partes = None
            if not inf["fabricable"] and not inf.get("solo_forma") and np.isfinite(d.X).all():
                # antes de trocear: cortes en V (como en taller) en la zona más deformada
                con_darts = probar_darts(sub, neto_sub, op, molde, inf["_masa_caras"])
                if con_darts is not None:
                    res_d, n_d, peor = con_darts
                    k_pat += 1
                    nom = f"{nombre}-{etq}{k_pat}" if etq else f"{nombre}-{k_pat}"
                    if progreso:
                        progreso(f"{nombre} {etq}: {Af[caras].sum():.0f} mm² OK con {n_d} dart(s), "
                                 f"cizalla {peor:.1f}°")
                    for o, r in res_d.items():
                        X = r.uv - r.uv.min(0)
                        cc = contorno_suave(_contorno_caras(X, r.malla.F, np.arange(r.malla.nf)), sigma=0.6)
                        cn = contorno_suave(_contorno_caras(X, r.malla.F, np.nonzero(neto_sub)[0]), sigma=0.6)
                        c0 = cn.mean(0)
                        ejeplano = np.array([c0 - [0.4 * np.ptp(cn[:, 0]), 0], c0 + [0.4 * np.ptp(cn[:, 0]), 0]])
                        inf_d = {k: v for k, v in inf.items() if not k.startswith("_")}
                        inf_d.update(fabricable=True, motivos=[f"{n_d} corte(s) en V (dart); patrón de "
                                                               f"la simulación a {o:g}°"],
                                     cizalla_max=peor, darts=n_d, orientacion=o, caras_netas=caras)
                        dd = DesarrolloLibre(r.malla, X, neto_sub, d.residuo_max, d.residuo_rms)
                        out.append(Patron(f"{nom}-{o:g}°" if len(res_d) > 1 else nom, nombre, etq, 0.0,
                                          extension, cc, cn, ejeplano, dd, inf_d))
                    continue
            if not inf["fabricable"] and extension >= 2 * minimo:
                masa = inf["_masa_caras"][neto_sub]
                if masa.sum() > 0:
                    orden = np.argsort(proy)
                    cum = np.cumsum(masa[orden]) / masa.sum()
                    corte = float(proy[orden][np.searchsorted(cum, 0.5)])
                else:
                    corte = float(np.median(proy))
                lo, hi = proy.min() + minimo, proy.max() - minimo
                corte = float(np.clip(corte, lo, hi))
                partes = _dividir(caras, proy < corte, G, Af, max(50.0, 0.15 * a_min))
                if len(partes) >= 2:
                    pendientes[:0] = partes
                    continue
                # el corte no separa dos trozos útiles: no se puede dividir más
            if not np.isfinite(d.X).all():
                if progreso:
                    progreso(f"{nombre} {etq}: zona de {Af[caras].sum():.0f} mm² sin desarrollo válido "
                             "(revisar la malla)")
                continue
            uvs = {o: inf.pop(f"_uv_{o:g}", None) for o in op.orientaciones}
            inf.pop("_masa_caras", None)
            variantes = None
            if not inf["fabricable"] and inf["solo_forma"] and all(v is not None for v in uvs.values()):
                variantes = uvs
                inf["fabricable"] = True
                inf["motivos"] = ["patrón distinto para cada orientación"]
            elif not inf["fabricable"]:
                inf["motivos"].append(f"zona de {extension:.0f} mm: no se puede dividir más")
            k_pat += 1
            nom = f"{nombre}-{etq}{k_pat}" if etq else f"{nombre}-{k_pat}"
            for o, X in ((variantes or {None: d.X}).items()):
                cc = contorno_suave(_contorno_caras(X, sub.F, np.arange(sub.nf)))
                cn = contorno_suave(_contorno_caras(X, sub.F, np.nonzero(neto_sub)[0]))
                c0 = cn.mean(0)
                ejeplano = np.array([c0 - [0.4 * np.ptp(cn[:, 0]), 0], c0 + [0.4 * np.ptp(cn[:, 0]), 0]])
                p = Patron(nom if o is None else f"{nom}-{o:g}°", nombre, etq, 0.0, extension, cc, cn,
                           ejeplano, d, dict(inf, caras_netas=caras, **({} if o is None else {"orientacion": o})))
                out.append(p)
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
                   progreso=None, tubos_calculados: list | None = None) -> list[Patron]:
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
    # restos que quedan enteros a menos de medio solape de un tubo (tiras junto a los bordes, anillos
    # entre la última sección y el borde de la pieza): ya los cubre el corte del propio tubo
    if cubierto.any() and resto.any():
        dist = _distancia_desde(G, cubierto, op.solape / 2 + 1.0)
        idx = np.nonzero(resto)[0]
        n, lab = connected_components(G[idx][:, idx], directed=False)
        for k in range(n):
            comp = idx[lab == k]
            if np.all(dist[comp] <= op.solape / 2):
                resto[comp] = False
    recorte = bordes_de_recorte(M, G)
    resto &= ~recorte
    if progreso and recorte.any():
        progreso(f"Bordes de recorte (redondeo de bocas, sin patrón propio): {M.face_areas[recorte].sum():.0f} mm²")
    nombres = dict(zonas_libres or {})
    molde = Consultor(M)
    asignado = np.zeros(M.nf, bool)
    for nombre, caras in nombres.items():
        reg = resto & caras & ~asignado
        if reg.any():
            todos += patrones_libres(M, reg, nombre, op, a, molde, progreso, G, recorte)
            asignado |= reg
    reg = resto & ~asignado
    if reg.any():
        todos += patrones_libres(M, reg, "RESTO", op, a, molde, progreso, G, recorte)
    return todos
