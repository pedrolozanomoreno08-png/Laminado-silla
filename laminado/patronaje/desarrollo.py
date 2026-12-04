"""Medias secciones, rejilla sobre la superficie y desarrollo plano por conservación de longitudes.

Para un tramo de tubo [s_a, s_b] y una mitad del molde:
1. En cada estación s (cada ``paso_s`` mm) se corta la malla con el plano perpendicular al eje.
2. La línea de partición son los dos puntos de la sección extremos en la dirección e = t × a
   (a = apertura del molde proyectada en el plano de la sección): ahí la superficie es paralela
   a la apertura. La media sección es el arco entre ellos por el lado de la mitad.
3. Cada media sección (más el margen de vuelta sobre la otra mitad) se reparte en N puntos a
   igual longitud de arco: rejilla G[i, j] (i = estación, j = a lo ancho).
4. Desarrollo: posiciones planas X[i, j] que conservan las longitudes reales de la rejilla —
   a lo ancho la longitud de arco exacta de la sección, a lo largo y en las diagonales la
   distancia sobre la superficie (cuerda corregida con la curvatura normal estimada de las
   normales en los extremos). Mínimos cuadrados no lineales (Gauss-Newton) desde el aplanado
   conformal. En superficies desarrollables (cilindro, cono) el residuo es nulo salvo
   discretización; si no lo son, el residuo mide la deformación que el tejido debe absorber."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..geom.malla import TriMesh
from .secciones import Eje, cortar_plano, es_estrellada, seccion_mas_cercana


@dataclass
class MediaSeccion:
    s: float
    P: np.ndarray            # (N, 3) puntos a igual longitud de arco (con márgenes)
    N: np.ndarray            # (N, 3) normales
    longitud: float          # longitud de arco de los N puntos (con márgenes)
    neta: tuple              # (u0, u1) fracciones [0, 1] del tramo neto (entre puntos de partición)
    longitud_neta: float
    seccion_total: float     # perímetro completo de la sección


def _param_cerrada(P):
    Q = np.vstack([P, P[:1]])
    L = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    return np.r_[0, np.cumsum(L)], float(L.sum())


def _interp_cerrada(P, N, u_acum, Ltot, u):
    """Puntos y normales sobre la polilínea cerrada en los parámetros de arco ``u`` (periódicos)."""
    u = np.mod(u, Ltot)
    k = np.clip(np.searchsorted(u_acum, u, side="right") - 1, 0, len(P) - 1)
    t = (u - u_acum[k]) / np.maximum(u_acum[k + 1] - u_acum[k], 1e-300)
    k2 = (k + 1) % len(P)
    X = P[k] + t[:, None] * (P[k2] - P[k])
    Nn = N[k] + t[:, None] * (N[k2] - N[k])
    return X, Nn / np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-300)


def _extremo(q, u_acum, Ltot, signo, ventana):
    """Parámetro de arco del extremo (máx si signo>0) de q sobre la polilínea cerrada: vértice
    de la parábola ajustada por mínimos cuadrados a los puntos a menos de ``ventana`` mm de arco
    del vértice extremo (no depende de cómo caen las facetas)."""
    i = int(np.argmax(signo * q))
    du = np.mod(u_acum[:-1] - u_acum[i] + Ltot / 2, Ltot) - Ltot / 2
    sel = np.abs(du) <= ventana
    if sel.sum() >= 3:
        x, y = du[sel], signo * q[sel]
        a, b, _ = np.polyfit(x, y, 2)
        if a < 0:
            xv = -b / (2 * a)
            if abs(xv) <= ventana:
                return float(np.mod(u_acum[i] + xv, Ltot))
    return float(u_acum[i])


def _param_mas_cercano(P, u_acum, Ltot, X):
    """Parámetro de arco del punto de la polilínea cerrada más cercano a X."""
    Q = np.vstack([P, P[:1]])
    A, B = Q[:-1], Q[1:]
    AB = B - A
    t = np.clip(((X - A) * AB).sum(1) / np.maximum((AB * AB).sum(1), 1e-300), 0, 1)
    d = np.linalg.norm(A + t[:, None] * AB - X, axis=1)
    k = int(np.argmin(d))
    return float(u_acum[k] + t[k] * (u_acum[k + 1] - u_acum[k]))


def medias_secciones(m: TriMesh, eje: Eje, estaciones, apertura, lado: int, n_puntos: int,
                     margen: float = 0.0, radio=None, particion: bool = True,
                     suavizado: float = 0.02) -> list[MediaSeccion]:
    """Medias secciones del lado ``lado`` (−1: lado opuesto a la apertura, +1: lado de la apertura)
    en las estaciones dadas.

    Primera pasada: sección exacta en cada estación y sus dos puntos de partición (extremos en
    la dirección e = t × a, por mínimos cuadrados). Segunda pasada: las dos líneas de partición
    se suavizan a lo largo del tubo (spline con tolerancia ``suavizado`` mm, del orden del error
    de la malla) y cada media sección va de una a otra. Así el borde del patrón no hereda el
    zigzag de las facetas.

    Con ``particion=False`` cada fila es la sección completa abierta por la línea −e (patrón que
    envuelve el tubo entero, p. ej. laminado sobre mandril)."""
    from scipy.interpolate import splev, splprep
    a = np.asarray(apertura, float)
    datos = []
    for s in estaciones:
        c, t = eje.punto(s), eje.tangente(s)
        sec = seccion_mas_cercana(cortar_plano(m, c, t, radio), c)
        if sec is None or not es_estrellada(sec, t):
            continue                      # sin sección de tubo limpia: queda un hueco entre tramos
        # todas las secciones recorridas en el mismo sentido alrededor del eje (el encadenado del
        # corte no lo garantiza; sin esto la rejilla envolvente salta de una sección a la siguiente)
        Q = sec.P - c
        if (np.cross(Q, np.roll(Q, -1, axis=0)) @ t).sum() < 0:
            sec = type(sec)(sec.P[::-1].copy(), sec.N[::-1].copy(), sec.cerrada, sec.caras[::-1].copy())
        ap = a - (a @ t) * t
        if np.linalg.norm(ap) < 1e-6:
            raise ValueError("La apertura del molde es paralela al eje: no hay línea de partición")
        ap /= np.linalg.norm(ap)
        e = np.cross(t, ap)
        u_acum, Ltot = _param_cerrada(sec.P)
        q = (sec.P - c) @ e
        ventana = 0.08 * Ltot
        um = _extremo(q, u_acum, Ltot, -1, ventana)
        uM = _extremo(q, u_acum, Ltot, +1, ventana)
        Pm, _ = _interp_cerrada(sec.P, sec.N, u_acum, Ltot, np.array([um]))
        PM, _ = _interp_cerrada(sec.P, sec.N, u_acum, Ltot, np.array([uM]))
        datos.append((s, c, ap, sec, u_acum, Ltot, Pm[0], PM[0]))
    if len(datos) < 2:
        return []
    S = np.array([d[0] for d in datos])
    lineas = []
    for k in (6, 7):
        Q = np.array([d[k] for d in datos])
        if len(Q) >= 4 and suavizado > 0:
            tck, _ = splprep(Q.T, u=(S - S[0]) / max(S[-1] - S[0], 1e-300), k=3,
                             s=len(Q) * suavizado ** 2)
            Q = np.array(splev((S - S[0]) / max(S[-1] - S[0], 1e-300), tck)).T
        lineas.append(Q)
    filas = []
    for idx, (s, c, ap, sec, u_acum, Ltot, _, _) in enumerate(datos):
        P, Nn = sec.P, sec.N
        u_min = _param_mas_cercano(P, u_acum, Ltot, lineas[0][idx])
        if not particion:
            u_ini, largo, invertir = u_min, Ltot, False
        else:
            u_max = _param_mas_cercano(P, u_acum, Ltot, lineas[1][idx])
            largo_f = np.mod(u_max - u_min, Ltot)
            medio, _ = _interp_cerrada(P, Nn, u_acum, Ltot, np.array([u_min + 0.5 * largo_f]))
            if np.sign((medio[0] - c) @ ap) == lado:
                u_ini, largo, invertir = u_min, largo_f, False
            else:                      # el otro arco (de u_max a u_min); se invierte para que
                u_ini, largo, invertir = u_max, Ltot - largo_f, True   # j = 0 quede en −e
        # partido: vuelta sobre la otra mitad a cada lado; envolvente: solape de la costura (la
        # mitad del margen a cada extremo, ``margen`` mm de tela doble en la costura)
        mg = min(margen, 0.45 * (Ltot - largo)) if particion else 0.5 * margen
        uu = np.linspace(u_ini - mg, u_ini + largo + mg, n_puntos)
        X, NN = _interp_cerrada(P, Nn, u_acum, Ltot, uu)
        if invertir:
            X, NN = X[::-1], NN[::-1]
        total = largo + 2 * mg
        f0 = mg / total
        filas.append(MediaSeccion(s, X, NN, total, (f0, 1 - f0), largo, Ltot))
    return filas


def longitud_sobre_superficie(A, B, NA, NB):
    """Distancia sobre la superficie entre dos puntos próximos: arco de circunferencia cuya
    cuerda es AB y cuya curvatura es la normal en la dirección AB (de la variación de normales)."""
    c = B - A
    L = np.linalg.norm(c, axis=-1)
    u = c / np.maximum(L[..., None], 1e-300)
    kappa = np.abs(((NB - NA) * u).sum(-1)) / np.maximum(L, 1e-300)
    x = np.clip(kappa * L / 2, 0, 0.999999)
    corr = np.where(x > 1e-8, np.arcsin(x) / np.maximum(x, 1e-300), 1.0)
    return L * corr


@dataclass
class Desarrollo:
    G: np.ndarray            # (M, N, 3) rejilla sobre la superficie
    X: np.ndarray            # (M, N, 2) desarrollo plano
    s: np.ndarray            # (M,) estaciones
    filas: list              # MediaSeccion por fila
    residuo_max: float       # mayor discrepancia de longitud de arista (mm)
    residuo_rms: float
    invertir: bool = False   # triángulos de la rejilla al revés respecto a la normal de la malla

    def _F(self):
        M, N = self.G.shape[:2]
        F = _triangulos(M, N)
        return F[:, ::-1] if self.invertir else F

    @property
    def malla3d(self) -> TriMesh:
        """Superficie del trozo (rejilla), con las caras orientadas como la malla del molde."""
        return TriMesh(self.G.reshape(-1, 3), self._F())

    @property
    def malla2d(self) -> TriMesh:
        return TriMesh(np.c_[self.X.reshape(-1, 2), np.zeros(self.X.shape[0] * self.X.shape[1])],
                       self._F())


def _triangulos(M, N):
    idx = np.arange(M * N).reshape(M, N)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    return np.vstack([np.c_[a, b, c], np.c_[a, c, d]])


def _aristas_rejilla(M, N):
    idx = np.arange(M * N).reshape(M, N)
    ancho = np.c_[idx[:, :-1].ravel(), idx[:, 1:].ravel()]
    largo = np.c_[idx[:-1, :].ravel(), idx[1:, :].ravel()]
    d1 = np.c_[idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()]
    d2 = np.c_[idx[:-1, 1:].ravel(), idx[1:, :-1].ravel()]
    return ancho, np.vstack([largo, d1, d2])


def aplanar_por_longitudes(m3: TriMesh, E, l0, max_iter: int = 60, tol: float = 1e-7):
    """Posiciones planas (nv, 2) cuyas distancias en las aristas ``E`` se ajustan por mínimos
    cuadrados a las longitudes reales ``l0`` (Gauss-Newton desde el aplanado conformal escalado
    al área real)."""
    from ..geom.parametrizacion import lscm
    X = lscm(m3)
    A2 = TriMesh(np.c_[X, np.zeros(len(X))], m3.F).area
    X = X * np.sqrt(m3.area / max(A2, 1e-300))
    n = len(X)
    filas_J = np.repeat(np.arange(len(E)), 4)
    cols = np.c_[2 * E[:, 0], 2 * E[:, 0] + 1, 2 * E[:, 1], 2 * E[:, 1] + 1].ravel()
    mu = 1e-10
    for _ in range(max_iter):
        D = X[E[:, 0]] - X[E[:, 1]]
        L = np.linalg.norm(D, axis=1)
        u = D / np.maximum(L[:, None], 1e-300)
        r = L - l0
        vals = np.c_[u[:, 0], u[:, 1], -u[:, 0], -u[:, 1]].ravel()
        J = sp.csr_matrix((vals, (filas_J, cols)), shape=(len(E), 2 * n))
        H = (J.T @ J).tocsc() + mu * sp.identity(2 * n, format="csc")
        dx = spla.spsolve(H, -(J.T @ r)).reshape(-1, 2)
        dx -= dx.mean(0)                                 # sin deriva de traslación
        X = X + dx
        if np.abs(dx).max() < tol:
            break
    return X


def desarrollar(filas: list[MediaSeccion], max_iter: int = 60, tol: float = 1e-7) -> Desarrollo:
    """Desarrollo plano de la rejilla de medias secciones (ver el docstring del módulo)."""
    M, N = len(filas), len(filas[0].P)
    G = np.stack([f.P for f in filas])
    Nr = np.stack([f.N for f in filas])
    Gv, Nv = G.reshape(-1, 3), Nr.reshape(-1, 3)
    ancho, otras = _aristas_rejilla(M, N)
    # longitudes de referencia: a lo ancho, arco exacto de la sección; el resto sobre la superficie
    l_ancho = np.repeat([f.longitud / (N - 1) for f in filas], N - 1)
    l_otras = longitud_sobre_superficie(Gv[otras[:, 0]], Gv[otras[:, 1]], Nv[otras[:, 0]], Nv[otras[:, 1]])
    E = np.vstack([ancho, otras])
    l0 = np.r_[l_ancho, l_otras]
    m3 = TriMesh(Gv, _triangulos(M, N))
    X = aplanar_por_longitudes(m3, E, l0, max_iter, tol)
    D = X[E[:, 0]] - X[E[:, 1]]
    r = np.linalg.norm(D, axis=1) - l0
    # orientación sin reflejos: el patrón se ve desde el lado hacia el que apuntan las normales
    # de la malla (en un molde hembra con normales hacia fuera de la pieza, la cara que toca
    # el molde)
    F3 = m3.F
    o3 = np.einsum("ij,ij->i", np.cross(Gv[F3[:, 1]] - Gv[F3[:, 0]], Gv[F3[:, 2]] - Gv[F3[:, 0]]),
                   Nv[F3].mean(1))
    a2, b2 = X[F3[:, 1]] - X[F3[:, 0]], X[F3[:, 2]] - X[F3[:, 0]]
    o2 = a2[:, 0] * b2[:, 1] - a2[:, 1] * b2[:, 0]
    invertir = bool((o3 < 0).sum() > 0.5 * len(o3))   # rejilla recorrida al revés que la malla
    if (np.sign(o2) != np.sign(o3)).sum() > 0.5 * len(o2):
        X[:, 1] *= -1
    X = X.reshape(M, N, 2)
    # eje del tubo (sentido de las estaciones) según +x
    ejex = (X[-1] - X[0]).mean(0)
    ang = np.arctan2(ejex[1], ejex[0])
    R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    X = X @ R.T
    X -= X.reshape(-1, 2).min(0)
    return Desarrollo(G, X, np.array([f.s for f in filas]), list(filas),
                      float(np.abs(r).max()), float(np.sqrt((r ** 2).mean())), invertir)


def deformacion_celdas(d: Desarrollo):
    """Por triángulo de la rejilla: (σ1, σ2) valores singulares de la aplicación plano → pieza
    (1, 1 = sin deformación) y cizalla equivalente (cambio máximo de un ángulo recto, grados)."""
    m3, m2 = d.malla3d, d.malla2d
    F = m3.F
    e1, e2 = m3.V[F[:, 1]] - m3.V[F[:, 0]], m3.V[F[:, 2]] - m3.V[F[:, 0]]
    f1, f2 = m2.V[F[:, 1], :2] - m2.V[F[:, 0], :2], m2.V[F[:, 2], :2] - m2.V[F[:, 0], :2]
    Fm = np.stack([f1, f2], -1)                       # (nf, 2, 2)
    Em = np.stack([e1, e2], -1)                       # (nf, 3, 2)
    det = Fm[:, 0, 0] * Fm[:, 1, 1] - Fm[:, 0, 1] * Fm[:, 1, 0]
    bien = np.abs(det) > 1e-12
    s1, s2 = np.full(len(F), 10.0), np.full(len(F), 0.1)
    if bien.any():
        s = np.linalg.svd(Em[bien] @ np.linalg.inv(Fm[bien]), compute_uv=False)
        s1[bien], s2[bien] = s[:, 0], s[:, 1]
    # máximo cambio de un ángulo recto bajo una aplicación de valores singulares s1, s2
    cizalla = np.degrees(np.arcsin(np.clip((s1 ** 2 - s2 ** 2) / (s1 ** 2 + s2 ** 2), -1, 1)))
    return s1, s2, cizalla
