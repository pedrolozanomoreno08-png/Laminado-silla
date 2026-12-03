"""Secciones planas exactas de una malla y eje de un tubo.

Corte plano–triángulo exacto (sin remallar), encadenado de segmentos en polilíneas y
seguimiento del eje de un tubo (curvo o cónico): el eje es la curva cuyos planos
perpendiculares cortan la superficie en secciones con el centroide sobre la propia curva."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import splev, splprep

from ..geom.malla import TriMesh


@dataclass
class Seccion:
    """Polilínea de corte de la malla con un plano (puntos en orden, normales de la superficie)."""
    P: np.ndarray                    # (n, 3) puntos
    N: np.ndarray                    # (n, 3) normal de la superficie en cada punto
    cerrada: bool
    caras: np.ndarray = field(default_factory=lambda: np.zeros(0, int))   # cara de cada tramo

    @property
    def longitud(self) -> float:
        Q = np.vstack([self.P, self.P[:1]]) if self.cerrada else self.P
        return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())

    @property
    def centroide(self) -> np.ndarray:
        """Centroide de la polilínea (ponderado por longitud de tramo)."""
        Q = np.vstack([self.P, self.P[:1]]) if self.cerrada else self.P
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1)
        M = 0.5 * (Q[1:] + Q[:-1])
        return (M * L[:, None]).sum(0) / max(L.sum(), 1e-300)


def cortar_plano(m: TriMesh, origen, normal, radio: float | None = None) -> list[Seccion]:
    """Intersección exacta de la malla con el plano (origen, normal).

    Si se da ``radio`` sólo se consideran los triángulos con algún vértice a menos de ``radio``
    del origen (para no mezclar con otras partes de la pieza que el plano también corta).
    Cada punto de corte se calcula sobre la arista (interpolación lineal exacta de la
    malla) y se identifica por la arista, de modo que los tramos se encadenan sin tolerancias."""
    o = np.asarray(origen, float)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    V, F = m.V, m.F
    d = (V - o) @ n
    h = float(np.mean(m.edge_lengths)) if m.nf else 1.0
    d = np.where(np.abs(d) < 1e-9 * h, 1e-9 * h, d)          # ningún vértice justo en el plano
    s = d[F] > 0
    cruza = s.any(1) & ~s.all(1)
    if radio is not None:
        cerca = (np.linalg.norm(V - o, axis=1) <= radio)[F].any(1)
        cruza &= cerca
    caras = np.nonzero(cruza)[0]
    if len(caras) == 0:
        return []
    Nf = m.face_normals
    # dos aristas cortadas por cara
    claves, puntos = {}, []
    seg = []
    for f in caras:
        tri = F[f]
        ext = []
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            if (d[a] > 0) != (d[b] > 0):
                key = (a, b) if a < b else (b, a)
                if key not in claves:
                    t = d[key[0]] / (d[key[0]] - d[key[1]])
                    claves[key] = len(puntos)
                    puntos.append(V[key[0]] + t * (V[key[1]] - V[key[0]]))
                ext.append(claves[key])
        if len(ext) == 2:
            seg.append((ext[0], ext[1], f))
    P = np.asarray(puntos)
    # normal en cada punto: media de las normales de las caras que lo comparten
    Np = np.zeros_like(P)
    vecinos: dict[int, list] = {}
    for a, b, f in seg:
        Np[a] += Nf[f]
        Np[b] += Nf[f]
        vecinos.setdefault(a, []).append((b, f))
        vecinos.setdefault(b, []).append((a, f))
    Np /= np.maximum(np.linalg.norm(Np, axis=1, keepdims=True), 1e-300)
    # encadenado
    usado = set()
    secciones = []
    extremos = [k for k, v in vecinos.items() if len(v) == 1]
    orden_ini = extremos + [k for k in vecinos if k not in extremos]
    visit = set()
    for ini in orden_ini:
        if ini in visit:
            continue
        cadena, cf = [ini], []
        visit.add(ini)
        actual = ini
        while True:
            sig = None
            for b, f in vecinos[actual]:
                e = (min(actual, b), max(actual, b), f)
                if e not in usado:
                    usado.add(e)
                    sig = (b, f)
                    break
            if sig is None:
                break
            b, f = sig
            cf.append(f)
            if b == ini:
                break
            cadena.append(b)
            visit.add(b)
            actual = b
        cerrada = len(cadena) > 2 and len(cf) == len(cadena)
        if len(cadena) >= 2:
            secciones.append(Seccion(P[cadena], Np[cadena], cerrada, np.asarray(cf, int)))
    return secciones


def seccion_mas_cercana(secciones: list[Seccion], punto) -> Seccion | None:
    """La sección cerrada que rodea mejor al punto (centroide más próximo); si no hay
    cerradas, None."""
    cerr = [s for s in secciones if s.cerrada and len(s.P) >= 6]
    if not cerr:
        return None
    p = np.asarray(punto, float)
    return min(cerr, key=lambda s: np.linalg.norm(s.centroide - p))


def es_estrellada(sec: Seccion, normal, tol_grados: float = 2.0) -> bool:
    """¿La sección es «estrellada» respecto a su centroide (cada rayo desde el centro la corta una
    sola vez)? Es lo que distingue la sección de un tubo de la de dos tubos fundidos en una unión:
    el ángulo polar de los puntos alrededor del centro avanza siempre en el mismo sentido."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    c = sec.centroide
    a = np.cross(n, [1.0, 0, 0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(n, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    Q = sec.P - c
    ang = np.unwrap(np.arctan2(Q @ b, Q @ a))
    d = np.diff(np.r_[ang, ang[0] + np.sign(ang[-1] - ang[0]) * 2 * np.pi])
    sentido = np.sign(d.sum())
    if sentido == 0 or abs(abs(d.sum()) - 2 * np.pi) > 0.1:
        return False                      # el centro no queda dentro de la sección
    return bool((sentido * d >= -np.radians(tol_grados)).all())


@dataclass
class Eje:
    """Eje de un tubo: curva suave c(s) parametrizada por longitud de arco [0, L]."""
    tck: tuple
    longitud: float
    estaciones: np.ndarray          # s de las secciones limpias usadas para ajustarlo
    perimetros: np.ndarray

    def punto(self, s):
        u = np.clip(np.asarray(s, float) / self.longitud, 0, 1)
        return np.array(splev(u, self.tck)).T

    def tangente(self, s):
        u = np.clip(np.asarray(s, float) / self.longitud, 0, 1)
        t = np.array(splev(u, self.tck, der=1)).T
        return t / np.linalg.norm(t, axis=-1, keepdims=True)


def _ajustar(centros: np.ndarray, tol: float):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centros, axis=0), axis=1))]
    u = L / L[-1]
    k = min(3, len(centros) - 1)
    tck, _ = splprep(centros.T, u=u, k=k, s=len(centros) * tol ** 2)
    # longitud de arco de la curva ajustada (muestreo fino)
    uu = np.linspace(0, 1, 2001)
    Q = np.array(splev(uu, tck)).T
    Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    # reparametrizar por longitud de arco
    tck2, _ = splprep(Q[::4].T, u=Ls[::4] / Ls[-1], k=3, s=0)
    return tck2, float(Ls[-1])


def seguir_eje(m: TriMesh, paso: float = 4.0, tol: float = 0.01, max_iter: int = 15,
               salto_perimetro: float = 0.15, semilla=None, direccion=None) -> Eje:
    """Eje del tubo formado por la malla ``m`` (una zona tubular).

    1. Arranque: centro y dirección principal de los vértices (o ``semilla``/``direccion``).
    2. Avance a pasos ``paso`` en los dos sentidos: se corta con el plano perpendicular a la
       dirección actual, se toma la sección cerrada que rodea al punto y su centroide; la nueva
       dirección es la de los dos últimos centroides. Se para donde la sección deja de ser
       cerrada (borde de la zona) o su perímetro salta más de ``salto_perimetro`` (unión con
       otro tubo).
    3. Punto fijo: curva suave por los centroides, nuevas secciones perpendiculares a ella,
       nuevos centroides…, hasta que el eje se mueve menos de ``tol`` mm."""
    V = m.V
    if direccion is None:
        w, U = np.linalg.eigh(np.cov((V - V.mean(0)).T))
        t0 = U[:, -1]
    else:
        t0 = np.asarray(direccion, float) / np.linalg.norm(direccion)
    base = V.mean(0) if semilla is None else np.asarray(semilla, float)
    proy = (V - base) @ t0
    ext = float(np.ptp(proy))
    # semilla: el primer punto (desde el centro hacia fuera) con una sección de tubo limpia
    candidatos = [base] if semilla is not None else []
    for q in (0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.8, 0.12, 0.88):
        candidatos.append(base + np.quantile(proy, q) * t0)
    s0 = None
    for cand in candidatos:
        sec = seccion_mas_cercana(cortar_plano(m, cand, t0), cand)
        if sec is not None and es_estrellada(sec, t0):
            s0, c0 = sec, cand
            break
    if s0 is None:
        raise ValueError("La zona no tiene ninguna sección de tubo limpia (cerrada y sin uniones): "
                         "no es un tubo")
    radio = max(np.linalg.norm(s0.P - s0.centroide, axis=1).max() * 3.0, 4 * paso)
    c0 = s0.centroide

    def valida(c, t, per, dl):
        p = c + dl * t
        sec = seccion_mas_cercana(cortar_plano(m, p, t, radio), p)
        if sec is None or abs(sec.longitud - per) > salto_perimetro * per or not es_estrellada(sec, t):
            return None
        if np.linalg.norm(sec.centroide - p) > 0.5 * dl + 0.3 * np.sqrt(sec.longitud):
            return None
        return sec

    def marchar(sentido):
        cs, ps = [], []
        c, t, per = c0.copy(), t0 * sentido, s0.longitud
        for _ in range(int(2 * ext / paso) + 10):
            sec = valida(c, t, per, paso)
            if sec is None:
                # última sección limpia antes del borde o de la unión (bisección a 0,1 mm)
                lo, hi, mejor = 0.0, paso, None
                while hi - lo > 0.1:
                    mid = 0.5 * (lo + hi)
                    sm = valida(c, t, per, mid)
                    if sm is None:
                        hi = mid
                    else:
                        lo, mejor = mid, sm
                if mejor is not None and lo > 0.05 * paso:
                    cs.append(mejor.centroide)
                    ps.append(mejor.longitud)
                break
            cn = sec.centroide
            tn = cn - c
            t = tn / np.linalg.norm(tn)
            c, per = cn, sec.longitud
            cs.append(c)
            ps.append(per)
        return cs, ps

    a, pa = marchar(-1)
    b, pb = marchar(+1)
    centros = np.array(a[::-1] + [c0] + b)
    if len(centros) < 4:
        raise ValueError("Zona demasiado corta para seguir un eje")
    tck, L = _ajustar(centros, tol)
    for _ in range(max_iter):
        eje = Eje(tck, L, np.zeros(0), np.zeros(0))
        ss = np.r_[np.arange(0.0, L, paso), L]
        nuevos, sv, pv = [], [], []
        for s in ss:
            p, t = eje.punto(s), eje.tangente(s)
            sec = seccion_mas_cercana(cortar_plano(m, p, t, radio), p)
            if sec is None or not es_estrellada(sec, t):
                continue
            nuevos.append(sec.centroide)
            sv.append(s)
            pv.append(sec.longitud)
        nuevos = np.array(nuevos)
        if len(nuevos) < 4:
            raise ValueError("Tramo de tubo demasiado corto")
        cambio = np.linalg.norm(nuevos - eje.punto(np.array(sv)), axis=1).max()
        tck, L = _ajustar(nuevos, tol)
        if cambio < tol:
            break
    eje = Eje(tck, L, np.array(sv), np.array(pv))
    return eje
