"""Patronaje por secciones: exactitud en superficies desarrollables y división limpia."""
import numpy as np

from laminado.geom.malla import TriMesh
from laminado.patronaje.desarrollo import desarrollar, medias_secciones
from laminado.patronaje.libres import patronar_molde
from laminado.patronaje.patrones import OpcionesPatronaje, patrones_tubo
from laminado.patronaje.secciones import cortar_plano, seguir_eje


def tubo(r0, r1, L, h=1.5):
    """Cilindro (r0 = r1) o tronco de cono abierto, eje X."""
    nt = int(np.ceil(2 * np.pi * max(r0, r1) / h))
    nx = int(np.ceil(L / h)) + 1
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    x = np.linspace(0, L, nx)
    X, T = np.meshgrid(x, th, indexing="ij")
    R = r0 + (r1 - r0) * X / L
    V = np.c_[X.ravel(), (R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]
    idx = np.arange(nx * nt).reshape(nx, nt)
    j1 = np.roll(idx, -1, axis=1)
    a, b, c, d = idx[:-1].ravel(), idx[1:].ravel(), j1[1:].ravel(), j1[:-1].ravel()
    return TriMesh(V, np.vstack([np.c_[a, b, c], np.c_[a, c, d]]))


def test_corte_plano_exacto():
    m = tubo(20, 20, 50)
    secs = cortar_plano(m, (25, 0, 0), (1, 0, 0))
    assert len(secs) == 1 and secs[0].cerrada
    # polígono inscrito de nt lados: perímetro exacto de la malla
    nt = int(np.ceil(2 * np.pi * 20 / 1.5))
    assert abs(secs[0].longitud - 2 * nt * 20 * np.sin(np.pi / nt)) < 1e-9


def test_cono_desarrollo_exacto():
    """Media sección = π·r; cada sección se desarrolla como un arco de radio r·g/(r0 − r1)
    (g: generatriz); el borde de partición mide lo mismo en plano que en la pieza."""
    r0, r1, L = 25.0, 15.0, 200.0
    m = tubo(r0, r1, L)
    eje = seguir_eje(m, paso=4.0)
    assert abs(eje.tangente(eje.longitud / 2) @ [1, 0, 0]) > 0.99999
    ss = np.linspace(0, eje.longitud, 60)
    filas = medias_secciones(m, eje, ss, (0, 0, 1), -1, 41)
    d = desarrollar(filas)
    xs = eje.punto(d.s)[:, 0]
    r = r0 + (r1 - r0) * xs / L
    nt = int(np.ceil(2 * np.pi * r0 / 1.5))
    poli = np.sin(np.pi / nt) * nt / np.pi          # perímetro del polígono / perímetro del círculo
    assert np.abs([f.longitud_neta for f in d.filas] - np.pi * r * poli).max() < 0.02
    fila = np.linalg.norm(np.diff(d.X, axis=1), axis=2).sum(1)
    assert np.abs(fila - [f.longitud for f in d.filas]).max() < 0.01
    g = np.linalg.norm(np.diff(d.X[:, 0], axis=0), axis=1).sum()
    assert abs(g - np.hypot(xs[-1] - xs[0], r[-1] - r[0])) < 0.05
    gen = np.hypot(L, r0 - r1)
    for i in (0, len(d.X) // 2, -1):
        a, b, c = d.X[i][0], d.X[i][len(d.X[i]) // 2], d.X[i][-1]
        A, B, C = np.linalg.norm(b - c), np.linalg.norm(a - c), np.linalg.norm(a - b)
        s = (A + B + C) / 2
        R = A * B * C / (4 * np.sqrt(s * (s - A) * (s - B) * (s - C)))
        assert abs(R - r[i] * gen / (r0 - r1)) < 0.2       # radio ≈ 300–500 mm
    assert d.residuo_max < 0.01


def test_cilindro_envolvente():
    """Por defecto (como en taller) un tubo recto es un único patrón que envuelve toda la vuelta:
    ancho = perímetro + solape de la costura, largo = el del tubo."""
    m = tubo(20, 20, 160, h=2.0)
    pats = patrones_tubo(m, "T", OpcionesPatronaje(apertura=(0, 0, 1), orientaciones=(0.0, 45.0),
                                                   h_simulacion=3.0))
    assert len(pats) == 1 and pats[0].fabricable, [p.informe["motivos"] for p in pats]
    nt = int(np.ceil(2 * np.pi * 20 / 2.0))
    perimetro = 2 * nt * 20 * np.sin(np.pi / nt)
    assert abs(np.ptp(pats[0].contorno_neto[:, 1]) - perimetro) < 0.2
    assert abs(np.ptp(pats[0].contorno_corte[:, 1]) - (perimetro + 10.0)) < 0.3


def test_cilindro_un_patron_por_mitad():
    """Con partición: un único patrón por mitad, rectangular, fabricable y de la medida exacta."""
    m = tubo(20, 20, 160, h=2.0)
    pats = patrones_tubo(m, "T", OpcionesPatronaje(apertura=(0, 0, 1), orientaciones=(0.0, 45.0),
                                                   h_simulacion=3.0, particion_tubos=True))
    assert [p.lado for p in pats] == ["I", "D"]
    for p in pats:
        assert p.fabricable, p.informe["motivos"]
        assert p.informe["cizalla_max"] < 2.0
        assert p.informe["diferencia_forma_max_mm"] < 0.5
        n = p.contorno_neto
        nt = int(np.ceil(2 * np.pi * 20 / 2.0))
        ancho = np.pi * 20 * np.sin(np.pi / nt) * nt / np.pi
        assert abs(np.ptp(n[:, 1]) - ancho) < 0.1
        assert abs(np.ptp(n[:, 0]) - (p.s1 - p.s0)) < 0.1
        # el corte añade la vuelta de partición (10 mm por lado)
        assert abs(np.ptp(p.contorno_corte[:, 1]) - (ancho + 20)) < 0.2


def test_patronaje_molde_cubre_todo():
    """Tubo con un casquete (unión no tubular): el tubo por secciones y el casquete con patrones
    libres; todo fabricable."""
    m = tubo(20, 20, 120, h=2.5)
    # casquete semiesférico en x = 120
    n = 16
    th = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi * 20 / 2.5)), endpoint=False)
    V = [m.V]
    F = [m.F]
    nt = len(th)
    base = np.arange(m.nv - nt, m.nv)
    prev = base
    k = m.nv
    for i in range(1, n):
        phi = np.pi / 2 * i / n
        anillo = np.c_[120 + 20 * np.sin(phi) + 0 * th, 20 * np.cos(phi) * np.cos(th), 20 * np.cos(phi) * np.sin(th)]
        V.append(anillo)
        cur = np.arange(k, k + nt)
        k += nt
        j1 = np.roll(np.arange(nt), -1)
        F.append(np.c_[prev, cur, cur[j1]])
        F.append(np.c_[prev, cur[j1], prev[j1]])
        prev = cur
    V.append([[140.0, 0, 0]])
    F.append(np.c_[prev, np.full(nt, k), prev[np.roll(np.arange(nt), -1)]])
    M = TriMesh(np.vstack(V), np.vstack(F))
    tubo_m = M.face_centroids[:, 0] < 115
    op = OpcionesPatronaje(apertura=(0, 0, 1), orientaciones=(0.0,), h_simulacion=2.0, longitud_min=12.0)
    pats = patronar_molde(M, {"TUBO": tubo_m}, op)
    assert any(p.zona == "TUBO" for p in pats) and any(p.zona == "RESTO" for p in pats)
    assert all(p.fabricable for p in pats), [(p.nombre, p.informe["motivos"]) for p in pats]
