"""Salidas del patronaje: DXF por patrón (1:1, mm), DXF con todos, tabla de precisión (Excel/CSV)
e informe PDF (una hoja por patrón con el plano acotado, dónde va en la pieza y su precisión)."""
from __future__ import annotations

import csv
import os

import numpy as np

COLUMNAS = [
    ("nombre", "Patrón"), ("zona", "Zona"), ("lado", "Mitad"), ("largo_mm", "Largo en pieza (mm)"),
    ("ancho_corte_mm", "Ancho de corte (mm)"), ("largo_corte_mm", "Largo de corte (mm)"),
    ("area_corte_mm2", "Área de corte (mm²)"), ("area_3d_mm2", "Área sobre la pieza (mm²)"),
    ("error_seccion_max_mm", "Error de sección/arista máx. (mm)"),
    ("diferencia_forma_max_mm", "Diferencia con el tejido simulado (mm)"),
    ("cizalla_max", "Cizalla máx. del tejido (°)"), ("deformacion_max_%", "Deformación del desarrollo (%)"),
    ("fabricable", "Fabricable"), ("motivos", "Observaciones"),
]


def _area(P):
    return float(abs(0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])))


def fila_tabla(p) -> dict:
    i = p.informe
    c = p.contorno_corte
    return {
        "nombre": p.nombre, "zona": p.zona, "lado": {"I": "izquierda", "D": "derecha"}.get(p.lado, p.lado),
        "largo_mm": round(p.s1 - p.s0, 1),
        "ancho_corte_mm": round(float(np.ptp(c[:, 1])), 1), "largo_corte_mm": round(float(np.ptp(c[:, 0])), 1),
        "area_corte_mm2": round(_area(c), 0), "area_3d_mm2": round(i.get("area_3d_mm2", 0), 0),
        "error_seccion_max_mm": round(i.get("error_seccion_max_mm", 0), 3),
        "diferencia_forma_max_mm": round(i.get("diferencia_forma_max_mm", 0), 2),
        "cizalla_max": round(i.get("cizalla_max", 0), 1),
        "deformacion_max_%": round(i.get("deformacion_max_%", 0), 2),
        "fabricable": "sí" if p.fabricable else "NO",
        "motivos": "; ".join(i.get("motivos", [])),
    }


def _doc():
    from ..salidas.dxf import _doc as doc_base
    doc = doc_base()
    if "REFERENCIA" not in doc.layers:
        doc.layers.add("REFERENCIA", color=4)
    return doc


def dibujar(msp, p, dx=0.0, dy=0.0):
    off = np.array([dx, dy])
    msp.add_lwpolyline([tuple(x) for x in p.contorno_corte + off], close=True, dxfattribs={"layer": "CORTE"})
    msp.add_lwpolyline([tuple(x) for x in p.contorno_neto + off], close=True, dxfattribs={"layer": "NETO"})
    if len(p.cresta) >= 2:
        msp.add_lwpolyline([tuple(x) for x in p.cresta + off], dxfattribs={"layer": "REFERENCIA"})
    c = p.contorno_neto.mean(0) + off
    alto = float(np.ptp(p.contorno_corte[:, 1]))
    tam = max(4.0, min(20.0, alto / 10))
    # flecha según +x: eje del tubo / dirección principal (0° del tejido)
    a, b = c - [3 * tam, 0], c + [3 * tam, 0]
    msp.add_line(tuple(a), tuple(b), dxfattribs={"layer": "FIBRA"})
    msp.add_line(tuple(b), tuple(b + [-0.8 * tam, 0.35 * tam]), dxfattribs={"layer": "FIBRA"})
    msp.add_line(tuple(b), tuple(b + [-0.8 * tam, -0.35 * tam]), dxfattribs={"layer": "FIBRA"})
    t = msp.add_text(p.nombre, dxfattribs={"layer": "TEXTO", "height": tam * 0.7})
    t.set_placement(tuple(c + [-3 * tam, 0.8 * tam]))


def exportar_dxf(patrones, carpeta) -> list[str]:
    os.makedirs(carpeta, exist_ok=True)
    rutas = []
    for p in patrones:
        doc = _doc()
        dibujar(doc.modelspace(), p)
        r = os.path.join(carpeta, f"{p.nombre}.dxf")
        doc.saveas(r)
        rutas.append(r)
    doc = _doc()
    msp = doc.modelspace()
    y = 0.0
    for p in patrones:
        c = p.contorno_corte
        dibujar(msp, p, -c[:, 0].min(), y - c[:, 1].min())
        y += float(np.ptp(c[:, 1])) + 20
    r = os.path.join(carpeta, "todos_los_patrones.dxf")
    doc.saveas(r)
    rutas.append(r)
    return rutas


def exportar_tabla(patrones, ruta_base) -> list[str]:
    filas = [fila_tabla(p) for p in patrones]
    rutas = []
    with open(ruta_base + ".csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([t for _, t in COLUMNAS])
        for fl in filas:
            w.writerow([fl[k] for k, _ in COLUMNAS])
    rutas.append(ruta_base + ".csv")
    try:
        import xlsxwriter
        wb = xlsxwriter.Workbook(ruta_base + ".xlsx")
        ws = wb.add_worksheet("Patrones")
        cab = wb.add_format({"bold": True, "bg_color": "#DDE8F5", "text_wrap": True, "valign": "top"})
        mal = wb.add_format({"bg_color": "#F8D7DA"})
        for j, (_, t) in enumerate(COLUMNAS):
            ws.write(0, j, t, cab)
            ws.set_column(j, j, 14 if j else 22)
        ws.set_column(len(COLUMNAS) - 1, len(COLUMNAS) - 1, 60)
        for i, fl in enumerate(filas, 1):
            fmt = None if fl["fabricable"] == "sí" else mal
            for j, (k, _) in enumerate(COLUMNAS):
                ws.write(i, j, fl[k], fmt)
        ws.freeze_panes(1, 1)
        wb.close()
        rutas.append(ruta_base + ".xlsx")
    except ImportError:
        pass
    return rutas


def _imagen_situacion(M, p, ruta):
    """Vista 3D del molde con la zona neta del patrón resaltada (si hay pyvista sin pantalla)."""
    try:
        import pyvista as pv
    except ImportError:
        return None
    d = p.desarrollo
    pv.OFF_SCREEN = True
    malla = pv.PolyData(M.V, np.c_[np.full(M.nf, 3), M.F].ravel())
    m3 = d.malla3d
    pieza = pv.PolyData(m3.V, np.c_[np.full(m3.nf, 3), m3.F].ravel())
    pl = pv.Plotter(off_screen=True, window_size=(900, 600))
    pl.add_mesh(malla, color="#d9d9d9")
    pl.add_mesh(pieza, color="#1f5fa8")
    n = m3.face_normals.mean(0)
    n = n / max(np.linalg.norm(n), 1e-12)
    pl.view_vector(n)
    pl.reset_camera()
    pl.camera.zoom(1.15)
    pl.screenshot(ruta)
    pl.close()
    return ruta


def informe_pdf(patrones, ruta, M=None, titulo="Patrones de corte"):
    import tempfile

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    tmp = tempfile.mkdtemp()
    with PdfPages(ruta) as pdf:
        # portada / resumen
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.text(0.05, 0.93, titulo, fontsize=18, weight="bold")
        n_ok = sum(p.fabricable for p in patrones)
        fig.text(0.05, 0.89, f"{len(patrones)} patrones · {n_ok} fabricables · cotas en mm, escala 1:1 en los DXF",
                 fontsize=10)
        filas = [fila_tabla(p) for p in patrones]
        cols = ["nombre", "lado", "largo_corte_mm", "ancho_corte_mm", "error_seccion_max_mm",
                "diferencia_forma_max_mm", "cizalla_max", "fabricable"]
        cab = ["Patrón", "Mitad", "Largo", "Ancho", "Error sec.", "Dif. tejido", "Cizalla °", "Fabr."]
        por_hoja = 34
        for k in range(0, len(filas), por_hoja):
            if k:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([0.05, 0.05, 0.9, 0.8])
            ax.axis("off")
            t = ax.table(cellText=[[str(f[c]) for c in cols] for f in filas[k:k + por_hoja]],
                         colLabels=cab, loc="upper left", cellLoc="center")
            t.auto_set_font_size(False)
            t.set_fontsize(7.5)
            t.scale(1, 1.15)
        pdf.savefig(fig)
        plt.close(fig)
        for p in patrones:
            fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_axes([0.05, 0.38, 0.6, 0.52])
            ax.fill(*p.contorno_corte.T, fc="#dde8f5", ec="#1f5fa8", lw=1.2, label="corte")
            ax.plot(*np.vstack([p.contorno_neto, p.contorno_neto[:1]]).T, "-", c="#2ca02c", lw=1, label="neto")
            if len(p.cresta) >= 2:
                ax.plot(*p.cresta.T, "--", c="#17becf", lw=0.8, label="línea de referencia")
            c = p.contorno_neto.mean(0)
            w = float(np.ptp(p.contorno_corte[:, 0]))
            ax.annotate("", xy=(c[0] + 0.15 * w, c[1]), xytext=(c[0] - 0.15 * w, c[1]),
                        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))
            ax.text(c[0], c[1] + 0.03 * w, "0° (eje)", color="#d62728", ha="center", fontsize=8)
            ax.set_aspect("equal")
            ax.grid(alpha=0.3)
            ax.set_xlabel("mm")
            ax.legend(fontsize=8, loc="upper right")
            fig.text(0.05, 0.94, p.nombre, fontsize=16, weight="bold")
            fl = fila_tabla(p)
            fig.text(0.05, 0.91, f"Zona {p.zona} · mitad {fl['lado'] or '—'} · corte "
                     f"{fl['largo_corte_mm']} × {fl['ancho_corte_mm']} mm · área {fl['area_corte_mm2']:.0f} mm²",
                     fontsize=10)
            texto = [f"{t}: {fl[k]}" for k, t in COLUMNAS[4:-1]]
            if fl["motivos"]:
                texto.append("Observaciones: " + fl["motivos"])
            fig.text(0.05, 0.05, "\n".join(texto), fontsize=9, va="bottom", family="monospace")
            if M is not None:
                img = _imagen_situacion(M, p, os.path.join(tmp, "s.png"))
                if img:
                    ax2 = fig.add_axes([0.66, 0.38, 0.32, 0.52])
                    ax2.imshow(plt.imread(img))
                    ax2.axis("off")
                    ax2.set_title("Situación en la pieza", fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
    return ruta


def exportar_todo(patrones, carpeta, M=None, titulo="Patrones de corte") -> list[str]:
    os.makedirs(carpeta, exist_ok=True)
    rutas = exportar_dxf(patrones, os.path.join(carpeta, "dxf"))
    rutas += exportar_tabla(patrones, os.path.join(carpeta, "precision_patrones"))
    rutas.append(informe_pdf(patrones, os.path.join(carpeta, "patrones.pdf"), M, titulo))
    return rutas
