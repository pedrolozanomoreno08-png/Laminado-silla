"""Diálogos auxiliares de la ventana principal."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class DialogoCobertura(QtWidgets.QDialog):
    """Opciones de la cobertura completa automática."""

    def __init__(self, padre, proyecto):
        super().__init__(padre)
        self.p = proyecto
        self.setWindowTitle("Cobertura completa automática")
        f = QtWidgets.QFormLayout(self)
        expl = QtWidgets.QLabel(
            "Cubre toda la zona elegida con parches de tejido producibles (cada uno drapeado desde su "
            "propio centro, con la cizalla dentro del límite elegido) y solapados entre sí, hasta no dejar "
            "huecos. Se crea una secuencia por orientación. En piezas grandes puede tardar varios minutos.")
        expl.setWordWrap(True)
        f.addRow(expl)
        self.mat = QtWidgets.QComboBox()
        self.mat.addItems([k for k, v in proyecto.materiales.items() if v.tipo != "nucleo"])
        f.addRow("Material", self.mat)
        self.ori = QtWidgets.QLineEdit("0, 45, -45")
        self.ori.setToolTip("Una capa de cobertura completa por cada orientación")
        f.addRow("Orientaciones (°)", self.ori)
        self.ref = QtWidgets.QComboBox()
        self.ref.addItem("Eje local de cada tubo / zona", "eje")
        for n in proyecto.rosetas:
            if not n.startswith("Eje "):
                self.ref.addItem(f"Roseta: {n}", n)
        f.addRow("0° respecto a", self.ref)
        self.zona = QtWidgets.QListWidget()
        self.zona.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for n in proyecto.molde.selecciones:
            if not n.startswith("_"):
                self.zona.addItem(n)
        self.zona.setMaximumHeight(140)
        f.addRow("Zona (ninguna = molde entero)", self.zona)
        self.regiones = QtWidgets.QListWidget()
        self.regiones.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for n in proyecto.molde.selecciones:
            if not n.startswith("_"):
                self.regiones.addItem(n)
        self.regiones.setMaximumHeight(140)
        self.regiones.setToolTip("Se intenta cubrir cada una con una sola pieza (p.ej. cada tubo) antes de "
                                 "rellenar lo que quede con parches automáticos. Para un molde de dos conchas, "
                                 "elige como zona una mitad y como regiones los tubos.")
        f.addRow("Regiones (un parche por región, opcional)", self.regiones)
        self.solape = QtWidgets.QDoubleSpinBox()
        self.solape.setRange(0, 100)
        self.solape.setValue(15)
        self.solape.setSuffix(" mm")
        f.addRow("Solape entre parches", self.solape)
        self.exceso_borde = QtWidgets.QDoubleSpinBox()
        self.exceso_borde.setRange(0, 100)
        self.exceso_borde.setValue(5)
        self.exceso_borde.setSuffix(" mm")
        self.exceso_borde.setToolTip("Tejido más allá de los bordes libres del molde (se recorta después)")
        f.addRow("Exceso en bordes de pieza", self.exceso_borde)
        self.radio = QtWidgets.QDoubleSpinBox()
        self.radio.setRange(20, 5000)
        self.radio.setValue(320)
        self.radio.setSuffix(" mm")
        f.addRow("Tamaño máximo de parche (radio)", self.radio)
        self.crit = QtWidgets.QComboBox()
        self.crit.addItem("Cizalla ≤ aviso (todo VERDE)", "aviso")
        self.crit.addItem("Cizalla ≤ límite (admite AMARILLO, menos parches)", "limite")
        f.addRow("Criterio", self.crit)
        self.pref = QtWidgets.QLineEdit("C")
        f.addRow("Prefijo de las capas", self.pref)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.resize(520, 560)

    def opciones(self):
        from ..modelo.cobertura import OpcionesCobertura
        try:
            oris = [float(x) for x in self.ori.text().replace(";", ",").split(",") if x.strip()]
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Orientaciones", "Escribe números separados por comas.")
            return []
        sels = [i.text() for i in self.zona.selectedItems()]
        regs = [i.text() for i in self.regiones.selectedItems()]
        pref = self.pref.text().strip() or "C"
        out = []
        for o in oris:
            out.append(OpcionesCobertura(
                material=self.mat.currentText(), orientacion=o, referencia=self.ref.currentData(),
                solape=self.solape.value(), exceso_borde=self.exceso_borde.value(), radio_max=self.radio.value(), criterio=self.crit.currentData(),
                selecciones=sels, regiones=regs, prefijo=f"{pref}{o:g}_", secuencia=f"Cobertura {o:g}°"))
        return out


class DialogoPatronaje(QtWidgets.QDialog):
    """Opciones del patronaje por secciones (patrones de corte de tubos y uniones)."""

    def __init__(self, padre, proyecto):
        super().__init__(padre)
        self.p = proyecto
        self.setWindowTitle("Patrones de corte por secciones")
        f = QtWidgets.QFormLayout(self)
        expl = QtWidgets.QLabel(
            "Genera los patrones de corte que cubren las zonas elegidas. Tubos: se sigue el eje, se corta "
            "una sección perpendicular cada pocos mm, cada sección se parte por la línea de partición del "
            "molde y el patrón es el desarrollo en plano que conserva la longitud real de cada sección. "
            "Uniones: desarrollo conservando la longitud de cada arista. Cada patrón se comprueba simulando "
            "el tejido; si no es fabricable o su forma depende de cómo se drapee más que la tolerancia, se "
            "corta con un corte recto y se repite.")
        expl.setWordWrap(True)
        f.addRow(expl)
        nombres = [n for n in proyecto.molde.selecciones if not n.startswith("_")]
        self.tubos = QtWidgets.QListWidget()
        self.tubos.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        self.uniones = QtWidgets.QListWidget()
        self.uniones.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for n in nombres:
            self.tubos.addItem(n)
            self.uniones.addItem(n)
        self.tubos.setMaximumHeight(130)
        self.uniones.setMaximumHeight(130)
        f.addRow("Zonas tubulares (por secciones)", self.tubos)
        self.uniones.setToolTip("Sólo para dar nombre a los patrones de lo que no cubren los tubos; lo que "
                                "quede fuera de cualquier zona se cubre igualmente (patrones «RESTO»).")
        f.addRow("Zonas de unión (opcional)", self.uniones)
        self.apertura = QtWidgets.QComboBox()
        self.apertura.addItem("Automática (normal al plano medio de la pieza)", None)
        for t, v in (("X", (1, 0, 0)), ("Y", (0, 1, 0)), ("Z", (0, 0, 1))):
            self.apertura.addItem(f"Eje {t}", v)
        f.addRow("Apertura del molde", self.apertura)
        self.particion = QtWidgets.QCheckBox("Uniones: un patrón por cada mitad del molde (dos conchas)")
        self.particion.setChecked(True)
        f.addRow("", self.particion)
        self.envolvente = QtWidgets.QCheckBox("Tubos: patrón envolvente (toda la vuelta, como en taller)")
        self.envolvente.setChecked(True)
        self.envolvente.setToolTip("Desmarcado: un patrón por cada mitad del molde también en los tubos")
        f.addRow("", self.envolvente)

        def caja(v, lo, hi, suf=" mm", dec=1):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(v)
            s.setSuffix(suf)
            return s
        self.paso = caja(2.0, 0.5, 20)
        f.addRow("Distancia entre secciones", self.paso)
        self.solape = caja(10.0, 0, 100)
        f.addRow("Solape entre patrones", self.solape)
        self.brazos = caja(30.0, 0, 200)
        self.brazos.setToolTip("Cuánto entran las piezas de unión sobre los tubos (brazos)")
        f.addRow("Brazos de las uniones sobre los tubos", self.brazos)
        self.margen = caja(10.0, 0, 100)
        self.margen.setToolTip("Tejido que pasa a la otra mitad del molde en la línea de partición")
        f.addRow("Vuelta en la línea de partición", self.margen)
        self.mat = QtWidgets.QComboBox()
        self.mat.addItems([k for k, v in proyecto.materiales.items() if v.tipo != "nucleo"])
        f.addRow("Material (cizalla admisible)", self.mat)
        self.ori = QtWidgets.QLineEdit("0, 45")
        self.ori.setToolTip("Cada patrón debe poder colocarse con el tejido a estas orientaciones respecto al "
                            "eje del tubo (±45 es simétrico: basta con 45)")
        f.addRow("Orientaciones a comprobar (°)", self.ori)
        self.tol = caja(3.0, 0.1, 20, dec=2)
        f.addRow("Tolerancia de forma", self.tol)
        self.lmin = caja(15.0, 5, 1000)
        f.addRow("Largo mínimo de un patrón", self.lmin)
        fila = QtWidgets.QHBoxLayout()
        self.carpeta = QtWidgets.QLineEdit()
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self._elegir)
        fila.addWidget(self.carpeta)
        fila.addWidget(b)
        f.addRow("Carpeta de salida (DXF, PDF, Excel)", fila)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.resize(600, 720)

    def _elegir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta de salida")
        if d:
            self.carpeta.setText(d)

    def opciones(self):
        from ..patronaje.patrones import OpcionesPatronaje
        try:
            oris = tuple(float(x) for x in self.ori.text().replace(";", ",").split(",") if x.strip())
        except ValueError:
            QtWidgets.QMessageBox.warning(self, "Orientaciones", "Escribe números separados por comas.")
            return None
        tubos = [i.text() for i in self.tubos.selectedItems()]
        if not tubos:
            QtWidgets.QMessageBox.warning(self, "Zonas", "Elige al menos una zona tubular.")
            return None
        mat = self.p.materiales[self.mat.currentText()]
        op = OpcionesPatronaje(apertura=self.apertura.currentData(), particion=self.particion.isChecked(),
                               particion_tubos=not self.envolvente.isChecked(),
                               solape_union=self.brazos.value(),
                               paso_secciones=self.paso.value(), solape=self.solape.value(),
                               margen_particion=self.margen.value(), orientaciones=oris or (0.0,),
                               cizalla_max=mat.cizalla_limite, tolerancia_forma=self.tol.value(),
                               longitud_min=self.lmin.value())
        return op, tubos, [i.text() for i in self.uniones.selectedItems()], self.carpeta.text().strip()


del QtCore
