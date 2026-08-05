# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2016 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  For details see:
# https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html
# This notice must be embedded in or attached to all copies,
# including partial copies, of the software or any revisions
# or derivations thereof.
# === UCSF ChimeraX Copyright ===

from chimerax.core.tools import ToolInstance
'''
from chimerax.core.settings import Settings
from Qt.QtWidgets import QVBoxLayout, QGridLayout, QHBoxLayout, QLabel, QButtonGroup, QRadioButton, QWidget
from Qt.QtWidgets import QPushButton, QScrollArea, QMenu, QCheckBox, QLineEdit, QSpacerItem, QSizePolicy
from Qt.QtWidgets import QGroupBox, QInputDialog
from Qt.QtGui import QDoubleValidator, QIntValidator
from Qt.QtCore import Qt
from chimerax.core.commands import run
from chimerax.ui import tool_user_error
from chimerax.ui.widgets import ColorButton
from .cmd import builtin_presets

style_attrs = list(builtin_presets["simple"].keys())
'''

class MetalGeomTool(ToolInstance):

    #help = "help:user/tools/thermalellipsoids.html"
    coord_limit = 4.0

    def __init__(self, session, tool_name, *, session_data=None):
        ToolInstance.__init__(self, session, tool_name)

        '''
        from .settings import get_settings
        self.settings = get_settings(session)
        '''

        from chimerax.ui import MainToolWindow
        self.tool_window = tw = MainToolWindow(self, statusbar=True)
        parent = tw.ui_area
        from Qt.QtWidgets import QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QAbstractItemView
        from Qt.QtCore import Qt

        layout = QHBoxLayout()
        layout.setSpacing(2)
        parent.setLayout(layout)

        layout.addStretch(1)

        tables_layout = QVBoxLayout()
        layout.addLayout(tables_layout)

        tables_layout.addStretch(1)

        metal_buttons_layout = QHBoxLayout()
        tables_layout.addLayout(metal_buttons_layout)
        metal_buttons_layout.addStretch(1)
        from chimerax.atomic.widgets import AtomMenuButton
        def list_metals(ses=session):
            from chimerax.atomic import all_atoms
            atoms = all_atoms(session)
            return atoms.filter(atoms.elements.is_metal)
        self.metals_menu = AtomMenuButton(session, list_func=list_metals, add_numbering=True,
            autoselect=AtomMenuButton.AUTOSELECT_FIRST)
        if session_data:
            metal = session_data["settings"]["metal"]
            if metal:
                self.metals_menu.value = metal
        self.metals_menu.value_changed.connect(self._populate_table)
        metal_buttons_layout.addWidget(self.metals_menu)
        self.next_metal_button = QPushButton("Next metal")
        self.next_metal_button.clicked.connect(self._next_metal)
        metal_buttons_layout.addWidget(self.next_metal_button)
        metal_buttons_layout.addStretch(1)

        tables_layout.addStretch(1)

        tables_layout.addWidget(QLabel("Coordination Table"), alignment=Qt.AlignCenter)
        from chimerax.ui.widgets import ItemTable
        self.coordination_table = ct = ItemTable(allow_user_sorting=False)
        ct.add_column("Coordinator", str)
        from chimerax.geometry import distance
        dcol = ct.add_column("Distance (\N{ANGSTROM SIGN})", lambda a, mm=self.metals_menu, dist=distance:
            dist(mm.value.coord, a.coord), format="%.2f", justification="decimal")
        # since an atom may coordinate (or at least be close to) multiple metals,
        # _avg_error and _best_geom are computed in _populate_table()
        ct.add_column("Distance RMSD", lambda a, s=self: s._avg_error[a],
            format="%.3f", justification="decimal")
        ct.add_column("Best Geometry", lambda a, s=self: s._best_geom[a] or "N/A")
        ct.launch(select_mode=QAbstractItemView.SelectionMode.SingleSelection)
        tables_layout.addWidget(ct)
        tables_layout.setStretchFactor(ct, 10)

        tables_layout.addStretch(1)

        self._gde_cache = {}

        layout.addStretch(1)

        controls_layout = QVBoxLayout()
        layout.addLayout(controls_layout)

        controls_layout.addStretch(1)

        controls_layout.addWidget(QLabel("Metal transparency"))
        from chimerax.ui.widgets import FloatSlider
        self.transparency_slider = FloatSlider(0.0, 1.0, 0.01, 2, True, display_value=False)
        self.transparency_slider.set_left_text("opaque")
        self.transparency_slider.set_right_text("transparent")
        self.transparency_slider.valueChanged.connect(self._transparency_cb)
        if session_data:
            self.transparency_slider.setValue(session_data["settings"]["metal transparency"])
        self._color_cache = (None, None)
        controls_layout.addWidget(self.transparency_slider)

        controls_layout.addStretch(1)

        layout.addStretch(1)

        self._populate_table(self.metals_menu.value)
        if session_data:
            ct.process_session_info(session_data["coord_table_data"])
        #TODO: ct.selection_changed.connect(...)

        tw.manage(placement=None)

    def delete(self):
        '''
        for handler in self.handlers:
            handler.remove()
        self.handlers.clear()
        self.structure_button.destroy()
        '''
        if self._color_cache is not None:
            # Chimera's behavior was not to reset the transparency; not sure if that's better or not
            #metal, old_color = self._color_cache
            #if metal and not metal.deleted:
            #    metal.color = old_color
            self._color_cache = None
        self._gde_cache.clear()
        super().delete()

    def _focus(self, focus_atoms):
        if focus_atoms:
            from chimerax.core.commands import run
            from chimerax.atomic import concise_atom_spec
            run(self.session, "view " + concise_atom_spec(self.session, focus_atoms))

    def _next_metal(self):
        metal = self.metals_menu.value
        metals = self.metals_menu.all_values
        self.metals_menu.value = metals[metals.index(metal)+1]

    def _populate_table(self):
        metal = self.metals_menu.value

        status = self.tool_window.status
        status("")

        # update/invalidate gde_cache
        metals = self.metals_menu.all_values
        metal_set = set(metals)
        for key in list(self._gde_cache.keys()):
            if key[1] not in metal_set:
                del self._gde_cache[key]

        # hide/show "Next metal" button
        if len(metals) > 1:
            self.next_metal_button.setHidden(False)
            self.next_metal_button.setEnabled(metal != metals[-1])
        else:
            self.next_metal_button.setHidden(True)

        # handle transparency for new and old metal
        self._transparency_cb(self.transparency_slider.value())

        data = []
        if not metal:
            self.coordination_table.data = data
            #TODO: set widget states for no metal
            return

        status("Computing RMSDs")
        #TODO: configure ligand buttons
        #TODO: actually get user_included/excluded
        from chimerax.atomic import Atoms
        user_included, user_excluded = Atoms(), Atoms()
        from chimerax.geometry import find_close_points, distance_squared, distance, angle
        atoms = metal.structure.atoms
        ignore, close = find_close_points(Atoms([metal]).coords, atoms.coords, self.coord_limit)
        candidates = list(atoms[close] + user_included)
        mcrd = metal.coord
        candidates.sort(key=lambda a, mcrd=mcrd: distance_squared(a.coord, mcrd))
        exclude = set(user_excluded)
        angle_cutoffs = [0.0, 72.98, 120.0, 80.0, 72.98]
        from atomic.idatm import type_info
        for  candidate in candidates:
            if candidate == metal:
                continue
            if candidate in exclude:
                continue
            if candidate not in user_included:
                if candidate.element.valence < 5 or candidate.element.number == 1:
                    continue
                if distance(candidate.coord, mcrd) > self.coord_limit:
                    break
                if candidate not in metal.neighbors:
                    try:
                        cn_geom = type_info[candidate.idatm_type].geometry
                    except KeyError:
                        cn_geom = 0
                    else:
                        if len(candidate.neighbors) == cn_geom:
                            # no lone pairs, no possibility of deprotonation
                            continue
                    angle_ok = True
                    angle_cutoff = angle_cutoffs[cn_geom]
                    for cnb in candidate.neighbors:
                        if cnb == metal:
                            continue
                        if angle(cnb.coord, candidate.coord, metal.coord) < angle_cutoff:
                            angle_ok = False
                            break
                    if not angle_ok:
                        continue
            data.append(candidate)
            exclude.update([nb for nb in candidate.neighbors if nb not in user_included])

        #TODO: get overcrowding criteria
        #TODO: get unfilled value
        self._best_geom = {}
        self._avg_error = {}
        for i, candidate in enumerate(data):
            #TODO: actually supply overcrowding/filled params to best_dist_geom()
            self._best_geom[candidate], self._avg_error[candidate] = best_dist_geom(metal, data[:i+1])
        status("")
        self.coordination_table.data = data

        #TODO: fix up tables
        #TODO: focus view based on geom data
        self._focus([metal]) # kludge so that the menu does something while implementation fleshed out

    def _transparency_cb(self, transparency):
        metal = self.metals_menu.value
        if metal:
            if metal != self._color_cache[0]:
                old_metal, old_color = self._color_cache
                if old_metal and not old_metal.deleted:
                    old_metal.color = old_color
                self._color_cache = (metal, metal.color)
            color = list(metal.color)
            color[3] = round(255.0 * (1.0 - transparency))
            metal.color = color
        else:
            self._color_cache = (None, None)
