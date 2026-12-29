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
from chimerax.ui import tool_user_error
from chimerax.atomic import concise_atom_spec, concise_residue_spec
from chimerax.core.commands import run

from chimerax.atomic import AtomicStructure as AS
from chimerax.atomic.inspectors import PBGColorOption, PBGDashesOption, PBGRadiusOption, color_arg
from chimerax.core.settings import Settings
from chimerax.core.colors import ColorValue
class MetalGeomSettings(Settings):
    LIG_POS = "ligand_position_param"
    LIG_SEP = "ligand_separation_param"

    EXPLICIT_SAVE = {
        PBGColorOption.attr_name: ColorValue(AS.default_metal_coordination_color),
        PBGDashesOption.attr_name: AS.default_metal_coordination_dashes,
        PBGRadiusOption.attr_name: AS.default_metal_coordination_radius,
    }

    AUTO_SAVE = {
        LIG_POS: "mid",
        LIG_SEP: 2.8,
        "ligand_cutoff": None,
    }

class MetalGeomTool(ToolInstance):

    help = "help:user/tools/metalgeometry.html"
    SESSION_SAVE = True
    coord_limit = 4.0

    def __init__(self, session, tool_name, **kw):
        ToolInstance.__init__(self, session, tool_name)
        if not kw:
            # being called directly rather than during session restore
            self.finalize_init(session, **kw)

    def finalize_init(self, session, *, session_data=None):
        from chimerax.atomic import get_triggers
        self.handlers = [get_triggers().add_handler('changes', self._atom_cb)]

        if not hasattr(self.__class__, 'settings'):
            self.__class__.settings = MetalGeomSettings(session, "metal geometry")

        self.status = session.logger.status
        from chimerax.ui import MainToolWindow
        self.tool_window = tw = MainToolWindow(self, statusbar=True)
        parent = tw.ui_area
        from Qt.QtWidgets import QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QAbstractItemView
        from Qt.QtWidgets import QGroupBox, QGridLayout, QCheckBox, QWidget, QMenu, QDoubleSpinBox
        from Qt.QtCore import Qt

        layout = QHBoxLayout()
        layout.setSpacing(2)
        parent.setLayout(layout)

        layout.addStretch(1)

        tables_layout = QVBoxLayout()
        layout.addLayout(tables_layout)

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
            metal = session_data["metal"]
            if metal:
                self.metals_menu.value = metal
        self.metals_menu.value_changed.connect(self._populate_table)
        metal_buttons_layout.addWidget(self.metals_menu)
        self.next_metal_button = QPushButton("Next metal")
        self.next_metal_button.clicked.connect(self._next_metal)
        self.next_metal_button.setHidden(True)
        metal_buttons_layout.addWidget(self.next_metal_button)
        metal_buttons_layout.addStretch(1)

        tables_layout.addWidget(QLabel("Coordination Table"), alignment=Qt.AlignCenter)
        from chimerax.ui.widgets import ItemTable
        class CoordinatorTable(ItemTable):
            def sizeHint(self):
                sh = super().sizeHint()
                sh.setHeight(max(sh.height(), 250))
                return sh
        self.coordination_table = ct = CoordinatorTable(allow_user_sorting=False)
        ct.add_column("Coordinator", str)
        from chimerax.geometry import distance
        dcol = ct.add_column("Distance (\N{ANGSTROM SIGN})", lambda a, mm=self.metals_menu, dist=distance:
            dist(mm.value.coord, a.coord), format="%.2f    ", justification="decimal",
            header_justification="center")
        # since an atom may coordinate (or at least be close to) multiple metals,
        # _avg_error and _best_geom are computed in _populate_table()
        self.rmsd_col = ct.add_column("Distance RMSD", lambda a, s=self: s._avg_error[a],
            format="%.3f  ", justification="decimal", header_justification="center")
        self.geom_col = ct.add_column("Best Geometry", lambda a, s=self: s._best_geom[a] or "N/A")
        ct.launch(select_mode=QAbstractItemView.SelectionMode.SingleSelection)
        ct.selection_changed.connect(self._table_cb)
        tables_layout.addWidget(ct)
        tables_layout.setStretchFactor(ct, 10)

        screen_layout = QHBoxLayout()
        tables_layout.addLayout(screen_layout)
        screen_layout.addStretch(1)
        down_arrow1 = QLabel("\N{DOWNWARDS WHITE ARROW}")
        from chimerax.ui import shrink_font
        shrink_font(down_arrow1, 4.0)
        arrow1_layout = QVBoxLayout()
        screen_layout.addLayout(arrow1_layout)
        arrow1_layout.addStretch(1)
        arrow1_layout.addWidget(down_arrow1)
        arrow1_layout.addStretch(1)
        ct_box = QGroupBox("Coordination/Geometry Tables")
        screen_layout.addWidget(ct_box)
        ctb_layout = QGridLayout()
        ctb_layout.setContentsMargins(0,0,0,0)
        ct_box.setLayout(ctb_layout)
        self.screen_unfilled_box = su_box = QCheckBox("Screen unfilled geometries")
        su_box.setChecked(session_data["screen unfilled"] if session_data else False)
        su_box.toggled.connect(self._update_coordination_table)
        ctb_layout.addWidget(su_box, 0, 0, alignment=Qt.AlignLeft)
        self.screen_overcrowded_box = so_box = QCheckBox('Screen "overcrowded" geometries')
        so_box.setChecked(session_data["screen overcrowded"] if session_data else True)
        so_box.toggled.connect(self._update_coordination_table)
        ctb_layout.addWidget(so_box, 1, 0, alignment=Qt.AlignLeft)
        self._sop_but_texts = [ "Show parameters", "Hide parameters" ]
        self.sop_button = sop_but = QPushButton(self._sop_but_texts[0])
        sop_but.clicked.connect(self._toggle_param_display)
        ctb_layout.addWidget(sop_but, 1, 1, alignment=Qt.AlignLeft)
        ctb_layout.setColumnStretch(1, 1)
        self.param_area = pa = QWidget()
        ctb_layout.addWidget(pa, 2, 0, 1, 2, alignment=Qt.AlignCenter)
        param_layout = QVBoxLayout()
        param_layout.setSpacing(0)
        param_layout.setContentsMargins(0,0,0,0)
        pa.setLayout(param_layout)
        param_layout.addWidget(QLabel("A geometry is considered overcrowded if hypothethical metal-\n"
            "ligating atoms placed at the ideal angles for that geometry, at"), alignment=Qt.AlignLeft)
        dist_param_layout = QHBoxLayout()
        param_layout.addLayout(dist_param_layout)
        dist_param_layout.addWidget(QLabel("a distance equal to the "), alignment=Qt.AlignLeft)
        self.lig_pos_button = lp_but = QPushButton()
        dist_param_layout.addWidget(lp_but)
        self._lig_pos_label_to_val = {
            "minimum": "min",
            "average": "mid",
            "maximum": "max"
        }
        self._lig_pos_val_to_label = {}
        for k, v in self._lig_pos_label_to_val.items():
            self._lig_pos_val_to_label[v] = k
        menu_items = list(self._lig_pos_label_to_val.keys())
        menu_items.sort()
        lig_pos_menu = QMenu(lp_but)
        for item in menu_items:
            lig_pos_menu.addAction(item)
        lp_but.setMenu(lig_pos_menu)
        lp_but.setText(self._lig_pos_val_to_label[session_data["ligand position"]
            if session_data else getattr(self.settings, self.settings.LIG_POS)])
        lig_pos_menu.triggered.connect(lambda act, *args, but=lp_but: but.setText(act.text()))
        lig_pos_menu.triggered.connect(self._param_change_cb)
        dist_param_layout.addWidget(QLabel(" of the actual chosen"))
        dist_param_layout.addStretch(1)
        sep_param_layout = QHBoxLayout()
        param_layout.addLayout(sep_param_layout)
        sep_param_layout.addWidget(QLabel("ligating atoms, would be less than "), alignment=Qt.AlignLeft)
        self.lig_sep_box = ls_box = QDoubleSpinBox()
        ls_box.setDecimals(2)
        ls_box.setRange(0.0, 99.99)
        ls_box.setSingleStep(0.1)
        ls_box.setSuffix("\N{ANGSTROM SIGN}")
        ls_box.setValue(session_data["ligand separation"]
            if session_data else getattr(self.settings, self.settings.LIG_SEP))
        ls_box.valueChanged.connect(self._param_change_cb)
        sep_param_layout.addWidget(ls_box)
        sep_param_layout.addWidget(QLabel(" apart."), alignment=Qt.AlignLeft)
        sep_param_layout.addStretch(1)
        pa.setHidden(True)
        down_arrow2 = QLabel("\N{DOWNWARDS WHITE ARROW}")
        shrink_font(down_arrow2, 4.0)
        arrow2_layout = QVBoxLayout()
        screen_layout.addLayout(arrow2_layout)
        arrow2_layout.addStretch(1)
        arrow2_layout.addWidget(down_arrow2)
        arrow2_layout.addStretch(1)
        screen_layout.addStretch(1)

        tables_layout.addWidget(QLabel("Geometry Table (for chosen coordination)"), alignment=Qt.AlignCenter)
        class GeometryTable(ItemTable):
            def sizeHint(self):
                sh = super().sizeHint()
                sh.setHeight(max(sh.height(), 200))
                return sh
        self.geometry_table = gt = GeometryTable()
        gt.add_column("Geometry", str)
        gt.add_column("Coord. Number", 'coordination_number')
        self.gdr_col = gt.add_column("Distance RMSD", lambda g: geom_dist_eval(g, self.metals_menu.value,
            self.sel_coordination_atoms, self._gde_cache)[0], format="%.3f  ", justification="decimal",
            header_justification="center")
        gt.launch()
        gt.selection_changed.connect(lambda *args, gt=gt: self.geometry_depiction(gt.selected))
        gt.sort_by(self.gdr_col, gt.SORT_ASCENDING)
        tables_layout.addWidget(gt)
        tables_layout.setStretchFactor(gt, 6)

        self._gde_cache = {}

        layout.addStretch(1)

        controls_layout = QVBoxLayout()
        controls_layout.setSpacing(0)
        layout.addLayout(controls_layout)

        controls_layout.addStretch(1)

        controls_layout.addWidget(QLabel("Metal transparency"))
        from chimerax.ui.widgets import FloatSlider
        self.transparency_slider = FloatSlider(0.0, 1.0, 0.01, 2, True, display_value=False)
        self.transparency_slider.set_left_text("opaque")
        self.transparency_slider.set_right_text("transparent")
        self.transparency_slider.valueChanged.connect(self._transparency_cb)
        if session_data:
            self.transparency_slider.setValue(session_data["metal transparency"])
        self._color_cache = (None, None)
        controls_layout.addWidget(self.transparency_slider)

        controls_layout.addStretch(1)

        gbox = QGroupBox("Coordination Table Atoms")
        self._user_ligand_data = {}
        if session_data:
            for metal, data in session_data["user ligand data"]:
                included, excluded = data
                self._user_ligand_data[metal] = (set(included), set(excluded))
        gb_layout = QVBoxLayout()
        gb_layout.setSpacing(2)
        gb_layout.setContentsMargins(0,0,0,0)
        gbox.setLayout(gb_layout)
        add_layout = QHBoxLayout()
        add_layout.setSpacing(0)
        gb_layout.addLayout(add_layout)
        self.include_ligand_button = ilb = QPushButton("Add")
        ilb.clicked.connect(lambda *args, f=self.add_ligands: f())
        add_layout.addWidget(ilb)
        add_layout.addWidget(QLabel(" atoms selected in graphics window"))
        add_layout.addStretch(1)
        remove_layout = QHBoxLayout()
        remove_layout.setSpacing(0)
        gb_layout.addLayout(remove_layout)
        self.exclude_ligand_button = elb = QPushButton("Remove")
        elb.clicked.connect(lambda *args, f=self.remove_ligands: f())
        remove_layout.addWidget(elb)
        remove_layout.addWidget(QLabel(" atoms selected in graphics window"))
        remove_layout.addStretch(1)
        controls_layout.addWidget(gbox)

        controls_layout.addStretch(1)

        complex_layout = QHBoxLayout()
        controls_layout.addLayout(complex_layout)
        complex_layout.addStretch(1)
        complex_but = QPushButton("Create/Update")
        complex_but.clicked.connect(self._update_group)
        complex_layout.addWidget(complex_but)
        complex_layout.addWidget(QLabel(" metal-complex pseudobonds"))
        complex_layout.addStretch(1)
        display_layout = QHBoxLayout()
        controls_layout.addLayout(display_layout)
        display_layout.addStretch(1)
        but = QPushButton("Display options...")
        but.clicked.connect(self._show_display_options)
        display_layout.addWidget(but)
        display_layout.addStretch(1)

        controls_layout.addStretch(1)

        ideal_layout = QHBoxLayout()
        controls_layout.addLayout(ideal_layout)
        ideal_layout.addStretch(1)
        self.geom_model = session_data["geom model"] if session_data else None
        self.show_ideal_box = ideal_box = QCheckBox("Depict idealized geometry")
        ideal_box.setChecked(session_data["show ideal"] if session_data else False)
        ideal_box.toggled.connect(self._show_geom_cb)
        ideal_layout.addWidget(ideal_box)
        ideal_layout.addStretch(1)

        controls_layout.addStretch(1)

        add_layout = QHBoxLayout()
        add_layout.setContentsMargins(0,0,0,0)
        controls_layout.addLayout(add_layout)
        add_layout.addStretch(1)
        add_but = QPushButton("Add")
        add_but.clicked.connect(self.add_water)
        add_layout.addWidget(add_but)
        add_layout.addWidget(QLabel(" water oxygens at unfilled sites"))
        add_layout.addStretch(1)
        dist_layout = QHBoxLayout()
        dist_layout.setContentsMargins(0,0,0,0)
        controls_layout.addLayout(dist_layout)
        dist_layout.addStretch(1)
        dist_layout.addWidget(QLabel("at a distance of "))
        self.water_dist_box = wd_box = QDoubleSpinBox()
        wd_box.setDecimals(3)
        wd_box.setRange(0.0, 99.999)
        wd_box.setSingleStep(0.1)
        wd_box.setSuffix("\N{ANGSTROM SIGN}")
        wd_box.setValue(session_data["water dist"] if session_data else 2.5)
        dist_layout.addWidget(wd_box)
        dist_layout.addStretch(1)

        controls_layout.addStretch(1)

        layout.addStretch(1)

        # Explicit call to populate_table apparently unnecessary due to metal menu delayed callback
        #self._populate_table()
        if session_data:
            self._populate_table(from_session=True)
            ct.process_session_info(session_data["coord table state"])
            gt.process_session_info(session_data["geom table state"])

        tw.manage(placement=None)
        self.status = tw.status

    def add_ligands(self, new_ligands=None):
        if new_ligands is None:
            from chimerax.atomic import selected_atoms
            new_ligands = set(selected_atoms(self.session))
            if not new_ligands:
                return tool_user_error("No atoms selected")
        else:
            new_ligands = set(new_ligands)
        metal = self.metals_menu.value
        for nl in new_ligands:
            if nl.structure != metal.structure:
                return tool_user_error("Ligating atoms must be in same model as metal")
        include, exclude = self._user_ligand_data.setdefault(metal, (set(), set()))
        include.update(new_ligands)
        exclude.difference_update(new_ligands)
        self._populate_table()

    def add_water(self):
        geoms = self.geometry_table.selected
        if not geoms:
            return tool_user_error("No geometry chosen")
        if len(geoms) > 1:
            return tool_user_error("Multiple geometries chosen; choose only one")
        geom = geoms[0]
        metal = self.metals_menu.value
        ligands = self.sel_coordination_atoms
        if len(ligands) < 2:
            return tool_user_error("Need at least two coordinating atoms to orient geometry")
        if len(ligands) >= geom.coordination_number:
            return tool_user_error("No unfilled sites for %s geometry" % geom)
        length = self.water_dist_box.value()
        rmsd, center, vecs = geom_dist_eval(geom, metal, ligands, self._gde_cache)
        from chimerax.atomic.struct_edit import add_atom
        waters = []
        chain = metal.residue.chain_id
        s = metal.structure
        oxy_res_num = 1
        for r in s.residues:
            if r.chain_id == chain and r.number >= oxy_res_num:
                oxy_res_num = r.number + 1
        from chimerax.atomic import Element
        oxygen = Element.get_element("O")
        from chimerax.atomic.colors import element_color
        o_color = element_color(oxygen.number)
        from chimerax.geometry import normalize_vector
        for vec in vecs[len(ligands):]:
            res = s.new_residue("HOH", chain, oxy_res_num)
            oxy_res_num += 1
            vec = length * normalize_vector(vec)
            waters.append(add_atom("O", oxygen, res, center+vec, alt_loc=metal.alt_loc))
            waters[-1].draw_mode = ligands[0].draw_mode
            waters[-1].color = o_color
        self.add_ligands(waters)

    def delete(self):
        for handler in self.handlers:
            handler.remove()
        self.handlers.clear()
        self.metals_menu.destroy()
        if self._color_cache is not None:
            # Chimera's behavior was not to reset the transparency; but its code in Close()
            # looks like it was trying to reset it unsuccessfully, so...
            metal, old_color = self._color_cache
            if metal and not metal.deleted:
                metal.color = old_color
            self._color_cache = None
        self.geometry_depiction(None)
        self._gde_cache.clear()
        super().delete()

    def geometry_depiction(self, geoms):
        if self.geom_model:
            if not self.geom_model.deleted:
                self.session.models.close([self.geom_model])
            self.geom_model = None
        if not geoms:
            return
        if not self.show_ideal_box.isChecked():
            return
        view = self.session.main_view
        rgbs = [view.background_color, view.highlight_color]
        from chimerax.core.colors import distinguish_from
        colors = []
        while len(colors) < len(geoms):
            colors.append(distinguish_from(rgbs, seed=14147, save_state=False, num_candidates=3+len(colors)))
            rgbs.append(colors[-1])

        bild_string = b""
        metal = self.metals_menu.value
        ligands = self.sel_coordination_atoms
        if len(ligands) < 2:
            return tool_user_error("Need at least two coordinating atoms to orient geometry depiction")
        for rgb, geom in zip(colors[:len(geoms)], geoms):
            bild_string += b".color %g %g %g\n" % tuple(rgb)
            rmsd, center, vecs = geom_dist_eval(geom, metal, ligands, self._gde_cache)
            for vec in vecs:
                v = center + vec
                bild_string += b".arrow %g %g %g %g %g %g .1 .2 .9\n" % (*center, *v)
        import io
        bild = io.BytesIO(bild_string)
        from chimerax.bild.bild import read_bild
        model_list, status_msg = read_bild(self.session, bild, "ideal metal coordination")
        self.geom_model = model_list[0]
        metal.structure.add(model_list)

    def remove_ligands(self):
        from chimerax.atomic import selected_atoms
        sel_atoms = set(selected_atoms(self.session))
        if not sel_atoms:
            return tool_user_error("No atoms selected")
        metal = self.metals_menu.value
        include, exclude = self._user_ligand_data.setdefault(metal, (set(), set()))
        include.difference_update(sel_atoms)
        exclude.update(sel_atoms)
        self._populate_table()

    @classmethod
    def restore_snapshot(cls, session, data):
        inst = super().restore_snapshot(session, data['ToolInstance'])
        inst.finalize_init(session, session_data=data)
        return inst

    @property
    def sel_coordination_atoms(self):
        ct = self.coordination_table
        sel = ct.selected
        if not sel:
            return []
        sorted_data = ct.sorted_data
        return sorted_data[:sorted_data.index(sel[0])+1]

    def take_snapshot(self, session, flags):
        data = {
            'ToolInstance': ToolInstance.take_snapshot(self, session, flags),
            "metal": self.metals_menu.value,
            "metal transparency": self.transparency_slider.value(),
            "user ligand data": self._user_ligand_data,
            "screen unfilled": self.screen_unfilled_box.isChecked(),
            "screen overcrowded": self.screen_overcrowded_box.isChecked(),
            "ligand position": getattr(self.settings, self.settings.LIG_POS),
            "ligand separation": getattr(self.settings, self.settings.LIG_SEP),
            "show ideal": self.show_ideal_box.isChecked(),
            "water dist": self.water_dist_box.value(),
            "coord table state": self.coordination_table.session_info(),
            "geom table state": self.geometry_table.session_info(),
            "geom model": self.geom_model,
            "coord table data": self.coordination_table.data,
        }
        return data

    def _atom_cb(self, trig_name, changes):
        if changes.num_deleted_atoms() == 0:
            return
        refresh_needed = False
        for metal, lig_data in list(self._user_ligand_data.items()):
            if metal.deleted:
                del self._user_ligand_data[metal]
                continue
            include, exclude = lig_data
            new_include = set([inc for inc in include if not inc.deleted])
            if include != new_include and metal == self.metals_menu.value:
                refresh_needed = True
            self._user_ligand_data[metal] = (new_include, set([exc for exc in exclude if not exc.deleted]))
        if refresh_needed:
            data = self.coordination_table.data
            new_data = [datum for datum in data if not datum.deleted]
            if data != new_data:
                self.coordination_table.data = new_data

    def _find_ligating_atoms(self, metal, dist_cutoff):
        user_included, user_excluded = self._user_ligand_data.get(metal, (set(), set()))
        from chimerax.geometry import find_close_points, distance_squared, distance, angle
        atoms = metal.structure.atoms
        from chimerax.atomic import Atoms
        ignore, close = find_close_points(Atoms([metal]).coords, atoms.coords, dist_cutoff)
        candidates = list(set(atoms[close]) | user_included)
        mcrd = metal.coord
        candidates.sort(key=lambda a, mcrd=mcrd: distance_squared(a.coord, mcrd))
        exclude = set(user_excluded)
        if self.screen_overcrowded_box.isChecked():
            criteria = self._screening_vals_from_widgets()
        else:
            criteria = None
        angle_cutoffs = [0.0, 72.98, 120.0, 80.0, 72.98]
        from chimerax.atomic.idatm import type_info
        data = []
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
        return data, criteria

    def _focus(self, focus_atoms):
        if focus_atoms:
            run(self.session, "view " + concise_atom_spec(self.session, focus_atoms))

    def _get_coordset_method(self, metal):
        from Qt.QtWidgets import QVBoxLayout, QDialog, QLabel, QDialogButtonBox as qbbox, QRadioButton
        from Qt.QtWidgets import QHBoxLayout, QDoubleSpinBox
        from Qt.QtCore import Qt
        dialog = QDialog()
        dialog.setWindowTitle(f"Coordinate Set Handling")
        layout = QVBoxLayout()
        dialog.setLayout(layout)
        preamble = QLabel("%s is a trajectory."
            "  Each frame of a trajectory is allowed to have a different set of metal-coordination bonds."
            "  How do you want to handle setting the coordination bonds for this metal?" % metal.structure)
        preamble.setWordWrap(True)
        preamble.setAlignment(Qt.AlignLeft)
        layout.addWidget(preamble)

        one_but = QRadioButton("Set just in the current frame")
        layout.addWidget(one_but, alignment=Qt.AlignLeft)
        all_but = QRadioButton("Set with the current ligands in all frames")
        layout.addWidget(all_but, alignment=Qt.AlignLeft)
        var_but = QRadioButton("Set individually for all frames for ligands within ")
        layout.addWidget(var_but, alignment=Qt.AlignLeft)
        var_but.setChecked(True)
        cutoff_frame = QHBoxLayout()
        layout.addLayout(cutoff_frame)
        cutoff_frame.addStretch(1)
        cutoff_box = QDoubleSpinBox()
        cutoff_box.setDecimals(2)
        cutoff_box.setRange(0.0, 99.99)
        cutoff_box.setSingleStep(0.1)
        cutoff_box.setSuffix("\N{ANGSTROM SIGN}")
        val = self.settings.ligand_cutoff
        if val is None:
            # halfway between the last used ligand and first unused, if there is one
            ligands = self.sel_coordination_atoms
            ct = self.coordination_table
            from chimerax.geometry import distance
            if len(ligands) == len(ct.data):
                # No unused ligands
                upper_bound = self.coord_limit
            else:
                sorted_data = ct.sorted_data
                first_unused = sorted_data[sorted_data.index(ligands[-1])+1]
                upper_bound = distance(metal.coord, first_unused.coord)
            val = (distance(metal.coord, ligands[-1].coord) + upper_bound) / 2
        cutoff_box.setValue(val)
        starting_val = cutoff_box.value()
        cutoff_frame.addWidget(cutoff_box)
        cutoff_frame.addWidget(QLabel(" of the metal"))
        cutoff_frame.addStretch(1)

        results = []
        def ok_cb(*, results=results):
            if one_but.isChecked():
                results.append("current")
            elif all_but.isChecked():
                results.append("all")
            else:
                val =cutoff_box.value()
                if val != starting_val:
                    # user actually specified a value
                    self.settings.ligand_cutoff = val
                results.append(val)
            dialog.accept()

        bbox = qbbox(qbbox.Ok | qbbox.Cancel)
        layout.addWidget(bbox)
        bbox.accepted.connect(ok_cb)
        bbox.rejected.connect(dialog.reject)

        if dialog.exec() == QDialog.Rejected:
            from chimerax.core.errors import CancelOperation
            raise CancelOperation("Coordinate-set setting of coordination bonds cancelled")

        return results[0]

    def _next_metal(self):
        metal = self.metals_menu.value
        metals = self.metals_menu.all_values
        self.metals_menu.value = metals[metals.index(metal)+1]

    def _param_change_cb(self, *args):
        if self.screen_overcrowded_box.isChecked():
            lig_pos, lig_sep = self._screening_vals_from_widgets()
            setattr(self.settings, self.settings.LIG_POS, lig_pos)
            setattr(self.settings, self.settings.LIG_SEP, lig_sep)
            self._populate_table()
            self.coordination_table.update_column(self.rmsd_col)
            self.coordination_table.update_column(self.geom_col)
            self.coordination_table.resizeColumnsToContents()

    def _populate_table(self, *args, from_session=False):
        metal = self.metals_menu.value

        self.status("")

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

        if not metal:
            self.coordination_table.data = []
            self.include_ligand_button.setEnabled(False)
            self.exclude_ligand_button.setEnabled(False)
            return
        self.include_ligand_button.setEnabled(True)
        self.exclude_ligand_button.setEnabled(True)

        self.status("Finding ligating atoms")
        data, criteria = self._find_ligating_atoms(metal, self.coord_limit)

        self.status("Computing RMSDs")
        self._best_geom = {}
        self._avg_error = {}
        for i, candidate in enumerate(data):
            self._best_geom[candidate], self._avg_error[candidate] = best_dist_geom(metal, data[:i+1],
                self._gde_cache, overcrowding_criteria=criteria,
                screen_unfilled=self.screen_unfilled_box.isChecked())
        self.status("")
        if data != self.coordination_table.data:
            self.coordination_table.data = data
            self.coordination_table.resizeColumnsToContents()
            if not from_session:
                # focus view based on geom data
                self._focus([metal] + data)

    def _show_geom_cb(self, checked):
        geoms = self.geometry_table.selected
        if checked and not geoms:
            self.status("No geometry selected in Geometry Table", color="blue")
        else:
            self.status("")
        self.geometry_depiction(geoms)

    def _screening_vals_from_widgets(self):
        return self._lig_pos_label_to_val[self.lig_pos_button.text()], self.lig_sep_box.value()

    def _set_geom_table_data(self, coord_atoms):
        if not coord_atoms:
            self.geometry_table.data = []
            return

        from .geom_data import geometries
        geoms = [g for g in geometries.values() if g.coordination_number >= len(coord_atoms)]

        if self.screen_overcrowded_box.isChecked():
            lig_pos, lig_sep = self._screening_vals_from_widgets()
            dists = enumerate_dists(self.metals_menu.value.coord, [ca.coord for ca in coord_atoms])
            geoms = [g for g in geoms if g.angle_sep_ok(lig_pos, lig_sep, dists)]

        if self.screen_unfilled_box.isChecked():
            geoms = [g for g in geoms if len(coord_atoms) == g.coordination_number]

        self.geometry_table.data = geoms
        self.geometry_table.resizeColumnsToContents()

    def _show_display_options(self):
        if not hasattr(self, "_display_options_dialog"):
            self._display_options_dialog = DisplayOptionsDialog(self, self.tool_window.create_child_window(
                "Coordination Bonds Display Options", close_destroys=False))
            self._display_options_dialog.tool_window.manage(None)
        self._display_options_dialog.tool_window.shown = True

    def _table_cb(self, *args):
        coord_atoms = self.sel_coordination_atoms
        self.coordination_table.highlight(coord_atoms)
        self.coordination_table.resizeColumnsToContents()

        if coord_atoms:
            atom_spec = concise_atom_spec(self.session, coord_atoms)
            res_spec = concise_residue_spec(self.session, set([a.residue for a in coord_atoms]
                + [self.metals_menu.value.residue]))
            run(self.session, "disp " + res_spec + "; select " + atom_spec)
        else:
            run(self.session, "~sel")

        self._set_geom_table_data(coord_atoms)
        if coord_atoms:
            best_geom = self._best_geom[self.coordination_table.selected[0]]
            if best_geom:
                self.geometry_table.selected = [best_geom]
            else:
                self.geometry_table.selected = []
            mc = self.metals_menu.value.coord
            from chimerax.geometry import length
            avg_len = sum([length(a.coord - mc) for a in coord_atoms]) / len(coord_atoms)
            self.water_dist_box.setValue(avg_len)
        self.geometry_depiction(self.geometry_table.selected)

    def _toggle_param_display(self):
        want_hidden = self._sop_but_texts.index(self.sop_button.text()) == 1
        self.sop_button.setText(self._sop_but_texts[1-want_hidden])
        self.param_area.setHidden(want_hidden)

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

    def _update_coordination_table(self):
        self._populate_table()
        self.coordination_table.update_column(self.rmsd_col)
        self.coordination_table.update_column(self.geom_col)
        self.coordination_table.resizeColumnsToContents()

    def _update_group(self):
        ligands = self.sel_coordination_atoms
        if not ligands:
            return tool_user_error("No coordination chosen")
        s = ligands[0].structure
        metal = self.metals_menu.value
        if s.num_coordsets > 1:
            method_info = self._get_coordset_method(metal)
            if method_info == "current":
                csids = [s.active_coordset_id]
                dist_cutoff = None
            elif method_info == "all":
                csids = s.coordset_ids
                dist_cutoff = None
            else:
                csids = s.coordset_ids
                dist_cutoff = method_info
        else:
            csids = s.coordset_ids
            dist_cutoff = None
        metal_group = s.pseudobond_group(s.PBG_METAL_COORDINATION, create_type="per coordset")
        with s.suppress_coordset_change_notifications():
            for csid in csids:
                s.active_coordset_id = csid
                for pb in metal_group.pseudobonds:
                    if metal in pb.atoms:
                        metal_group.delete_pseudobond(pb)
                if dist_cutoff is not None:
                    ligands, criteria = self._find_ligating_atoms(metal, dist_cutoff)
                for ligand in ligands:
                    metal_group.new_pseudobond(metal, ligand)

def geom_dist_eval(geom, metal, ligands, gde_cache):
    """method:
        (1) pick any metal-ligand pair (as "primary")
        (2) pick any other pair (as "secondary")
        (3) for each vector in the geometry:
            (3a) orient towards primary
            (3b) for each other vector in the geometry:
                (3b1) orient towards secondary (rotate)
                (3b2) find correspondences between remaining
                    ligands and other vectors, closest first
                (3b3) get RMSD based on these pairings (incl. metal)
        (4) return lowest RMSD pairing
    """
    key = (geom, metal) + tuple(ligands)
    if key in gde_cache:
        return gde_cache[key]
    if len(ligands) == 1:
        return (0.0, None, None)
    #from chimera import Vector, cross, Xform, Plane, angle, Point
    from chimerax.geometry import (normalize_vector, cross_product, length, rotation, identity, Plane, angle,
        distance_squared, align_points)
    from numpy import array, dot
    from math import acos, degrees
    mc = metal.coord
    lcoords = [l.coord for l in ligands]
    lvecs = [normalize_vector(lc - mc) for lc in lcoords]
    # (1), (2): pick primary, secondary
    npv, nsv = lvecs[:2]
    nsvpt = nsv
    origin = array([0.0, 0.0, 0.0])
    # (3) for each vector in the geometry
    best_rmsd = None
    for i1, nv1 in enumerate(geom.norm_vecs):
        # (3a) orient towards primary
        rot_axis = cross_product(nv1, npv)
        cos = dot(nv1, npv)
        ang = degrees(acos(cos))
        # Assume extremely short rotation axis is colinear vectors
        # being non-zero due to numerical precision differences
        if length(rot_axis) > 0.00001:
            xf1 = rotation(rot_axis, ang)
        elif cos > 0:
            xf1 = identity()
        else:
            xf1 = rotation(array(1.0, 0.0, 0.0), 180.0)
        plane1 = Plane(origin, normal=cross_product(npv, nsv))
        # (3b) for each other vector in the geometry
        for i2, nv2 in enumerate(geom.norm_vecs):
            if i1 == i2:
                continue
            # (3b1) orient towards secondary
            xfnv2 = xf1 * nv2
            # Vectors have no rounding tolerance for equality tests
            #if npv == xfnv2 or npv == -xfnv2:
            ang = angle(npv, xfnv2)
            if ang < 0.1 or ang > 179.9:
                # math apparently isn't as precise as in Chimera, so have to use less precise criteria
                xf2 = identity()
            else:
                plane2 = Plane(origin, normal=cross_product(npv, xfnv2))
                ang = angle(plane1.normal, plane2.normal)
                if plane1.distance(xfnv2) > 0.0:
                    angles = [0.0 - ang, 180.0 - ang]
                else:
                    angles = [ang, ang - 180.0]
                best_d = None
                for ang in angles:
                    xf = rotation(npv, ang)
                    d = distance_squared(nsvpt, xf * xfnv2)
                    if best_d == None or d < best_d:
                        best_d = d
                        xf2 = xf
            # (3b2) find correspondences between remaining
            #    ligands and other vectors, closest first
            #NOTE: unsure if order of multiplication is correct
            xf = xf2 * xf1
            correspondences = { tuple(npv): nv1, tuple(nsv): nv2 }
            used = set([i1, i2])
            xfnvs = [xf * nv for nv in geom.norm_vecs]
            diffs = []
            for i, xfnv in enumerate(xfnvs):
                if i in used:
                    continue
                for lv in lvecs[2:]:
                    diffs.append((angle(xfnv, lv), lv, i))
            # use 'key' to prevent the vector second arg from ever being used (has no '<' operator)
            diffs.sort(key=lambda diff: diff[0])
            while len(used) < len(ligands):
                ang, lv, i = diffs.pop(0)
                if i in used or tuple(lv) in correspondences:
                    continue
                correspondences[tuple(lv)] = geom.norm_vecs[i]
                used.add(i)
            # (3b3) get RMSD based on these pairings (incl. metal)
            real_pts = array([mc] + lcoords)
            ideal_vecs = []
            for lv, lc in zip(lvecs, lcoords):
                nv = correspondences[tuple(lv)]
                ideal_vecs.append((xf * nv) * length(lc - mc))
            ideal_pts = array([origin] + [origin + iv for iv in ideal_vecs])
            rmsd_xf, rmsd = align_points(ideal_pts, real_pts)
            if best_rmsd == None or rmsd < best_rmsd:
                best_rmsd = rmsd
                # have to also supply vectors for the ideal
                # geometry at unfilled positions...
                avg_len = sum([length(lc - mc) for lc in lcoords]) / len(lcoords)
                unfilled = []
                for i, nv in enumerate(geom.norm_vecs):
                    if i in used:
                        continue
                    unfilled.append(rmsd_xf.transform_vector((xf.transform_vector(nv) * avg_len)))
                # add_water() method depends on unfilled being last
                #best_result = (best_rmsd, rmsd_xf * origin, [rmsd_xf * iv for iv in ideal_vecs] + unfilled)
                best_result = (best_rmsd, rmsd_xf * origin, [rmsd_xf.transform_vector(iv) for iv in ideal_vecs] + unfilled)
    #(4) return lowest RMSD pairing
    gde_cache[key] = best_result
    return best_result

# there is also an (unused) bestAngleGeom in the Chimera source code
def best_dist_geom(metal, ligands, gde_cache, overcrowding_criteria=None, screen_unfilled=False):
    from .geom_data import geom_data, geometries
    if len(ligands) not in geom_data:
        return "N/A", 0.0
    best_rmsd = None
    mc = metal.coord
    lcs = [l.coord for l in ligands]
    for geom in geometries.values():
        if len(ligands) > geom.coordination_number:
            continue
        if overcrowding_criteria:
            lig_loc, min_sep = overcrowding_criteria
            dists = enumerate_dists(mc, lcs)
            if not geom.angle_sep_ok(lig_loc, min_sep, dists):
                continue
        if screen_unfilled and len(ligands) < geom.coordination_number:
            continue
        rmsd, center, vecs = geom_dist_eval(geom, metal, ligands, gde_cache)
        if best_rmsd is None or rmsd < best_rmsd:
            best_rmsd = rmsd
            best_geom = geom
    if best_rmsd == None:
        return None, None
    return best_geom, best_rmsd

def enumerate_dists(mc, lcs):
    from chimerax.geometry import distance
    return [distance(mc, lc) for lc in lcs]

class DisplayOptionsDialog:
    def __init__(self, mgt, tool_window):
        self.mgt = mgt
        self.tool_window = tool_window
        #TODO: tool_window.help = "help:user/tools/metalgeometry.html#display_options"

        from Qt.QtWidgets import QVBoxLayout, QHBoxLayout
        layout = QVBoxLayout()
        layout.setSpacing(1)
        layout.setContentsMargins(4,4,4,4)
        tool_window.ui_area.setLayout(layout)

        from chimerax.ui.options import SettingsPanel, OptionsPanel, SymbolicEnumOption
        scope_layout = QHBoxLayout()
        layout.addLayout(scope_layout)
        scope_layout.addStretch(1)
        scope_panel = OptionsPanel(tool_window.ui_area, sorting=False, scrolled=False,
            contents_margins=(4,4,4,4))
        scope_layout.addWidget(scope_panel)
        self.scope_opt = SymbolicEnumOption("Below settings apply to", "all", None, values=["all",
            "current"], labels=["all coordination bonds in this model", "the current metal only"])
        scope_panel.add_option(self.scope_opt)
        scope_layout.addStretch(1)

        layout.addSpacing(8)

        settings_layout = QHBoxLayout()
        layout.addLayout(settings_layout)
        settings_layout.addStretch(1)
        settings_panel = SettingsPanel(tool_window.ui_area, sorting=False, scrolled=False,
            contents_margins=(0,0,0,0))
        settings_layout.addWidget(settings_panel)
        settings_layout.addStretch(1)

        self.color_opt = PBGColorOption(None, None, self.issue_command, settings=mgt.settings,
            attr_name=PBGColorOption.attr_name)
        settings_panel.add_option(self.color_opt)
        self.dashes_opt = PBGDashesOption(None, None, self.issue_command, settings=mgt.settings,
            attr_name=PBGDashesOption.attr_name)
        settings_panel.add_option(self.dashes_opt)
        self.radius_opt = PBGRadiusOption(None, None, self.issue_command, settings=mgt.settings,
            attr_name=PBGRadiusOption.attr_name)
        settings_panel.add_option(self.radius_opt)

    def issue_command(self, opt):
        metal = self.mgt.metals_menu.value
        if not metal:
            return tool_user_error("No metal currently chosen in Metal Geometry tool")
        s = metal.structure
        pbg = s.pseudobond_group(s.PBG_METAL_COORDINATION, create_type=None)
        if not pbg:
            return tool_user_error("No metal coordination bonds currently exist in the model")

        from chimerax.core.commands import run, StringArg
        if self.scope_opt.value == "all":
            run(self.mgt.session, opt.command_format % ('#' + pbg.id_string))
        else:
            from chimerax.ui.options import ColorOption
            if isinstance(opt, ColorOption):
                val_to_arg = lambda val: color_arg(val)
            else:
                val_to_arg = lambda val: val
            for pb in pbg.pseudobonds:
                for a in pb.atoms:
                    if a == metal:
                        run(self.mgt.session, "setattr %s pseudobonds %s %s" % (''.join([pba.atomspec
                            for pba in pb.atoms]), opt.attr_name, val_to_arg(opt.value)))
                        break
