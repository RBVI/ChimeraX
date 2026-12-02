# vim: set expandtab ts=4 sw=4:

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
class ProfileGridsTool(ToolInstance):
    """ Viewer displays a multiple sequence alignment as a grid/table """

    help = "help:user/tools/profilegrid.html"

    def __init__(self, session, tool_name, alignment=None):
        """ if 'alignment' is None, then we are being restored from a session and
            _finalize_init will be called later.
        """

        ToolInstance.__init__(self, session, tool_name)
        if alignment is None:
            return
        self._finalize_init(alignment)

    def _finalize_init(self, alignment, *, session_data=None):
        self.alignment = alignment
        from . import subcommand_name
        alignment.attach_viewer(self, subcommand_name=subcommand_name)
        from . import settings
        self.settings = settings.init(self.session)
        from chimerax.core.utils import titleize
        self.display_name = titleize(self.alignment.description) + " [ID: %s]" % self.alignment.ident
        from chimerax.ui import MainToolWindow
        self.tool_window = MainToolWindow(self, close_destroys=True, statusbar=True)
        self.tool_window._dock_widget.setMouseTracking(True)
        self.tool_window.fill_context_menu = self.fill_context_menu
        self.status = self.tool_window.status
        parent = self.tool_window.ui_area
        parent.setMouseTracking(True)
        from .grid_canvas import GridCanvas
        if session_data is None:
            grid_data, weights = self.compute_grid(alignment.seqs)
        else:
            grid_data, weights = session_data
        self.grid_canvas = GridCanvas(parent, self, self.alignment, grid_data, weights)
        #self._seq_rename_handlers = {}
        #for seq in self.alignment.seqs:
        #    self._seq_rename_handlers[seq] = seq.triggers.add_handler("rename",
        #        self.region_browser._seq_renamed_cb)

        from Qt.QtCore import Qt, QTimer
        self.tool_window.manage(None, allowed_areas=Qt.DockWidgetArea.AllDockWidgetAreas)

        if not alignment.auto_associate:
            # use time of 100 instead of 0, because some code somewhere blanks the status
            # line near startup
            QTimer.singleShot(100, lambda *args, status=self.status: status(
                "Chains can be associated to alignment sequences with the"
                " Structure\N{RIGHTWARDS ARROW}Associations context menu entry"))

    def alignment_notification(self, note_name, note_data):
        alignment = self.alignment
        if note_name == alignment.NOTE_DESTROYED:
            self.delete()
            return
        if note_name == alignment.NOTE_COMMAND:
            from .cmd import run
            run(self.session, self, note_data)

        self.grid_canvas.alignment_notification(note_name, note_data)

    def compute_grid(self, seqs):
        import os
        num_cpus = os.cpu_count()
        if num_cpus is None:
            num_cpus = 1
        from ._profile_grids import compute_profile
        weights = [getattr(seq, 'weight', 1.0) for seq in seqs]
        grid_data = compute_profile([seq.cpp_pointer for seq in seqs], weights, num_cpus)
        # the returned grid data is (num positions x num symbols), which is the transpose of what we
        # display, so to reduce confusion in the code, transpose it
        import numpy
        return numpy.transpose(grid_data), weights

    def delete(self):
        self.grid_canvas.destroy()
        self.alignment.detach_viewer(self)
        ToolInstance.delete(self)

    def fill_context_menu(self, menu, x, y):
        from Qt.QtGui import QAction
        choose_seq_menu = menu.addMenu("Choose Cells For Sequence")
        choose_seq_menu.aboutToShow.connect(lambda *, s=self, m=choose_seq_menu:
            s._menu_of_seqs(m, "", s.alignment.seqs, self.grid_canvas.choose_from_seq))
        cell_menu = menu.addMenu("Chosen Cells")
        action = QAction("Change in Prevalence...", cell_menu)
        action.triggered.connect(lambda *args, f=self.grid_canvas.prevalence_from_cells: f())
        cell_menu.addAction(action)
        action = QAction("List Sequence Names", cell_menu)
        action.triggered.connect(lambda *args, f=self.grid_canvas.list_from_cells: f())
        cell_menu.addAction(action)
        alignment_menu = cell_menu.addMenu("New Alignment")
        viewers = self.session.alignments.registered_viewers("alignment")
        viewers.sort()
        for viewer in viewers:
            alignment_menu.addAction(viewer.title())
        alignment_menu.triggered.connect(
            lambda action, f=self.grid_canvas.alignment_from_cells: f(action.text().lower()))
        subalign_menu = cell_menu.addMenu("Save Subalignment")
        fmts = [fmt for fmt in self.session.save_command.save_data_formats if fmt.category == "Sequence"]
        fmts.sort(key=lambda fmt: fmt.synopsis.casefold())
        for fmt in fmts:
            action = QAction(fmt.synopsis, subalign_menu)
            action.triggered.connect(lambda *args, fmt=fmt, f=self.grid_canvas.save_from_cells: f(fmt))
            subalign_menu.addAction(action)
        cell_menu.setEnabled(bool(self.grid_canvas.chosen_cells))

        file_menu = menu.addMenu("File")
        action = QAction("Save CSV or TSV File...", file_menu)
        action.triggered.connect(lambda: self.grid_canvas.save_csv_file())
        file_menu.addAction(action)
        action = QAction("Save Image...", file_menu)
        action.triggered.connect(lambda: self.grid_canvas.save_image())
        file_menu.addAction(action)

        action = QAction("Find Cell Pattern...", cell_menu)
        action.triggered.connect(lambda *args, f=self.grid_canvas.find_cell_pattern: f())
        menu.addAction(action)

        headers_menu = self.alignment.add_headers_menu_entry(menu)
        if "Numbering" not in [hdr.name for hdr in self.alignment.headers]:
            action = headers_menu.addAction("Show Alignment Numbering")
            action.triggered.connect(lambda *, l=len(self.alignment.seqs[0]), aln=self.alignment:
                aln.add_fixed_header("Numbering", [("1" if i == 0 else (str(i+1) if i % 10 == 9
                else (str(i+1) if i == l-1 else ' '))) for i in range(l)]))
        hdr_seq_menu = headers_menu.addMenu("Individual Sequence As Header")
        hdr_seq_menu.aboutToShow.connect(lambda *, s=self, m=hdr_seq_menu:
            s._menu_of_seqs(m, "", s.alignment.seqs,
            lambda seq, *, aln=s.alignment: aln.add_fixed_header(seq.name, seq.characters)))

        action = QAction("Order Rows By Residue Property...", menu)
        action.triggered.connect(lambda *, f=self.grid_canvas.show_resprop_tool: f())
        menu.addAction(action)

        action = QAction("Scroll To Show New Selection If Needed", menu)
        action.setCheckable(True)
        action.setChecked(self.settings.scroll_to_sel)
        action.toggled.connect(lambda checked, *args, settings=self.settings:
            setattr(settings, "scroll_to_sel", checked))
        menu.addAction(action)

        settings_action = QAction("Settings...", menu)
        settings_action.triggered.connect(self.show_settings)
        menu.addAction(settings_action)

        structure_menu = menu.addMenu("Structure")
        from chimerax.atomic import all_atomic_structures
        any_structures = bool(all_atomic_structures(self.session))

        action = QAction("Associations...", structure_menu)
        action.triggered.connect(lambda *args, f=self.grid_canvas.manage_associations: f())
        action.setEnabled(any_structures)
        structure_menu.addAction(action)

        action = QAction("Label Residues...", structure_menu)
        action.triggered.connect(lambda *args, f=self.grid_canvas.label_residues: f())
        action.setEnabled(bool(self.alignment.associations))
        structure_menu.addAction(action)

        import sys
        if sys.platform == "darwin":
            action = QAction("Suppress Horizontal Scrollbar", menu)
            action.setCheckable(True)
            action.setChecked(self.settings.mac_no_hscrollbar)
            action.toggled.connect(lambda checked, *args, canvas=self.grid_canvas:
                canvas.show_hscrollbar(not checked))
        menu.addAction(action)

    def show_settings(self):
        if not hasattr(self, "settings_tool"):
            from .settings_tool import SettingsTool
            self.settings_tool = SettingsTool(self,
                self.tool_window.create_child_window("Profile Grid Settings", close_destroys=False))
            self.settings_tool.tool_window.manage(None)
        self.settings_tool.tool_window.shown = True

    @classmethod
    def restore_snapshot(cls, session, data):
        inst = super().restore_snapshot(session, data['ToolInstance'])
        inst._finalize_init(data['alignment'], session_data=(data['grid data'], data['weights']))
        inst.grid_canvas.restore_state(data['grid canvas'])
        return inst

    SESSION_SAVE = True

    def take_snapshot(self, session, flags):
        data = {
            'ToolInstance': ToolInstance.take_snapshot(self, session, flags),
            'alignment': self.alignment,
            'grid data': self.grid_canvas.grid_data,
            'weights': self.grid_canvas.weights,
            'grid canvas': self.grid_canvas.state()
        }
        return data

    def _menu_of_seqs(self, menu, prefix, seqs, seq_func, *, initialize_menu_func=None):
        menu.clear()
        if initialize_menu_func is not None:
            recurse = initialize_menu_func(menu)
        target_menu_size = 10
        if len(seqs) <= 1.5 * target_menu_size:
            for seq in sorted(seqs, key=lambda seq: seq.name.lower()):
                action = menu.addAction(seq.name)
                action.triggered.connect(lambda *args, f=seq_func, seq=seq: f(seq))
            return
        prev_boxes = None
        num_chars = 1
        prefix_len = len(prefix)
        while True:
            boxes = {}
            for seq in seqs:
                boxes.setdefault(seq.name[prefix_len:prefix_len+num_chars], []).append(seq)
            if prev_boxes is None:
                prev_boxes = boxes
                num_chars += 1
                continue
            if abs(len(prev_boxes) - target_menu_size) < abs(len(boxes) - target_menu_size):
                best_boxes = prev_boxes
                break
            prev_boxes = boxes
            num_chars += 1

        for addition in sorted(list(best_boxes.keys()), key=lambda add: add.lower()):
            box = best_boxes[addition]
            if len(box) == 1:
                seq = box[0]
                action = menu.addAction(seq.name)
                action.triggered.connect(lambda *args, f=seq_func, seq=seq: f(seq))
            else:
                submenu = menu.addMenu(prefix + addition + '...')
                if initialize_menu_func is not None and recurse:
                    kw = { 'initialize_menu_func': initialize_menu_func }
                else:
                    kw = {}
                submenu.aboutToShow.connect(lambda *, s=self, m=submenu, prefix=prefix+addition, seqs=box,
                    kw=kw: s._menu_of_seqs(m, prefix, seqs, seq_func, **kw))
