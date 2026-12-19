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

from Qt.QtWidgets import QVBoxLayout, QLabel, QHBoxLayout, QLineEdit, QPushButton, QDialog, QFileDialog
from Qt.QtGui import QIntValidator
from Qt.QtCore import Qt

from chimerax.core.commands import plural_of

from .gui import _md_tool_windows
from .cmd import OCC_AT_POINTS, OCC_AT_UNIFORM, OCC_AT_WEIGHTED

class OccupancyLauncher:

    def __init__(self, main_tool_window, launcher_window, structure):
        self.main_tool_window = main_tool_window
        self.tool_window = tw = launcher_window
        #tw.help = "help:user/commands/coordset.html#rmsd-map"
        def cleanup(self=self):
            inst = self.tool_window.tool_instance
            from .gui import _remove_tool_window
            _remove_tool_window(inst, "occupancy launcher")
            delattr(self.tool_window, 'cleanup')
        tw.cleanup = cleanup
        self.session = structure.session
        self.structure = structure
        layout = QVBoxLayout()
        layout.setSpacing(0)
        layout.setContentsMargins(0,0,0,0)
        tw.ui_area.setLayout(layout)

        title = QLabel("Collect positions of selected atoms over trajectory")
        title.setAlignment(Qt.AlignCenter)
        title.setFrameStyle(QLabel.Box | QLabel.Raised)
        title.setLineWidth(2)
        title.setMidLineWidth(3)
        layout.addWidget(title)

        self.settings = settings = OccupancySettings(self.session, "MD occupancy")
        from chimerax.ui.options import OptionsPanel, IntOption, BooleanOption, FloatOption
        from chimerax.ui.options import SymbolicEnumOption, StringOption
        options_panel = OptionsPanel(sorting=False, scrolled=False, contents_margins=(2,2,2,2))
        cs_ids = structure.coordset_ids
        min_cs = min(cs_ids)
        max_cs = max(cs_ids)
        self.start_opt = IntOption("Starting frame:", min_cs, None, min=min_cs, max=max_cs)
        options_panel.add_option(self.start_opt)
        from .util import default_step
        self.step_opt = IntOption("Step size:", default_step(len(cs_ids)), None, min=1, max=max_cs)
        options_panel.add_option(self.step_opt)
        self.end_opt = IntOption("Ending frame:", max_cs, None, min=min_cs, max=max_cs)
        options_panel.add_option(self.end_opt)
        self.do_cutoff_opt = BooleanOption('Limit data collection to within cutoff distance of any "held'
            ' steady" atoms:', settings.limit_collection, None)
        options_panel.add_option(self.do_cutoff_opt)
        self.cutoff_opt = FloatOption("Cutoff distance:", settings.distance_cutoff, None, min=0.0, max=999.9)
        options_panel.add_option(self.cutoff_opt)
        self.resolution_opt = FloatOption("Volume grid spacing:", settings.grid_spacing, None, min=0.001,
            max=999.9)
        options_panel.add_option(self.resolution_opt)
        self.volume_name_opt = StringOption("Volume data name:", structure.name, None)
        options_panel.add_option(self.volume_name_opt)
        self.separate_opt = BooleanOption("Collect data separately for each atom type in selection:",
            settings.separate_collection, None,
            balloon="Create a volume data set for each type of atom type\n"
            "(sp2 oxygen, aromatic carbon, etc.) in current selection")
        options_panel.add_option(self.separate_opt)
        treatment_values = [OCC_AT_POINTS, OCC_AT_UNIFORM, OCC_AT_WEIGHTED]
        labeling = {
            OCC_AT_POINTS: "points",
            OCC_AT_UNIFORM: "uniform VDW spheres",
            OCC_AT_WEIGHTED: "center-weighted VDW spheres"
        }
        treatment_labels = [labeling[val] for val in treatment_values]
        self.treatment_opt = SymbolicEnumOption("Treat atoms as:", settings.atom_treatment, None,
            values=treatment_values, labels=treatment_labels)
        options_panel.add_option(self.treatment_opt)
        layout.addWidget(options_panel)

        from Qt.QtWidgets import QDialogButtonBox as qbbox
        self.bbox = bbox = qbbox(qbbox.Ok | qbbox.Close | qbbox.Help)
        bbox.accepted.connect(self.calculate_occupancy)
        bbox.rejected.connect(tw.destroy)
        if getattr(tw, 'help', None):
            from chimerax.core.commands import run
            bbox.helpRequested.connect(lambda *, run=run, ses=self.session, tw=tw:
                run(ses, "help " + tw.help))
        else:
            bbox.button(qbbox.Help).setEnabled(False)
        # Put the buttons below the status bar
        tw.ui_area.parent().layout().addWidget(bbox)

        tw.manage(None)

        if not self.structure.md_steady_atoms:
            from Qt.QtCore import QTimer
            blank = 10
            QTimer.singleShot(100, lambda tw=tw: tw.status("No atoms being held steady", color="red",
                blank_after=blank))
            QTimer.singleShot(100, lambda tw=tw: tw.status("See Help (in context menu)", secondary=True,
                blank_after=blank))

    def calculate_occupancy(self):
        from chimerax.ui import tool_user_error
        start = self.start_opt.value
        step = self.step_opt.value
        end = self.end_opt.value
        do_cutoff = self.do_cutoff_opt.value
        cutoff = self.cutoff_opt.value
        res = self.resolution_opt.value
        name = self.volume_name_opt.value
        separate = self.separate_opt.value
        treatment = self.treatment_opt.value

        atoms = self.structure.atoms
        sel_atoms = atoms.filter(atoms.selecteds)

        if not sel_atoms:
            return tool_user_error("No trajectory atoms selected")

        if end < start:
            return tool_user_error("End frame can't be less than start frame")

        self.settings.limit_collection = do_cutoff
        self.settings.distance_cutoff = cutoff
        self.settings.grid_spacing = res
        self.settings.separate_collection = separate
        self.settings.atom_treatment = treatment

        bound = cutoff if do_cutoff else None

        self.tool_window.destroy()
        from chimerax.core.commands import IntArg, FloatArg, StringArg, BoolArg, run
        args = ["%s & sel" % self.structure.atomspec]
        for kw_name, val in [('start', start), ('step', step), ('end', end)]:
            args.append(kw_name)
            args.append(IntArg.unparse(val))
        if bound:
            args.append('cutoffDistance')
            args.append(FloatArg.unparse(bound))
        args.append('gridSpacing')
        args.append(FloatArg.unparse(res))
        args.append('treatment')
        args.append(StringArg.unparse(treatment))
        if name:
            args.append('volumeName')
            args.append(StringArg.unparse(name))
        args.append('byType')
        args.append(BoolArg.unparse(separate))
        run(self.session, 'md occupancy ' + ' '.join(args))

from chimerax.core.settings import Settings
class OccupancySettings(Settings):
    AUTO_SAVE = {
        "limit_collection": True,
        "distance_cutoff": 10.0,
        "grid_spacing": 1.0,
        "separate_collection": True,
        "atom_treatment": OCC_AT_POINTS
    }

def show_occupancy_launcher(main_tool_window, structure):
    inst = main_tool_window.tool_instance
    inst_window_info = _md_tool_windows.setdefault(inst, {})
    try:
        occupancy_launcher = inst_window_info["occupancy launcher"]
    except KeyError:
        occupancy_launcher = inst_window_info["occupancy launcher"] = OccupancyLauncher(main_tool_window,
            main_tool_window.create_child_window("Calculate Atomic Occupancy", statusbar=True), structure)

    occupancy_launcher.tool_window.shown = True

