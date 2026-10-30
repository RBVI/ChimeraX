# vim: set expandtab ts=4 sw=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2022 Regents of the University of California. All rights reserved.
# The ChimeraX application is provided pursuant to the ChimeraX license
# agreement, which covers academic and commercial uses. For more details, see
# <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
#
# This particular file is part of the ChimeraX library. You can also
# redistribute and/or modify it under the terms of the GNU Lesser General
# Public License version 2.1 as published by the Free Software Foundation.
# For more details, see
# <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
#
# THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
# EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
# LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
# VERSION 2.1
#
# This notice must be embedded in or attached to all copies, including partial
# copies, of the software or any revisions or derivations thereof.
# === UCSF ChimeraX Copyright ===

from copy import deepcopy
from .cmd import res_letters, res_letter_set

class ResPropTool:

    NEW_CATEGORY = "New category..."

    def __init__(self, grid, tool_window):
        self.grid = grid
        self.tool_window = tool_window
        #tool_window.help = "help:user/tools/sequenceviewer.html#association"

        # Also initializes self.settings as long as _tool is None
        self.category_info = deepcopy(get_categories(grid.pg.session))
        global _tool
        _tool = self
        def tool_to_none():
            global _tool
            _tool = None
        tool_window.cleanup = tool_to_none

        from Qt.QtWidgets import QHBoxLayout, QVBoxLayout, QLabel, QWidget, QPushButton, QMenu, QSpinBox
        from Qt.QtWidgets import QGridLayout, QRadioButton, QButtonGroup, QCheckBox
        from Qt.QtCore import Qt
        layout = QVBoxLayout()
        layout.setSpacing(2)

        choose_cat_layout = QHBoxLayout()
        choose_cat_layout.addStretch(1)
        choose_cat_layout.addWidget(QLabel("Category:"))
        # Copy category settings so that the settings knows it's changed when we save it
        self.cat_button = QPushButton(self.category_names[0])
        menu = QMenu(self.cat_button)
        menu.aboutToShow.connect(lambda *, menu=menu, self=self:
            (menu.clear(), [menu.addAction(item) for item in (self.category_names + [self.NEW_CATEGORY])]))
        menu.triggered.connect(lambda action, *args, f=self._handle_category: f(action.text()))
        self.cat_button.setMenu(menu)
        choose_cat_layout.addWidget(self.cat_button)
        choose_cat_layout.addStretch(1)
        layout.addLayout(choose_cat_layout)

        col_layout = QHBoxLayout()
        layout.addLayout(col_layout)

        section_layout = QVBoxLayout()
        col_layout.addLayout(section_layout)
        misc_layout = QVBoxLayout()
        col_layout.addLayout(misc_layout)

        num_sections_layout = QHBoxLayout()
        num_sections_layout.addStretch(1)
        num_sections_layout.addWidget(QLabel("Number of sections:"))
        self.num_sections_box = ns_box = QSpinBox()
        ns_box.setRange(2, 5)
        ns_box.valueChanged.connect(self._num_sections_changed)
        num_sections_layout.addWidget(ns_box)
        num_sections_layout.addStretch(1)
        section_layout.addLayout(num_sections_layout)

        category_layout = QHBoxLayout()
        category_layout.addStretch(1)
        residue_layout = QGridLayout()
        residue_layout.addWidget(QLabel("Residue"), 0, 0, 2, 2, alignment=Qt.AlignCenter)
        residue_layout.addWidget(QLabel("Section"), 0, 2, 1, 5, alignment=Qt.AlignCenter)
        self.section_labels = []
        for i in range(5):
            section_label = QLabel(str(i+1))
            self.section_labels.append(section_label)
            residue_layout.addWidget(section_label, 1, 2+i, alignment=Qt.AlignCenter)
        residue_layout.addWidget(QLabel("Color label?"), 2, 0, 1, 2, alignment=Qt.AlignRight)
        residue_layout.addWidget(QLabel("Color:"), 3, 0, 1, 2, alignment=Qt.AlignRight)
        from chimerax.ui.widgets import ColorButton
        self.color_checkboxes = cboxes = []
        self.color_buttons = cbuttons = []
        for i in range(5):
            cbox = QCheckBox()
            cbox.toggled.connect(lambda *args, i=i: self._color_toggled(i))
            cboxes.append(cbox)
            residue_layout.addWidget(cbox, 2, 2+i, alignment=Qt.AlignCenter)
            cbutton = ColorButton(max_size=(16,16))
            cbutton.color = "red"
            cbuttons.append(cbutton)
            residue_layout.addWidget(cbutton, 3, 2+i, alignment=Qt.AlignCenter)
        res_start = residue_layout.rowCount()
        from chimerax.atomic import Sequence
        for i, rl in enumerate(res_letters):
            residue_layout.addWidget(QLabel(rl), res_start+i, 0, alignment=Qt.AlignCenter)
            residue_layout.addWidget(QLabel('(' + Sequence.protein1to3[rl] + ')'), res_start+i, 1,
                alignment=Qt.AlignCenter)
        self.section_buttons = []
        button_groups = { row: QButtonGroup(tool_window.ui_area) for row in range(len(res_letters)) }
        for col in range(5):
            section = []
            self.section_buttons.append(section)
            for row in range(len(res_letters)):
                but = QRadioButton()
                button_groups[row].addButton(but)
                section.append(but)
                residue_layout.addWidget(but, res_start+row, 2+col)

        category_layout.addLayout(residue_layout)
        category_layout.addStretch(1)
        section_layout.addLayout(category_layout)

        save_layout = QHBoxLayout()
        layout.addLayout(save_layout)
        save_layout.addStretch(1)
        save_button = QPushButton("Save")
        save_button.clicked.connect(self._save)
        save_button.setToolTip("Save as startup defaults")
        save_layout.addWidget(save_button)
        save_layout.addStretch(1)
        reset_button = QPushButton("Reset")
        reset_button.clicked.connect(self._reset)
        reset_button.setToolTip("Reset to initial-installation defaults")
        save_layout.addWidget(reset_button)
        save_layout.addStretch(1)
        restore_button = QPushButton("Restore")
        restore_button.clicked.connect(self._restore)
        restore_button.setToolTip("Restore from saved defaults")
        save_layout.addWidget(restore_button)
        save_layout.addStretch(1)

        from Qt.QtWidgets import QDialogButtonBox as qbbox
        self.bbox = bbox = qbbox(qbbox.Ok | qbbox.Apply | qbbox.Close | qbbox.Help | qbbox.RestoreDefaults)
        bbox.accepted.connect(self.categorize)
        bbox.rejected.connect(lambda tw=self.tool_window: setattr(tw, 'shown', False))
        # Since ApplyRole is not AcceptRole, simply connecting to the Apply button won't dismiss the dialog
        bbox.button(qbbox.Apply).clicked.connect(lambda *args, f=self.categorize: f(apply=True))
        but = bbox.button(qbbox.RestoreDefaults)
        but.setText("No Categorization")
        but.clicked.connect(self.no_categorization)
        if getattr(tool_window, 'help', None) is None:
            bbox.button(qbbox.Help).setEnabled(False)
        else:
            from chimerax.core.commands import run
            bbox.helpRequested.connect(lambda *, run=run, ses=grid.pg.session, tw=tool_window:
                run(ses, "help " + tw.help))
        layout.addWidget(bbox)

        self._category_initialized = False
        self._handle_category(self.cat_button.text())

        tool_window.ui_area.setLayout(layout)

    def categorize(self, *args, apply=False):
        if not apply:
            self.tool_window.shown = False
            self.grid.pg.session.ui.processEvents()
        from chimerax.core.commands import StringArg, run, ColorArg
        cmd = ["sequence grid", StringArg.unparse(self.grid.alignment.ident), "categorize"]
        info = self._category_info_from_widgets()
        category = self.cat_button.text()
        session = self.grid.pg.session
        if category in self.category_info and self._category_equal(info, self.category_info[category]):
            cmd.extend(["preset", category])
        else:
            cmd.append("values")
            if info[-1][0] is None:
                cmd_info = info[:-1]
            else:
                cmd_info = info
            for color, letters in cmd_info:
                cmd.append("%s:%s" % ("" if color is None else color,
                    "".join(sorted([let for let in letters]))))
        run(session, ' '.join(cmd))

    @property
    def category_names(self):
        return sorted(list(self.category_info.keys()), key=lambda name: name.lower())

    def no_categorization(self):
        from chimerax.core.commands import StringArg, run
        cmd = ["sequence grid", StringArg.unparse(self.grid.alignment.ident), "categorize off"]
        run(self.grid.pg.session, ' '.join(cmd))

    def _category_equal(self, cat1, cat2):
        # This method needed because equal color names may differ in whitespace
        if len(cat1) != len(cat2):
            return False
        from chimerax.core.colors import Color
        for section1, section2 in zip(cat1, cat2):
            color1, letters1 = section1
            color2, letters2 = section2
            if letters1 != letters2:
                return False
            if color1 is None:
                if color2 is None:
                    continue
                return False
            if color2 is None:
                return False
            if Color(color1) != Color(color2):
                return False
        return True

    def _category_info_from_widgets(self):
        from chimerax.core.colors import color_name
        section_info = []
        num_sections = self.num_sections_box.value()
        for section in range(num_sections):
            colored = self.color_checkboxes[section].isChecked()
            if colored:
                color = color_name(self.color_buttons[section].get_color())
            else:
                color = None
            letters = set()
            section_buttons = self.section_buttons[section]
            for letter, button in zip(res_letters, section_buttons):
                if button.isChecked():
                    letters.add(letter)
            section_info.append((color, letters))
        return section_info

    def _color_toggled(self, section):
        self.color_buttons[section].setHidden(not self.color_checkboxes[section].isChecked())

    def _handle_category(self, category):
        if category == self.NEW_CATEGORY:
            self._new_category()
            return
        self.cat_button.setText(category)
        cat_info = self.category_info[category]
        self.num_sections_box.setValue(len(cat_info))
        if not self._category_initialized:
            # the category had the same number of sections as the initial spin box, so no signal fired...
            self._num_sections_changed(len(cat_info))
        for section, section_info in enumerate(cat_info):
            color, members = section_info
            if color is None:
                self.color_checkboxes[section].setChecked(False)
                self.color_buttons[section].setHidden(True)
            else:
                self.color_checkboxes[section].setChecked(True)
                self.color_buttons[section].color = color
            for let, but in zip(res_letters, self.section_buttons[section]):
                but.setChecked(let in members)

    def _new_category(self):
        from Qt.QtWidgets import QInputDialog
        category, okay = QInputDialog.getText(self.tool_window.ui_area, "Specify New Category Name",
            "New category name:")
        if not okay:
            return
        category = category.strip()
        from chimerax.ui import tool_user_error
        if not category:
            return tool_user_error("Category name is empty")
        if category in self.category_info:
            return tool_user_error("Category '%s' already exists!" % category)
        from chimerax.core.commands import StringArg, run, ColorArg
        cmd = ["sequence grid", StringArg.unparse(self.grid.alignment.ident), "categorize define",
            StringArg.unparse(category)]
        info = self._category_info_from_widgets()
        session = self.grid.pg.session
        if info[-1][0] is None:
            cmd_info = info[:-1]
        else:
            cmd_info = info
        for color, letters in cmd_info:
            cmd.append("%s:%s" % ("" if color is None else color, "".join(sorted([let for let in letters]))))
        run(session, ' '.join(cmd))
        self.cat_button.setText(category)

    def _num_sections_changed(self, new_sections):
        self._category_initialized = True
        for i, label in enumerate(self.section_labels):
            hidden = i+1 > new_sections
            label.setHidden(hidden)
            for button in self.section_buttons[i]:
                button.setHidden(hidden)
            self.color_checkboxes[i].setHidden(hidden)
            self.color_buttons[i].setHidden(hidden)

    def _reset(self):
        cat = self.cat_button.text()
        self.category_info = deepcopy(default_settings['categories'])
        if cat not in self.category_info:
            cat = sorted(list(self.category_info.keys()))[0]
        self._handle_category(cat)

    def _restore(self):
        cat = self.cat_button.text()
        self.category_info = deepcopy(self.settings.saved_value("categories"))
        if cat not in self.category_info:
            cat = sorted(list(self.category_info.keys()))[0]
        self._handle_category(cat)

    def _save(self):
        self.category_info[self.cat_button.text()] = self._category_info_from_widgets()
        self.settings.categories = self.category_info
        self.settings.save()

default_settings = {
    'categories': { name: [('forest green', set(members)),
            (None, set([rl for rl in res_letters if rl not in members]))]
        for name, members in [
            ("Hydrophobic", ['A', 'C', 'G', 'H', 'I', 'L', 'M', 'F', 'T', 'W', 'Y', 'V']),
            ("Positive", ['R', 'H', 'K']),
            ("Negative", ['D', 'E']),
            ("Polar", ['R', 'N', 'D', 'E', 'Q', 'H', 'K', 'S', 'T', 'W', 'Y']),
            ("Charged", ['R', 'D', 'E', 'H', 'K']),
            ("Small", ['A', 'N', 'D', 'C', 'G', 'P', 'S', 'T', 'V']),
            ("Tiny", ['A', 'G', 'S']),
            ("Aromatic", ['H', 'F', 'W', 'Y']),
            ("Aliphatic", ['I', 'L', 'V'])
        ]
    }
}

from  chimerax.core.settings import Settings
class _ResPropSettings(Settings):
    EXPLICIT_SAVE = deepcopy(default_settings)

_tool = None
def get_categories(session):
    if _tool is None:
        if not hasattr(ResPropTool, "settings"):
            ResPropTool.settings = _ResPropSettings(session, "Profile Grid residue properties")
        return ResPropTool.settings.categories
    return _tool.category_info
