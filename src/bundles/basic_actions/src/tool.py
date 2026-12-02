# vim: set expandtab shiftwidth=4 softtabstop=4:
from functools import partial
from pathlib import Path

from Qt.QtCore import Qt
from Qt.QtGui import QColor, QIcon
from Qt.QtWidgets import (
    QCheckBox, QColorDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter,
    QStyle, QStyleOptionButton, QStylePainter, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout, QWidget,
)

from chimerax.core.tools import ToolInstance
from chimerax.ui import MainToolWindow


class _ElidingButton(QPushButton):
    def paintEvent(self, event):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        contents = self.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, self)
        option.text = option.fontMetrics.elidedText(option.text, Qt.TextElideMode.ElideRight, contents.width())
        painter = QStylePainter(self)
        painter.drawControl(QStyle.ControlElement.CE_PushButton, option)


class BasicActionsTool(ToolInstance):
    SESSION_ENDURING = False
    SESSION_SAVE = True
    name = "Basic Actions"
    help = "help:user/tools/basicactions.html"

    def __init__(self, session, tool_name):
        super().__init__(session, tool_name)
        self._nonmatching = {}
        self._updating_names = False
        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area
        layout = QVBoxLayout(parent)
        filters = QHBoxLayout()
        self._show_all = QCheckBox("Show built-in specifier names")
        self._hide_nonmatching = QCheckBox("Hide non-matching names")
        filters.addWidget(self._show_all)
        filters.addWidget(self._hide_nonmatching)
        filters.addStretch()
        layout.addLayout(filters)
        layout.addWidget(QLabel("Select uses the current Select menu mode."))

        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter)
        self._names_label, self._names = self._add_table(splitter, ("Name", "Info"), stretch_text=True)
        self._components_label, self._components = self._add_table(splitter, ("Type", "Specifier"))
        icon_dir = Path(__file__).with_name("lib")
        self._icons = {
            (kind, action): QIcon(str(icon_dir / (kind + action + ".png")))
            for kind in ("atom", "rib", "surf") for action in ("show", "hide")
        }
        self._color_icon = QIcon(str(icon_dir / "colorpicker.svg"))

        from chimerax.core.models import ADD_MODELS, REMOVE_MODELS
        from chimerax.core.toolshed import get_toolshed
        triggers = session.triggers
        selector_triggers = get_toolshed().triggers
        self._handlers = [
            triggers.add_handler(ADD_MODELS, self.update_models),
            triggers.add_handler(REMOVE_MODELS, self.update_models),
            selector_triggers.add_handler("selector registered", self._selector_changed),
            selector_triggers.add_handler("selector deregistered", self._selector_changed),
        ]
        self._show_all.toggled.connect(self.update_names)
        self._hide_nonmatching.toggled.connect(self.update_names)
        self.update_models()
        parent.resize(575, 400)
        self.tool_window.manage(placement="side")

    @staticmethod
    def _add_table(splitter, columns, *, stretch_text=False):
        panel = QWidget(splitter)
        layout = QVBoxLayout(panel)
        label = QLabel()
        layout.addWidget(label)
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels((*columns, "Atom", "Cartoon", "Surface"))
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().hide()
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if stretch_text:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            table.setWordWrap(False)
            table.setTextElideMode(Qt.TextElideMode.ElideRight)
        header.setSortIndicator(0, Qt.SortOrder.AscendingOrder)
        table.setSortingEnabled(True)
        layout.addWidget(table)
        return label, table

    def _fill_table(self, table, rows, selector_column):
        table.setSortingEnabled(False)
        table.setRowCount(0)
        table.setRowCount(len(rows))
        for row, (first, second, emphasize) in enumerate(rows):
            values = (first, second)
            selector = values[selector_column]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                font = item.font()
                font.setBold(emphasize)
                item.setFont(font)
                table.setItem(row, column, item)
                if column == selector_column:
                    button_class = _ElidingButton if selector_column == 0 else QPushButton
                    button = button_class(value or "Select")
                    if selector_column == 0:
                        button.setToolTip(value)
                    button.setFont(font)
                    button.setAccessibleName("Select " + selector)
                    button.clicked.connect(partial(self._select, selector))
                    table.setCellWidget(row, column, button)
            for column, (target, kind) in enumerate(
                    (("abp", "atom"), ("c", "rib"), ("s", "surf")), start=2):
                controls = QWidget()
                layout = QHBoxLayout(controls)
                layout.setContentsMargins(2, 0, 2, 0)
                representation = table.horizontalHeaderItem(column).text().lower()
                for action in ("show", "hide"):
                    button = QToolButton()
                    button.setIcon(self._icons[kind, action])
                    label = f"{action.capitalize()} {representation}"
                    button.setToolTip(label)
                    button.setAccessibleName(f"{label} for {selector}")
                    button.clicked.connect(partial(self._display, action, selector, target))
                    layout.addWidget(button)
                color = QToolButton()
                color.setIcon(self._color_icon)
                color.setToolTip(f"Color {representation}")
                color.setAccessibleName(f"Color {representation} for {selector}")
                color.clicked.connect(partial(self._choose_color, selector, target, color))
                layout.addWidget(color)
                table.setCellWidget(row, column, controls)
        table.resizeRowsToContents()
        table.setSortingEnabled(True)

    def _select(self, selector):
        self.session.ui.main_window.select_by_mode(selector)

    def _display(self, action, selector, target):
        from chimerax.core.commands import run
        run(self.session, f"{action} {selector} target {target}")

    def _choose_color(self, selector, target, button):
        initial = button.property("selectedColor") or QColor("#ffcf00")
        color = QColorDialog.getColor(initial, button, "Choose Color")
        if not color.isValid():
            return
        button.setProperty("selectedColor", color)
        from chimerax.core.commands import run
        run(self.session, f"color {selector} {color.name()} target {target}")

    def delete(self):
        for handler in self._handlers:
            handler.remove()
        self._handlers.clear()
        super().delete()

    def update_models(self, *_):
        from chimerax.atomic import AtomicStructure
        self._nonmatching.clear()
        rows = []
        for model in sorted(self.session.models.list(type=AtomicStructure)):
            if len(model.chains):
                rows.extend(("Chain", chain.atomspec, False) for chain in model.chains)
            else:
                rows.append(("Model", model.atomspec, False))
        self._components_label.setText(f"Model components ({len(rows)})")
        self._fill_table(self._components, rows, 1)
        self.update_names()

    def _selector_changed(self, trigger, data):
        if not self._updating_names:
            self._nonmatching.clear()
            self.update_names()

    def update_names(self, *_):
        if self._updating_names:
            return
        self._updating_names = True
        try:
            from .cmd import name_list
            from chimerax.core.commands import is_selector_atomic, is_selector_user_defined
            show_all = self._show_all.isChecked()
            hide_nonmatching = self._hide_nonmatching.isChecked()
            names = name_list(self.session, builtins=show_all, log=False)
            rows = [
                (name, names[name], is_selector_user_defined(name))
                for name in sorted(names)
                if is_selector_atomic(name)
                and (not hide_nonmatching or not self._is_nonmatching(name))
            ]
            label = "Built-in and user-defined names" if show_all else "User-defined names"
            self._names_label.setText(f"{label} ({len(rows)})")
            self._fill_table(self._names, rows, 0)
        finally:
            self._updating_names = False

    def _is_nonmatching(self, name):
        if name not in self._nonmatching:
            from chimerax.core.commands import get_selector, is_selector_atomic
            from chimerax.core.objects import Objects
            selector = get_selector(name)
            if callable(selector):
                objects = Objects()
                selector(self.session, self.session.models.list(), objects)
                nonmatching = objects.num_atoms == 0 and objects.num_pseudobonds == 0
            elif isinstance(selector, Objects):
                nonmatching = selector.num_atoms == 0 and selector.num_pseudobonds == 0
            else:
                nonmatching = is_selector_atomic(name)
            self._nonmatching[name] = nonmatching
        return self._nonmatching[name]

    def take_snapshot(self, session, flags):
        return {
            "_super": super().take_snapshot(session, flags),
            "_show_all": self._show_all.isChecked(),
            "_hide_nonmatching": self._hide_nonmatching.isChecked(),
        }

    @classmethod
    def restore_snapshot(cls, session, data):
        tool = super().restore_snapshot(session, data["_super"])
        if tool is not None:
            tool._show_all.setChecked(data["_show_all"])
            tool._hide_nonmatching.setChecked(data["_hide_nonmatching"])
        return tool
