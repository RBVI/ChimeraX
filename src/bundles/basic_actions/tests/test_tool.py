import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def tool(monkeypatch, test_production_session):
    from Qt.QtGui import QIcon
    from Qt.QtWidgets import QApplication

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    src = Path(__file__).parents[1] / "src"
    spec = importlib.util.spec_from_file_location("basic_actions_tool", src / "tool.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tool = module.BasicActionsTool.__new__(module.BasicActionsTool)
    tool._session = lambda: test_production_session
    tool._icons = {
        (kind, action): QIcon(str(src / "lib" / f"{kind}{action}.png"))
        for kind in ("atom", "rib", "surf") for action in ("show", "hide")
    }
    tool._color_icon = QIcon(str(src / "lib" / "colorpicker.svg"))
    yield tool
    app.processEvents()


def test_name_and_info_fit_viewport(tool, monkeypatch):
    from Qt.QtCore import Qt
    from Qt.QtWidgets import QApplication, QSplitter

    splitter = QSplitter()
    _, table = tool._add_table(splitter, ("Name", "Info"), stretch_text=True)
    name = "long_selector_name_" * 100
    info = "A long specifier description " * 100
    selected = []
    monkeypatch.setattr(tool, "_select", selected.append)
    tool._fill_table(table, [(name, info, False)], 0)
    splitter.resize(560, 220)
    splitter.show()
    QApplication.processEvents()
    button = table.cellWidget(0, 0)

    for width in (560, 480):
        splitter.resize(width, 220)
        QApplication.processEvents()
        assert table.horizontalHeader().length() == table.viewport().width()
        assert table.columnWidth(0) < table.fontMetrics().horizontalAdvance(name)
        assert button.width() <= table.columnWidth(0)
        assert table.columnWidth(1) < table.fontMetrics().horizontalAdvance(info)
    assert table.textElideMode() == Qt.TextElideMode.ElideRight
    assert not table.wordWrap()
    assert table.item(0, 1).toolTip() == info
    assert button.toolTip() == name
    button.click()
    assert selected == [name]


@pytest.mark.parametrize("columns, row, selector_column", [
    (("Name", "Info"), ("protein", "Protein atoms", False), 0),
    (("Type", "Specifier"), ("Chain", "#1/A", False), 1),
])
def test_paint_buttons(tool, monkeypatch, columns, row, selector_column):
    from Qt.QtGui import QColor
    from Qt.QtWidgets import QColorDialog, QSplitter, QToolButton
    from chimerax.core import commands

    splitter = QSplitter()
    _, table = tool._add_table(splitter, columns)
    tool._fill_table(table, [row], selector_column)
    calls = []
    monkeypatch.setattr(commands, "run", lambda session, command: calls.append(command))
    colors = iter([QColor(), QColor("#123456"), QColor("#123456"), QColor("#123456")])
    monkeypatch.setattr(QColorDialog, "getColor", lambda *args: next(colors))

    for column, target in enumerate(("abp", "c", "s"), start=2):
        _, _, paint = table.cellWidget(0, column).findChildren(QToolButton)
        assert not paint.icon().pixmap(16, 16).isNull()
        if column == 2:
            paint.click()
            assert calls == []
        paint.click()
        assert calls[-1] == f"color {row[selector_column]} #123456 target {target}"
