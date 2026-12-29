"""LogView resolves CSS4 system colors (such as Canvas) from its Qt palette."""
import os

import pytest


@pytest.fixture
def log_view(monkeypatch):
    from Qt.QtWidgets import QApplication
    from chimerax.log.view import LogView

    if QApplication.instance() is None and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    if not isinstance(app, QApplication):
        pytest.skip("Requires a GUI application")
    view = LogView(None, link_cb=lambda u: None, command_color_cb=lambda: "#ddd")
    yield view
    view.close()
    view.deleteLater()
    app.processEvents()


def test_collated_note_canvas_background_follows_palette(log_view):
    from Qt.QtGui import QColor, QPalette

    # CollatingLog.log_summary emits style="background-color:Canvas" for notes.
    html = (
        "<table><tbody><tr>"
        "<td><i>note</i></td>"
        '<td style="background-color:Canvas">Informational note</td>'
        "</tr></tbody></table>"
    )
    for base, text in (("#ffffff", "#000000"), ("#121212", "#ffffff")):
        pal = log_view.palette()
        pal.setColor(QPalette.ColorRole.Base, QColor(base))
        pal.setColor(QPalette.ColorRole.Text, QColor(text))
        log_view.setPalette(pal)
        log_view.set_content(html, [0], 0, replaced=True)
        table = log_view.document().rootFrame().childFrames()[0]
        cell_bg = table.cellAt(0, 1).format().background().color()
        assert cell_bg.isValid()
        assert cell_bg.name() == base
