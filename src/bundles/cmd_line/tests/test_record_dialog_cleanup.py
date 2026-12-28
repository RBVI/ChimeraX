"""Verify CommandHistory destroys its Save Commands QFileDialog after closing."""
import gc
import os
from types import SimpleNamespace

import pytest


def _ensure_qapp(monkeypatch):
    pytest.importorskip("Qt")
    from Qt.QtWidgets import QApplication

    if QApplication.instance() is None and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    if not isinstance(app, QApplication):
        pytest.skip("Requires a GUI application")
    return app


def _flush_deferred_deletes(app):
    from Qt.QtCore import QEvent

    gc.collect()
    app.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    gc.collect()


def test_command_history_record_dialog_destroys_after_close(monkeypatch):
    app = _ensure_qapp(monkeypatch)

    from Qt.QtCore import QTimer
    from Qt.QtWidgets import QFileDialog, QWidget
    from chimerax.cmd_line.tool import _HistoryDialog

    ui_area = QWidget()
    fmt = SimpleNamespace(
        name="ChimeraX commands",
        suffixes=[".cxc"],
        nicknames=["cxc"],
    )
    class _DataFormats:
        def __getitem__(self, _key):
            return fmt

        def qt_file_filter(self, _fmt):
            return "ChimeraX commands (*.cxc)"

    session = SimpleNamespace(data_formats=_DataFormats())

    history = _HistoryDialog.__new__(_HistoryDialog)
    history.controller = SimpleNamespace(session=session)
    history._window = SimpleNamespace(ui_area=ui_area)
    history._record_amount = "all"
    history._record_append = False
    history._record_dir = None

    orig_exec = QFileDialog.exec

    def auto_reject_exec(self):
        QTimer.singleShot(0, self.reject)
        return orig_exec(self)

    monkeypatch.setattr(QFileDialog, "exec", auto_reject_exec)

    try:
        for _ in range(3):
            history.button_clicked(history.record_label)
            _flush_deferred_deletes(app)
            assert ui_area.findChildren(QFileDialog) == []
            assert history.save_amount_widget is None
            assert history.append_checkbox is None
            assert history.overwrite_disclaimer is None
    finally:
        ui_area.deleteLater()
        _flush_deferred_deletes(app)
