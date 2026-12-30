"""Verify show_open_folder_dialog destroys its non-native QFileDialog after closing."""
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


def test_show_open_folder_dialog_destroys_dialog_after_close(monkeypatch):
    app = _ensure_qapp(monkeypatch)

    from Qt.QtCore import QTimer
    from Qt.QtWidgets import QFileDialog, QMainWindow
    from chimerax.open_command import dialog as open_dialog

    fmt1 = SimpleNamespace(synopsis="DICOM", nicknames=["dicom"], allow_directory=True)
    fmt2 = SimpleNamespace(synopsis="TIFF", nicknames=["tiff"], allow_directory=True)
    main_window = QMainWindow()
    session = SimpleNamespace(
        open_command=SimpleNamespace(open_data_formats=[fmt1, fmt2]),
        ui=SimpleNamespace(main_window=main_window),
    )

    import chimerax.core.filehistory as fh_mod
    monkeypatch.setattr(fh_mod, "file_history", lambda _ses: SimpleNamespace(files=[]))

    orig_exec = QFileDialog.exec

    def auto_reject_exec(self):
        QTimer.singleShot(0, self.reject)
        return orig_exec(self)

    monkeypatch.setattr(QFileDialog, "exec", auto_reject_exec)

    try:
        for _ in range(3):
            open_dialog.show_open_folder_dialog(session)
            _flush_deferred_deletes(app)
            assert main_window.findChildren(QFileDialog) == []
    finally:
        open_dialog._last_folder_format = None
        main_window.deleteLater()
        _flush_deferred_deletes(app)
