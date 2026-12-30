"""Verify non-native OpenDialog/SaveQGraphicsDialog clean up after closing."""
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


def test_open_dialogs_delete_later_on_close(monkeypatch):
    app = _ensure_qapp(monkeypatch)

    from Qt.QtCore import QTimer
    from Qt.QtWidgets import QFileDialog, QMainWindow
    from chimerax.ui.open_save import OpenDialog, OpenDialogWithMessage

    main_window = QMainWindow()
    orig_exec = QFileDialog.exec

    def auto_reject_exec(self):
        QTimer.singleShot(0, self.reject)
        return orig_exec(self)

    monkeypatch.setattr(QFileDialog, "exec", auto_reject_exec)

    try:
        dlg1 = OpenDialogWithMessage(main_window, message="Replace file")
        assert dlg1.get_path() is None
        del dlg1
        _flush_deferred_deletes(app)
        assert main_window.findChildren(QFileDialog) == []

        dlg2 = OpenDialog(main_window)
        assert dlg2.get_path() is None
        del dlg2
        _flush_deferred_deletes(app)
        assert main_window.findChildren(QFileDialog) == []

        dlg3 = OpenDialog(main_window)
        assert dlg3.get_paths() is None
        del dlg3
        _flush_deferred_deletes(app)
        assert main_window.findChildren(QFileDialog) == []
    finally:
        main_window.deleteLater()
        _flush_deferred_deletes(app)


def test_save_qgraphics_dialog_deletes_later_on_close(monkeypatch):
    app = _ensure_qapp(monkeypatch)

    from Qt.QtCore import QTimer
    from Qt.QtWidgets import QFileDialog, QGraphicsScene, QGraphicsView
    from chimerax.ui.open_save import SaveQGraphicsDialog

    scene = QGraphicsScene()
    view = QGraphicsView(scene)
    session = SimpleNamespace(
        user_settings=None,
        logger=SimpleNamespace(info=lambda _msg: None),
    )
    SaveQGraphicsDialog.settings = SimpleNamespace(
        dpi=None,
        image_pad=2,
        save_area="visible",
        save_format="PNG",
        view_spacing=1,
    )

    orig_exec = QFileDialog.exec

    def auto_reject_exec(self):
        QTimer.singleShot(0, self.reject)
        return orig_exec(self)

    monkeypatch.setattr(QFileDialog, "exec", auto_reject_exec)

    try:
        dlg = SaveQGraphicsDialog(session, view)
        assert dlg.exec() is False
        del dlg
        _flush_deferred_deletes(app)
        assert view.findChildren(QFileDialog) == []
    finally:
        if hasattr(SaveQGraphicsDialog, "settings"):
            delattr(SaveQGraphicsDialog, "settings")
        view.deleteLater()
        scene.deleteLater()
        _flush_deferred_deletes(app)
