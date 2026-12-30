"""Verify MainSaveDialog destroys its non-native QFileDialog after closing."""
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


def test_main_save_dialog_destroys_dialog_after_close(monkeypatch):
    app = _ensure_qapp(monkeypatch)

    from Qt.QtCore import QTimer
    from Qt.QtWidgets import QFileDialog, QMainWindow
    from chimerax.save_command.dialog import MainSaveDialog

    fmt = SimpleNamespace(
        name="ChimeraX session",
        suffixes=[".cxs"],
        nicknames=["session"],
    )
    provider_info = SimpleNamespace(bundle_info=SimpleNamespace(installed=True))
    save_mgr = SimpleNamespace(
        save_data_formats=[fmt],
        provider_info=lambda _fmt: provider_info,
        save_args_widget=lambda _fmt: None,
    )
    data_formats = SimpleNamespace(
        qt_file_filter=lambda _fmt: "ChimeraX session (*.cxs)",
        save_format_from_file_name=lambda _fname: fmt,
    )
    main_window = QMainWindow()
    session = SimpleNamespace(
        save_command=save_mgr,
        data_formats=data_formats,
        ui=SimpleNamespace(main_window=main_window),
        logger=SimpleNamespace(warning=lambda _msg: None),
    )

    main_dialog = MainSaveDialog()

    # Auto-reject each non-native dialog shortly after exec() starts.
    orig_exec = QFileDialog.exec

    def auto_reject_exec(self):
        QTimer.singleShot(0, self.reject)
        return orig_exec(self)

    monkeypatch.setattr(QFileDialog, "exec", auto_reject_exec)

    try:
        for _ in range(3):
            main_dialog.display(session, parent=main_window)
            _flush_deferred_deletes(app)
            assert main_window.findChildren(QFileDialog) == []
            assert main_dialog._current_option is None
            assert main_dialog._no_options_label is None
            assert main_dialog._options_layout is None
    finally:
        main_window.deleteLater()
        _flush_deferred_deletes(app)
