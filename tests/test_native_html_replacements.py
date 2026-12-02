"""Regression tests for the native Qt versions of three ChimeraX panels."""

import importlib.util
import os
from pathlib import Path

import pytest


@pytest.fixture
def qt_app(monkeypatch):
    from Qt.QtWidgets import QApplication
    if not any(os.environ.get(key) for key in ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def load_source(monkeypatch):
    def load(bundle, filename):
        import sys
        name = f"chimerax.{bundle}._native_ui_test"
        path = Path(__file__).resolve().parents[1] / "src" / "bundles" / bundle / "src" / filename
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module
    return load


def test_about_renders_local_image(qt_app, load_source, monkeypatch):
    from Qt.QtCore import QUrl
    from Qt.QtGui import QTextDocument
    from Qt.QtWidgets import QMainWindow, QTextBrowser

    from chimerax.ui import gui as installed_gui
    gui = load_source("ui", "gui.py")
    # The final about.html is generated as part of the bundle build.
    monkeypatch.setattr(gui, "__file__", installed_gui.__file__)
    window = QMainWindow()
    gui.MainWindow._about(window, None)
    browser = window._about_dialog
    assert isinstance(browser, QTextBrowser)
    assert browser.openExternalLinks()
    assert "UCSF ChimeraX" in browser.toPlainText()
    resource = browser.document().resource(
        QTextDocument.ResourceType.ImageResource, QUrl("splash.jpg"))
    assert resource is not None and not resource.isNull()
    browser.close()
    gui.MainWindow._about(window, None)
    assert window._about_dialog is browser
    browser.close()
