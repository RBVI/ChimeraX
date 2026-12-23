"""HtmlView keeps local file URL access enabled alongside remote URL access."""
import os

import pytest


def test_htmlview_allows_local_file_and_remote_urls(monkeypatch):
    qt = pytest.importorskip("Qt")
    if not qt.qt_have_web_engine():
        pytest.skip("Requires QtWebEngine")

    from Qt.QtWebEngineCore import QWebEngineProfile
    from Qt.QtWidgets import QApplication
    from chimerax.ui.widgets.htmlview import HtmlView

    if QApplication.instance() is None and not os.environ.get("QT_QPA_PLATFORM"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    if not isinstance(app, QApplication):
        pytest.skip("Requires a GUI application")

    profile = QWebEngineProfile()
    view = HtmlView(profile=profile)
    try:
        settings = view.page().settings()
        assert settings.testAttribute(
            settings.WebAttribute.LocalContentCanAccessFileUrls
        )
        assert settings.testAttribute(
            settings.WebAttribute.LocalContentCanAccessRemoteUrls
        )
    finally:
        page = view.page()
        view.setPage(None)
        page.deleteLater()
        view.close()
        view.deleteLater()
        app.processEvents()
        del page
        del profile
