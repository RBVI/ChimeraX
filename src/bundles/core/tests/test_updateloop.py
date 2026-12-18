"""Regression test ensuring UpdateLoop configures QTimer via setTimerType()."""

import importlib.util
from pathlib import Path
import sys
import types


def _load_updateloop_module():
    try:
        from chimerax.core import updateloop

        return updateloop
    except ImportError:
        core_src = Path(__file__).parents[1] / "src"
        spec = importlib.util.spec_from_file_location(
            "_chimerax_core_updateloop_test", core_src / "updateloop.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def test_start_redraw_timer_calls_set_timer_type(monkeypatch):
    updateloop = _load_updateloop_module()
    precise = object()
    calls = []

    class _FakeSignal:
        def connect(self, cb):
            calls.append(("connect", cb))

    class _FakeQTimer:
        def __init__(self):
            self.timeout = _FakeSignal()

        def setTimerType(self, timer_type):
            calls.append(("setTimerType", timer_type))

        def start(self, msec):
            calls.append(("start", msec))

    fake_qt_core = types.ModuleType("Qt.QtCore")
    fake_qt_core.QTimer = _FakeQTimer
    fake_qt_core.Qt = types.SimpleNamespace(
        TimerType=types.SimpleNamespace(PreciseTimer=precise)
    )
    fake_qt = types.ModuleType("Qt")
    fake_qt.QtCore = fake_qt_core
    monkeypatch.setitem(sys.modules, "Qt", fake_qt)
    monkeypatch.setitem(sys.modules, "Qt.QtCore", fake_qt_core)

    triggers = types.SimpleNamespace(add_handler=lambda name, cb: None)
    session = types.SimpleNamespace(
        ui=types.SimpleNamespace(is_gui=True),
        triggers=triggers,
    )
    loop = updateloop.UpdateLoop(session)
    loop.start_redraw_timer()

    assert ("setTimerType", precise) in calls
    assert not hasattr(loop._timer, "timerType")
