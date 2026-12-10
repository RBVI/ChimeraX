import ast
import importlib.util
import inspect
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


SRC_DIR = Path(__file__).parents[1] / "src"


def _load_source(name, relative_path):
    path = SRC_DIR / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hand_bindings_saved_and_restore_track_hand_flag(monkeypatch):
    mod = _load_source("seg_mouse_mode_hand_test", "ui/segmentation_mouse_mode.py")

    class FakeSteamVRCamera:
        pass

    class FakeOpenXRCamera:
        pass

    fake_vr = ModuleType("chimerax.vive.vr")
    fake_vr.SteamVRCamera = FakeSteamVRCamera
    fake_vr.vr_camera = lambda session: None
    fake_vr.vr_button = None

    fake_xr = ModuleType("chimerax.vive.xr")
    fake_xr.OpenXRCamera = FakeOpenXRCamera
    fake_xr.vr_camera = lambda session: None
    fake_xr.vr_button = None

    fake_vive = ModuleType("chimerax.vive")
    fake_vive.vr = fake_vr
    fake_vive.xr = fake_xr

    monkeypatch.setitem(sys.modules, "chimerax.vive", fake_vive)
    monkeypatch.setitem(sys.modules, "chimerax.vive.vr", fake_vr)
    monkeypatch.setitem(sys.modules, "chimerax.vive.xr", fake_xr)

    commands = []
    monkeypatch.setattr(mod, "run", lambda session, cmd: commands.append(cmd))

    # Hand bindings state must be independent of mouse bindings state.
    mod._have_saved_mouse_bindings = True
    mod._have_saved_hand_bindings = False
    assert mod.mouse_bindings_saved() is True
    assert mod.hand_bindings_saved() is False

    session = SimpleNamespace(
        main_view=SimpleNamespace(camera=FakeOpenXRCamera()),
        logger=SimpleNamespace(warning=lambda msg: None),
    )
    assert mod.save_hand_bindings(session, "right") is True
    assert mod.hand_bindings_saved() is True

    assert mod.restore_hand_bindings(session) is True
    assert mod.hand_bindings_saved() is False
    assert mod.mouse_bindings_saved() is True
    assert len(commands) == 6


def test_vr_press_and_release_emit_two_tuple_vr_move_events(monkeypatch):
    mod = _load_source("seg_mouse_mode_vr_test", "ui/segmentation_mouse_mode.py")

    events = []
    monkeypatch.setattr(mod, "activate_trigger", lambda trigger, data=None: events.append((trigger, data)))
    monkeypatch.setattr(mod.MouseMode, "mouse_up", lambda self, event: None)

    vr_event = SimpleNamespace()  # VR button events do not have shift_down()

    for cls, expected_value in (
        (mod.CreateSegmentation3DMouseMode, 1),
        (mod.EraseSegmentation3DMouseMode, 0),
    ):
        events.clear()
        mode = cls.__new__(cls)
        mode.vr_press(vr_event)
        mode.vr_release(vr_event)

        assert events[0] == (mod.Trigger.SegmentationStarted, expected_value)
        assert events[1][0] == mod.Trigger.SegmentationMouseModeVRMoveEvent
        motion, value = events[1][1]
        assert isinstance(motion, mod.Place)
        assert value == expected_value

        assert events[2][0] == mod.Trigger.SegmentationMouseModeVRMoveEvent
        motion, value = events[2][1]
        assert isinstance(motion, mod.Place)
        assert value == expected_value
        assert events[3] == (mod.Trigger.SegmentationEnded, expected_value)


def test_orthoplanes_panel_has_single_moved_marker_cb():
    source = (SRC_DIR / "ui/orthoplanes.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    panel_cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SegmentationVolumePanel"
    )
    moved_defs = [
        node
        for node in panel_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "moved_marker_cb"
    ]
    assert len(moved_defs) == 1

    # Verify the merged method behavior directly when Qt is available.
    pytest.importorskip("Qt")
    import importlib

    importlib.import_module("chimerax.segmentations.ui")

    spec = importlib.util.spec_from_file_location(
        "chimerax.segmentations.ui._orthoplanes_test",
        SRC_DIR / "ui/orthoplanes.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    calls = []
    plane_viewer = SimpleNamespace(
        color_changed=False,
        on_color_changed=lambda: calls.append("on_color_changed"),
        _redraw=lambda: calls.append("_redraw"),
    )
    panel = SimpleNamespace(
        _log_moved_marker=True,
        select_data_cb=lambda: calls.append("select_data_cb"),
        set_threshold_and_color_widgets=lambda: calls.append("set_threshold_and_color_widgets"),
        plane_viewer=plane_viewer,
    )
    mod.SegmentationVolumePanel.moved_marker_cb(panel, marker=None)
    assert panel._log_moved_marker is False
    assert plane_viewer.color_changed is True
    assert calls == [
        "select_data_cb",
        "set_threshold_and_color_widgets",
        "on_color_changed",
        "_redraw",
    ]


def test_segmentation_sphere_default_center_is_immutable():
    mod = _load_source("seg_sphere_test", "graphics/sphere.py")
    sig = inspect.signature(mod.SegmentationSphere.__init__)
    assert sig.parameters["center"].default == (0, 0, 0)
    assert isinstance(sig.parameters["center"].default, tuple)
