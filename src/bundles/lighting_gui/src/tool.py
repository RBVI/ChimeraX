# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2024 Regents of the University of California. All rights reserved.
# The ChimeraX application is provided pursuant to the ChimeraX license
# agreement, which covers academic and commercial uses. For more details, see
# <https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html>
#
# This particular file is part of the ChimeraX library. You can also
# redistribute and/or modify it under the terms of the GNU Lesser General
# Public License version 2.1 as published by the Free Software Foundation.
# For more details, see
# <https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html>
#
# THIS SOFTWARE IS PROVIDED "AS IS" WITHOUT WARRANTY OF ANY KIND, EITHER
# EXPRESSED OR IMPLIED, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
# OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. ADDITIONAL LIABILITY
# LIMITATIONS ARE DESCRIBED IN THE GNU LESSER GENERAL PUBLIC LICENSE
# VERSION 2.1
#
# This notice must be embedded in or attached to all copies, including partial
# copies, of the software or any revisions or derivations thereof.
# === UCSF ChimeraX Copyright ===

"""
Lighting GUI tool for ChimeraX.

Provides a graphical interface for adjusting lighting and material properties,
similar to Chimera's Viewing Tool lighting controls.
"""

import sys
from enum import StrEnum

import numpy as np
from Qt.QtCore import Qt
from Qt.QtGui import QWindow, QSurface
from Qt.QtWidgets import (
    QHBoxLayout,
    QWidget,
    QComboBox,
    QSlider,
    QFormLayout,
    QCheckBox,
    QGroupBox,
    QVBoxLayout,
    QDoubleSpinBox,
    QDialogButtonBox,
)

from chimerax.core.tools import ToolInstance
from chimerax.core.commands import run
from chimerax.ui import MainToolWindow
from chimerax.ui.widgets import ColorButton
from chimerax.geometry import Place
from chimerax.graphics import View, Drawing


# TODO: Move to graphics?
class LightingMode(StrEnum):
    Simple = "simple"
    Soft = "soft"
    Full = "full"
    Flat = "flat"
    Gentle = "gentle"


class SphereDrawing(Drawing):
    """A sphere for previewing lighting."""

    def __init__(self, facets: int = 8192):
        super().__init__("lighting_preview_sphere")
        from chimerax.surface import sphere_geometry2

        self.set_geometry(*sphere_geometry2(facets))
        self.color = (180, 180, 180, 255)  # Gray sphere


class LightArrowDrawing(Drawing):
    """An arrow showing light direction, positioned on sphere surface."""

    def __init__(self, name, color, sphere_radius=1.0):
        super().__init__(name)
        self.sphere_radius = sphere_radius
        self.arrow_length = 0.4
        self.arrow_radius = 0.04
        self.cone_radius = 0.08
        self.cone_height = 0.12
        self._direction = np.array([0, 0, -1], dtype=np.float32)
        self._create_arrow_geometry()
        self.color = color

    def _create_arrow_geometry(self):
        """Create arrow geometry (cylinder + cone)."""
        from chimerax.surface import cylinder_geometry, cone_geometry

        # Cylinder for shaft
        cyl_v, cyl_n, cyl_t = cylinder_geometry(
            radius=self.arrow_radius, height=self.arrow_length, nc=12, caps=True
        )
        # Shift cylinder so it starts at origin
        cyl_v[:, 2] += self.arrow_length / 2

        # Cone for head
        cone_v, cone_n, cone_t = cone_geometry(
            radius=self.cone_radius,
            height=self.cone_height,
            nc=12,
            caps=True,
            points_up=True,
        )
        # Position cone at end of cylinder
        cone_v[:, 2] += self.arrow_length + self.cone_height / 2

        # Combine geometries
        cone_t = cone_t + len(cyl_v)
        vertices = np.vstack([cyl_v, cone_v]).astype(np.float32)
        normals = np.vstack([cyl_n, cone_n]).astype(np.float32)
        triangles = np.vstack([cyl_t, cone_t]).astype(np.int32)

        self.set_geometry(vertices, normals, triangles)

        self.use_lighting = False

    @property
    def direction(self):
        return self._direction

    @direction.setter
    def direction(self, d):
        """Set arrow direction and update position on sphere."""
        d = np.asarray(d, dtype=np.float32)
        norm = np.linalg.norm(d)
        if norm > 0:
            d = d / norm
        self._direction = d
        self._update_position()

    def _update_position(self):
        """Position arrow on sphere surface pointing inward toward center."""
        d = self._direction
        # Light shines FROM direction d, so arrow should be at position
        # opposite to d (at -d * radius) and point TOWARD center (in direction +d)
        start_pos = -d * (self.sphere_radius + self.arrow_length + self.cone_height)

        # Create rotation to align arrow (which points +Z) with +d (toward center)
        target = d
        z_axis = np.array([0, 0, 1], dtype=np.float32)

        # Handle special case when target is close to z-axis
        if abs(np.dot(target, z_axis)) > 0.999:
            if target[2] > 0:
                rotation = Place()
            else:
                rotation = Place(axes=[[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        else:
            # Rotation axis is cross product
            axis = np.cross(z_axis, target)
            axis = axis / np.linalg.norm(axis)
            # Rotation angle
            angle = np.arccos(np.clip(np.dot(z_axis, target), -1, 1))
            from chimerax.geometry import rotation as make_rotation

            rotation = make_rotation(axis, np.degrees(angle))

        self.position = Place(origin=start_pos) * rotation


class LabeledSlider(QWidget):
    """A slider with an editable numeric value."""

    def __init__(self, min_val, max_val, default_val, decimals=2, parent=None):
        super().__init__(parent)
        self.decimals = decimals
        self.scale = 10**decimals

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(min_val * self.scale), int(max_val * self.scale))
        self.slider.setValue(int(default_val * self.scale))
        self.slider.valueChanged.connect(self._on_value_changed)

        self.value_entry = QDoubleSpinBox()
        self.value_entry.setDecimals(decimals)
        self.value_entry.setRange(min_val, max_val)
        self.value_entry.setSingleStep(1 / self.scale)
        self.value_entry.setValue(default_val)
        self.value_entry.setKeyboardTracking(False)
        self.value_entry.valueChanged.connect(self._on_entry_changed)
        self.value_entry.editingFinished.connect(self.slider.sliderReleased.emit)

        layout.addWidget(self.slider, 1)
        layout.addWidget(self.value_entry)

    def _on_value_changed(self, value):
        real_value = value / self.scale
        self.value_entry.blockSignals(True)
        self.value_entry.setValue(real_value)
        self.value_entry.blockSignals(False)

    def _on_entry_changed(self, value):
        self.slider.setValue(round(value * self.scale))

    def value(self):
        return self.slider.value() / self.scale

    def setValue(self, val):
        # Commands may set values outside the initial slider range.
        scaled = round(val * self.scale)
        self.slider.setRange(min(self.slider.minimum(), scaled),
                             max(self.slider.maximum(), scaled))
        self.value_entry.blockSignals(True)
        self.value_entry.setRange(min(self.value_entry.minimum(), val),
                                  max(self.value_entry.maximum(), val))
        self.value_entry.setValue(val)
        self.value_entry.blockSignals(False)
        self.slider.setValue(scaled)

    def valueChanged(self):
        """Return the valueChanged signal from the internal slider."""
        return self.slider.valueChanged

    def sliderReleased(self):
        """Return the sliderReleased signal from the internal slider."""
        return self.slider.sliderReleased


class LightingGUI(ToolInstance):
    """
    Lighting and Material GUI Tool.

    Provides controls for:
    - Lighting presets
    - Key/fill/ambient light intensities and colors
    - Material shininess (specular exponent and reflectivity)
    - Depth cueing (enabled, start, end, color)
    - Interactive lighting preview sphere
    """

    help = "help:user/tools/lighting.html"

    def __init__(self, session, tool_name="Lighting"):
        super().__init__(session, tool_name)
        self.tool_window = MainToolWindow(self)
        parent = self.tool_window.ui_area

        layout = QVBoxLayout(parent)
        main_layout = QHBoxLayout()
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        self._add_lighting_controls(form)
        self._add_material_controls(form)
        controls_layout.addLayout(form)
        controls_layout.addWidget(self._create_depth_cue_group())
        controls_layout.addStretch(1)
        self.preview_widget = LightingPreviewWidget(parent, session, self)
        main_layout.addWidget(controls)
        main_layout.addWidget(self.preview_widget.widget, 1)
        layout.addLayout(main_layout)

        buttons = QDialogButtonBox()
        defaults = buttons.addButton("Default lighting", QDialogButtonBox.ButtonRole.ResetRole)
        defaults.clicked.connect(self._on_restore_defaults)
        buttons.addButton(QDialogButtonBox.StandardButton.Close).clicked.connect(
            lambda: self.display(False))
        buttons.addButton(QDialogButtonBox.StandardButton.Help).clicked.connect(
            lambda: run(self.session, "help user/tools/lighting.html"))
        layout.addWidget(buttons)

        # Sync UI with current state
        self._sync_from_session()
        self._detect_preset()
        self._detect_material_preset()

        # Listen for lighting/material command changes
        from chimerax.core.core_triggers import LIGHTING_CHANGED
        self._lighting_handler = session.triggers.add_handler(
            LIGHTING_CHANGED, self._on_lighting_changed
        )

        self.tool_window.manage()

    def _add_lighting_controls(self, layout):
        """Create lighting controls."""

        # Preset dropdown
        self.preset_combo = QComboBox()
        self.preset_combo.setPlaceholderText("--")
        self.preset_combo.addItems([mode.value for mode in LightingMode])
        self.preset_combo.setCurrentIndex(-1)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        layout.addRow("Shadow preset:", self.preset_combo)

        # Key light intensity
        self.key_intensity = LabeledSlider(0, 1.5, 1.0, decimals=2)
        self.key_intensity.valueChanged().connect(self._on_key_intensity_changed)
        self.key_intensity.sliderReleased().connect(self._on_key_intensity_released)
        layout.addRow("Key intensity:", self.key_intensity)

        # Key light color
        self.key_color = ColorButton(max_size=(48, 24))
        self.key_color.color_changed.connect(self._on_key_color_changed)
        layout.addRow("Key color:", self.key_color)

        # Fill light intensity
        self.fill_intensity = LabeledSlider(0, 1.5, 0.5, decimals=2)
        self.fill_intensity.valueChanged().connect(self._on_fill_intensity_changed)
        self.fill_intensity.sliderReleased().connect(self._on_fill_intensity_released)
        layout.addRow("Fill intensity:", self.fill_intensity)

        # Fill light color
        self.fill_color = ColorButton(max_size=(48, 24))
        self.fill_color.color_changed.connect(self._on_fill_color_changed)
        layout.addRow("Fill color:", self.fill_color)

        # Ambient light intensity
        self.ambient_intensity = LabeledSlider(0, 2.0, 0.4, decimals=2)
        self.ambient_intensity.valueChanged().connect(
            self._on_ambient_intensity_changed
        )
        self.ambient_intensity.sliderReleased().connect(
            self._on_ambient_intensity_released
        )
        layout.addRow("Ambient intensity:", self.ambient_intensity)

        # Ambient light color
        self.ambient_color = ColorButton(max_size=(48, 24))
        self.ambient_color.color_changed.connect(self._on_ambient_color_changed)
        layout.addRow("Ambient color:", self.ambient_color)

        self.silhouette_enabled = QCheckBox()
        self.silhouette_enabled.stateChanged.connect(self._on_silhouette_enabled_changed)
        layout.addRow("Silhouettes:", self.silhouette_enabled)

    def _add_material_controls(self, layout):
        self.material_preset = QComboBox()
        self.material_preset.setPlaceholderText("--")
        self.material_preset.addItems(("default", "shiny", "dull", "chimera"))
        self.material_preset.setCurrentIndex(-1)
        self._material_preset_values = None
        self.material_preset.activated.connect(self._on_material_preset_changed)
        layout.addRow("Material preset:", self.material_preset)

        self._material_sliders = {}
        for attr, keyword, label, maximum, default in (
            ("specular_exponent", "exponent", "Sharpness:", 128, 30),
            ("specular_reflectivity", "specularReflectivity", "Specular reflectivity:", 2, 0.3),
            ("diffuse_reflectivity", "reflectivity", "Diffuse reflectivity:", 2, 0.8),
            ("ambient_reflectivity", "ambientReflectivity", "Ambient reflectivity:", 2, 0.8),
        ):
            slider = LabeledSlider(0, maximum, default)
            slider.valueChanged().connect(
                lambda value, a=attr, s=slider: self._on_material_changed(a, s.value()))
            slider.sliderReleased().connect(
                lambda k=keyword, s=slider: run(self.session, f"material {k} {s.value()}"))
            self._material_sliders[attr] = slider
            layout.addRow(label, slider)
        self.sharpness = self._material_sliders["specular_exponent"]
        self.reflectivity = self._material_sliders["specular_reflectivity"]

        self._material_checkboxes = {}
        for attr, keyword, label in (
            ("transparent_cast_shadows", "transparentCastShadows", "Transparent shadows:"),
            ("meshes_cast_shadows", "meshesCastShadows", "Mesh shadows:"),
        ):
            checkbox = QCheckBox()
            checkbox.toggled.connect(
                lambda checked, k=keyword: run(self.session, f"material {k} {str(checked).lower()}"))
            self._material_checkboxes[attr] = checkbox
            layout.addRow(label, checkbox)

    def _create_depth_cue_group(self):
        group = QGroupBox("Depth cue")
        layout = QFormLayout(group)

        self.depth_cue_enabled = QCheckBox()
        self.depth_cue_enabled.toggled.connect(self._on_depth_cue_enabled_changed)
        layout.addRow("Enabled:", self.depth_cue_enabled)

        self.depth_cue_start = LabeledSlider(0, 1, 0.5, decimals=2)
        self.depth_cue_start.valueChanged().connect(self._on_depth_cue_start_changed)
        self.depth_cue_start.sliderReleased().connect(self._on_depth_cue_start_released)
        layout.addRow("Start:", self.depth_cue_start)

        self.depth_cue_end = LabeledSlider(0, 1, 1.0, decimals=2)
        self.depth_cue_end.valueChanged().connect(self._on_depth_cue_end_changed)
        self.depth_cue_end.sliderReleased().connect(self._on_depth_cue_end_released)
        layout.addRow("End:", self.depth_cue_end)

        self.depth_cue_color = ColorButton(max_size=(48, 24))
        self.depth_cue_color.color_changed.connect(self._on_depth_cue_color_changed)
        layout.addRow("Color:", self.depth_cue_color)

        return group

    def _on_material_preset_changed(self, index):
        run(self.session, f"material {self.material_preset.itemText(index)}")
        self.material_preset.setCurrentIndex(index)
        self._material_preset_values = self._material_values()

    def _material_values(self):
        mat = self.session.main_view.material
        return tuple(getattr(mat, attr) for attr in
                     (*self._material_sliders, *self._material_checkboxes))

    def _lighting_values(self):
        lp = self.session.main_view.lighting
        return tuple(tuple(np.atleast_1d(getattr(lp, attr))) for attr in (
            "key_light_intensity", "fill_light_intensity", "ambient_light_intensity",
            "key_light_color", "fill_light_color", "ambient_light_color",
            "key_light_direction", "fill_light_direction", "shadows", "multishadow",
            "multishadow_depth_bias", "multishadow_map_size"))

    def _on_material_changed(self, attr, value):
        self.material_preset.setCurrentIndex(-1)
        self._material_preset_values = None
        setattr(self.session.main_view.material, attr, value)
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True
        self._sync_preview()

    def _on_lighting_changed(self, trigger_name, data):
        material_preset = None
        lighting_preset = None
        if isinstance(data, tuple) and len(data) == 2 and data[0] == "material":
            material_preset = data[1]
        elif isinstance(data, str):
            lighting_preset = data

        self.preset_combo.blockSignals(True)
        if lighting_preset is not None:
            idx = self.preset_combo.findText(
                "simple" if lighting_preset == "default" else lighting_preset
            )
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
        elif self._last_lighting_values != self._lighting_values():
            self.preset_combo.setCurrentIndex(-1)
        self.preset_combo.blockSignals(False)

        if material_preset is not None:
            self.material_preset.blockSignals(True)
            idx = self.material_preset.findText(material_preset)
            if idx >= 0:
                self.material_preset.setCurrentIndex(idx)
                self._material_preset_values = self._material_values()
            self.material_preset.blockSignals(False)

        self._sync_from_session()

    def _sync_from_session(self):
        """Sync UI controls with current session lighting/material state."""
        v = self.session.main_view
        lp = v.lighting
        mat = v.material

        # Block signals during sync
        self._block_signals(True)

        # Lighting
        self.key_intensity.setValue(lp.key_light_intensity)
        self.fill_intensity.setValue(lp.fill_light_intensity)
        self.ambient_intensity.setValue(lp.ambient_light_intensity)

        # Colors (0-255 for ColorButton)
        self.key_color.color = tuple(round(c * 255) for c in lp.key_light_color)
        self.fill_color.color = tuple(round(c * 255) for c in lp.fill_light_color)
        self.ambient_color.color = tuple(round(c * 255) for c in lp.ambient_light_color)

        for attr, slider in self._material_sliders.items():
            slider.setValue(getattr(mat, attr))
        for attr, checkbox in self._material_checkboxes.items():
            checkbox.setChecked(getattr(mat, attr))
        if self._material_preset_values != self._material_values():
            self.material_preset.setCurrentIndex(-1)
            self._material_preset_values = None
        self.silhouette_enabled.setChecked(v.silhouette.enabled)

        # Depth cue
        self.depth_cue_enabled.setChecked(lp.depth_cue)
        self.depth_cue_start.setValue(lp.depth_cue_start)
        self.depth_cue_end.setValue(lp.depth_cue_end)
        self.depth_cue_color.color = tuple(round(c * 255) for c in lp.depth_cue_color)

        self._last_lighting_values = self._lighting_values()

        self._block_signals(False)

        # Sync preview
        self._sync_preview()

    def _block_signals(self, block):
        """Block or unblock signals from all controls."""
        self.key_intensity.slider.blockSignals(block)
        self.fill_intensity.slider.blockSignals(block)
        self.ambient_intensity.slider.blockSignals(block)
        for slider in self._material_sliders.values():
            slider.slider.blockSignals(block)
        for checkbox in self._material_checkboxes.values():
            checkbox.blockSignals(block)
        self.silhouette_enabled.blockSignals(block)
        self.depth_cue_enabled.blockSignals(block)
        self.depth_cue_start.slider.blockSignals(block)
        self.depth_cue_end.slider.blockSignals(block)

    def _sync_preview(self):
        """Sync the preview sphere with main view lighting."""
        main_lp = self.session.main_view.lighting
        main_mat = self.session.main_view.material
        preview = self.preview_widget

        # Copy lighting parameters
        lp = preview.view.lighting
        lp.key_light_intensity = main_lp.key_light_intensity
        lp.key_light_direction = main_lp.key_light_direction
        lp.key_light_color = main_lp.key_light_color
        lp.fill_light_intensity = main_lp.fill_light_intensity
        lp.fill_light_direction = main_lp.fill_light_direction
        lp.fill_light_color = main_lp.fill_light_color
        lp.ambient_light_intensity = main_lp.ambient_light_intensity
        lp.ambient_light_color = main_lp.ambient_light_color

        # Copy material parameters
        mat = preview.view.material
        for attr in self._material_sliders:
            setattr(mat, attr, getattr(main_mat, attr))

        # Update arrow directions
        preview.update_arrow_directions()

        preview.view.update_lighting = True
        preview.render()

    def _clear_preset(self):
        """Deselect the preset combo to show '--' placeholder."""
        self.preset_combo.blockSignals(True)
        self.preset_combo.setCurrentIndex(-1)
        self.preset_combo.blockSignals(False)

    def _detect_preset(self):
        """Check if current lighting matches a known preset and select it."""
        lp = self.session.main_view.lighting

        def close(a, b, tol=0.01):
            return abs(a - b) < tol

        preset = None
        if (not lp.shadows and lp.multishadow == 0
                and close(lp.key_light_intensity, 1)
                and close(lp.fill_light_intensity, 0.5)
                and close(lp.ambient_light_intensity, 0.4)):
            preset = 'simple'
        elif (lp.shadows and lp.multishadow > 0
                and close(lp.key_light_intensity, 0.7)
                and close(lp.fill_light_intensity, 0.3)
                and close(lp.ambient_light_intensity, 0.8)):
            preset = 'full'
        elif (not lp.shadows and lp.multishadow > 0
                and close(lp.key_light_intensity, 0)
                and close(lp.fill_light_intensity, 0)
                and close(lp.ambient_light_intensity, 1.5)
                and close(lp.multishadow_depth_bias, 0.01)
                and lp.multishadow_map_size == 1024):
            preset = 'soft'
        elif (not lp.shadows and lp.multishadow > 0
                and close(lp.key_light_intensity, 0)
                and close(lp.fill_light_intensity, 0)
                and close(lp.ambient_light_intensity, 1.5)
                and close(lp.multishadow_depth_bias, 0.05)
                and lp.multishadow_map_size == 128):
            preset = 'gentle'
        elif (not lp.shadows and lp.multishadow == 0
                and close(lp.key_light_intensity, 0)
                and close(lp.fill_light_intensity, 0)
                and close(lp.ambient_light_intensity, 1.45)):
            preset = 'flat'

        if preset is not None:
            self.preset_combo.blockSignals(True)
            idx = self.preset_combo.findText(preset)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
            self.preset_combo.blockSignals(False)

    def _detect_material_preset(self):
        """Check if current material matches a known preset and select it."""
        mat = self.session.main_view.material

        def close(a, b, tol=0.01):
            return abs(a - b) < tol

        preset = None
        if (
            close(mat.diffuse_reflectivity, 0.8)
            and close(mat.ambient_reflectivity, 0.8)
            and not mat.transparent_cast_shadows
            and not mat.meshes_cast_shadows
        ):
            if close(mat.specular_reflectivity, 0.3) and close(mat.specular_exponent, 30):
                preset = "default"
            elif close(mat.specular_reflectivity, 1.0) and close(mat.specular_exponent, 30):
                preset = "shiny"
            elif close(mat.specular_reflectivity, 0.0) and close(mat.specular_exponent, 30):
                preset = "dull"
            elif close(mat.specular_reflectivity, 1.0) and close(mat.specular_exponent, 6):
                preset = "chimera"

        if preset is not None:
            self.material_preset.blockSignals(True)
            idx = self.material_preset.findText(preset)
            if idx >= 0:
                self.material_preset.setCurrentIndex(idx)
                self._material_preset_values = self._material_values()
            self.material_preset.blockSignals(False)

    def _on_preset_changed(self, preset):
        run(self.session, f"lighting {preset}")
        self._sync_from_session()

    def _on_restore_defaults(self):
        run(self.session, "lighting default")
        run(self.session, "material default")
        self._sync_from_session()
        self._detect_preset()
        self.material_preset.setCurrentText("default")
        self._material_preset_values = self._material_values()

    def _on_key_intensity_changed(self, value):
        self._clear_preset()
        intensity = value / self.key_intensity.scale
        self.session.main_view.lighting.key_light_intensity = intensity
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True
        self._sync_preview()

    def _on_key_intensity_released(self):
        run(self.session, f"lighting intensity {self.key_intensity.value()}")

    def _on_key_color_changed(self, color):
        run(self.session, f"lighting color #{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}")
        self._sync_preview()

    def _on_fill_intensity_changed(self, value):
        self._clear_preset()
        intensity = value / self.fill_intensity.scale
        self.session.main_view.lighting.fill_light_intensity = intensity
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True
        self._sync_preview()

    def _on_fill_intensity_released(self):
        run(self.session, f"lighting fillIntensity {self.fill_intensity.value()}")

    def _on_fill_color_changed(self, color):
        run(self.session, f"lighting fillColor #{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}")
        self._sync_preview()

    def _on_ambient_intensity_changed(self, value):
        self._clear_preset()
        intensity = value / self.ambient_intensity.scale
        self.session.main_view.lighting.ambient_light_intensity = intensity
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True
        self._sync_preview()

    def _on_ambient_intensity_released(self):
        run(self.session, f"lighting ambientIntensity {self.ambient_intensity.value()}")

    def _on_ambient_color_changed(self, color):
        run(self.session, f"lighting ambientColor #{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}")
        self._sync_preview()

    def _on_silhouette_enabled_changed(self, state):
        enabled = state == Qt.CheckState.Checked.value
        run(self.session, f"graphics silhouettes {str(enabled).lower()}")

    def _on_depth_cue_enabled_changed(self, checked):
        run(self.session, f"lighting depthCue {str(checked).lower()}")

    def _on_depth_cue_start_changed(self, value):
        self.session.main_view.lighting.depth_cue_start = (
            value / self.depth_cue_start.scale
        )
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True

    def _on_depth_cue_start_released(self):
        run(self.session, f"lighting depthCueStart {self.depth_cue_start.value()}")

    def _on_depth_cue_end_changed(self, value):
        self.session.main_view.lighting.depth_cue_end = value / self.depth_cue_end.scale
        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True

    def _on_depth_cue_end_released(self):
        run(self.session, f"lighting depthCueEnd {self.depth_cue_end.value()}")

    def _on_depth_cue_color_changed(self, color):
        run(
            self.session,
            f"lighting depthCueColor #{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}",
        )

    def delete(self):
        from chimerax.core.core_triggers import LIGHTING_CHANGED
        self.session.triggers.remove_handler(self._lighting_handler)
        self.preview_widget.close()
        super().delete()


class LightingPreviewWidget(QWindow):
    """OpenGL widget displaying a sphere with current lighting for preview."""

    # Colors for light arrows (RGBA 0-255)
    KEY_LIGHT_COLOR = (255, 200, 50, 255)  # Yellow/gold for key
    FILL_LIGHT_COLOR = (100, 150, 255, 255)  # Blue for fill

    def __init__(self, parent, session, lighting_gui):
        QWindow.__init__(self)
        self.session = session
        self.lighting_gui = lighting_gui
        self.widget = QWidget.createWindowContainer(self, parent)
        self.widget.setMinimumSize(360, 360)
        self.setSurfaceType(QSurface.SurfaceType.OpenGLSurface)

        # Create sphere drawing
        self.sphere = SphereDrawing()

        # Create light direction arrows
        self.key_arrow = LightArrowDrawing("key_light", self.KEY_LIGHT_COLOR)
        self.fill_arrow = LightArrowDrawing("fill_light", self.FILL_LIGHT_COLOR)

        # Add arrows as children of sphere
        self.sphere.add_drawing(self.key_arrow)
        self.sphere.add_drawing(self.fill_arrow)

        # Create view with sphere
        self.view = View(drawing=self.sphere, window_size=(360, 360))
        self.view.initialize_rendering(session.main_view.render.opengl_context)
        self.view.background_color = (40, 40, 40, 255)
        # Zoom out enough to show sphere (radius 1) plus arrows with comfortable margin
        self.view.camera.position = Place(origin=(0, 0, 6))

        # Initialize arrow directions
        self.update_arrow_directions()

        self.main_view = session.main_view

        # Mouse dragging state
        self._dragging = None  # 'key' or 'fill' or None
        self._last_pos = None

        # Enable multitouch on macOS
        if sys.platform == "darwin":
            from chimerax.core import _mac_util

            nsview_pointer = int(self.winId())
            _mac_util.enable_multitouch(nsview_pointer)

        # Show the window
        self.show()

        # Track whether we need to render
        self._needs_render = True

    def update_arrow_directions(self):
        """Update arrow positions from current lighting."""
        lp = self.session.main_view.lighting
        self.key_arrow.direction = lp.key_light_direction
        self.fill_arrow.direction = lp.fill_light_direction

    def close(self):
        self.sphere.delete()
        self.view.delete()
        QWindow.destroy(self)

    def exposeEvent(self, event):
        """Render when window is exposed."""
        if self.isExposed() and not self.session.update_loop.blocked():
            self._needs_render = False
            self._do_render()

    def resizeEvent(self, event):
        size = event.size()
        self.view.resize(size.width(), size.height())
        self._needs_render = True
        self.requestUpdate()

    def mousePressEvent(self, event):
        """Handle mouse press - check if clicking on an arrow."""
        if event.button() != Qt.MouseButton.LeftButton:
            return

        x, y = event.position().x(), event.position().y()
        pick = self._pick_arrow(x, y)
        if pick:
            self._dragging = pick
            self._last_pos = (x, y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        """Handle mouse drag to rotate light direction."""
        if self._dragging is None:
            # Check for hover
            x, y = event.position().x(), event.position().y()
            pick = self._pick_arrow(x, y)
            if pick:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            else:
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return

        x, y = event.position().x(), event.position().y()
        if self._last_pos is None:
            self._last_pos = (x, y)
            return

        # Calculate rotation from mouse movement
        dx = x - self._last_pos[0]
        dy = y - self._last_pos[1]
        self._last_pos = (x, y)

        if abs(dx) < 0.5 and abs(dy) < 0.5:
            return

        # Get current direction
        lp = self.session.main_view.lighting
        if self._dragging == "key":
            direction = np.array(lp.key_light_direction, dtype=np.float32)
        else:
            direction = np.array(lp.fill_light_direction, dtype=np.float32)

        # Rotate direction based on mouse movement
        # Use camera orientation to determine rotation axes
        cam_pos = self.view.camera.position
        right = cam_pos.axes()[0]  # Camera right vector
        up = cam_pos.axes()[1]  # Camera up vector

        # Sensitivity: degrees of rotation per pixel of mouse movement
        sensitivity = 0.5

        # Rotate around up axis for horizontal mouse movement
        # Rotate around right axis for vertical mouse movement
        from chimerax.geometry import rotation as make_rotation

        rot_h = make_rotation(up, dx * sensitivity)
        rot_v = make_rotation(right, dy * sensitivity)

        # Apply rotations
        direction = rot_h.transform_vector(direction)
        direction = rot_v.transform_vector(direction)
        direction = direction / np.linalg.norm(direction)

        # Clamp so arrow stays visible in the preview. The camera looks
        # down -Z, so light directions with Z near zero place the arrow
        # at the equator where it goes off the edge of the preview window.
        if direction[2] > -0.35:
            direction[2] = -0.35
            direction = direction / np.linalg.norm(direction)

        # Update lighting
        if self._dragging == "key":
            lp.key_light_direction = direction
        else:
            lp.fill_light_direction = direction

        self.session.main_view.update_lighting = True
        self.session.main_view.redraw_needed = True

        # Update arrows and sync GUI
        self.update_arrow_directions()
        self.view.update_lighting = True
        self.render()
        self.lighting_gui._sync_from_session()

    def mouseReleaseEvent(self, event):
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = None
            self._last_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _pick_arrow(self, x, y):
        """Check if position hits an arrow. Returns 'key', 'fill', or None."""
        # Convert to view coordinates
        width, height = self.view.window_size
        if width <= 0 or height <= 0:
            return None

        # Get ray from camera through pixel
        camera = self.view.camera
        # Normalized device coordinates
        nx = (2 * x / width) - 1
        ny = 1 - (2 * y / height)

        # Ray origin and direction in world space
        cam_pos = camera.position
        origin = cam_pos.origin()

        # For perspective camera, ray goes through pixel
        # Field of view calculation
        fov = camera.field_of_view
        aspect = width / height
        tan_fov = np.tan(np.radians(fov / 2))

        # Direction in camera space
        dir_cam = np.array([nx * tan_fov * aspect, ny * tan_fov, -1], dtype=np.float32)
        dir_cam = dir_cam / np.linalg.norm(dir_cam)

        # Transform to world space
        direction = cam_pos.transform_vector(dir_cam)

        # Check intersection with arrows (simplified - check distance to arrow axis)
        for arrow, name in [(self.key_arrow, "key"), (self.fill_arrow, "fill")]:
            # Arrow center position (arrow is positioned outside sphere pointing in)
            arrow_center = -arrow.direction * (
                arrow.sphere_radius + arrow.arrow_length / 2
            )
            # Simple distance check (approximate)
            to_arrow = arrow_center - origin
            t = np.dot(to_arrow, direction)
            if t > 0:
                closest = origin + t * direction
                dist = np.linalg.norm(closest - arrow_center)
                if dist < 0.25:  # Hit threshold
                    return name

        return None

    def render(self):
        """Request a render of the preview."""
        self._needs_render = True
        self.requestUpdate()

    def event(self, event):
        """Handle update request events."""
        from Qt.QtCore import QEvent

        if event.type() == QEvent.Type.UpdateRequest and self._needs_render:
            self._needs_render = False
            if self.isExposed():
                self._do_render()
            return True
        return super().event(event)

    def _do_render(self):
        """Actually render the preview."""
        ww, wh = self.main_view.window_size
        width, height = self.view.window_size
        if ww <= 0 or wh <= 0 or width <= 0 or height <= 0:
            return
        if self.view is None or self.view.render is None:
            return

        mvwin = self.view.render.use_shared_context(self)
        try:
            self.view.draw()
        except Exception:
            pass
        finally:
            self.main_view.render.use_shared_context(mvwin)
        self.view.render.done_current()
