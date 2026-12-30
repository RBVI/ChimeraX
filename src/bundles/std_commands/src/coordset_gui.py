# vim: set expandtab ts=4 sw=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2016 Regents of the University of California.
# All rights reserved.  This software provided pursuant to a
# license agreement containing restrictions on its disclosure,
# duplication and use.  For details see:
# https://www.rbvi.ucsf.edu/chimerax/docs/licensing.html
# This notice must be embedded in or attached to all copies,
# including partial copies, of the software or any revisions
# or derivations thereof.
# === UCSF ChimeraX Copyright ===

from chimerax.ui.widgets.slider import Slider
class CoordinateSetSlider(Slider):

    help = "help:user/commands/coordset.html#slider"

    def __init__(self, session, structure, pause_frames = 1, movie_framerate = 25,
                 steady_atoms = None, compute_ss = False):

        self.structure = structure

        title = 'Coordinate sets %s (%d)' % (structure.name, structure.num_coordsets)
        csids = structure.coordset_ids
        id_start, id_end = min(csids), max(csids)
        self.coordset_ids = set(csids)
        Slider.__init__(self, session, 'Model Series', 'Model', title, value_range = (id_start, id_end),
                        pause_frames = pause_frames, pause_when_recording = True,
                        movie_framerate = movie_framerate)

        from .coordset import CoordinateSetPlayer
        self._player = CoordinateSetPlayer(structure, id_start, id_end, istep = 1,
                                           pause_frames = pause_frames, loop = 1,
                                           compute_ss = compute_ss, steady_atoms = steady_atoms)
        self.set_slider(structure.active_coordset_id)

        self._changes_pending = session.change_tracker.changed
        self._coordset_change_handler = structure.triggers.add_handler('changes', self.coordset_change_cb)
        
        from chimerax.core.models import REMOVE_MODELS
        self._model_close_handler = session.triggers.add_handler(REMOVE_MODELS, self.models_closed_cb)

        if not hasattr(session, '_coord_set_sliders'):
            session._coord_set_sliders = set()
        session._coord_set_sliders.add(self)
        session.logger.status(
            "Use coordset-slider context menu to access plotting and other analysis features",
            color="forest green", blank_after=10)

    def change_value(self, i, playing = False):
        self._player.change_coordset(i)

    def valid_value(self, i):
        return i in self.coordset_ids

    def coordset_change_cb(self, name, change_info):
        # If coordset changed by command, update slider
        if self._changes_pending:
            # Ignore changes that were pending when the slider was created [#19448]
            self._changes_pending = False
            return
        s, changes = change_info
        if changes.num_deleted_coordsets() > 0 or len(changes.created_coordsets()) > 0:
            pf = self.pause_frames
            mfr = self.movie_framerate
            sa = self.steady_atoms
            css = self._player.compute_ss
            self.delete()
            if s.num_coordsets > 1:
                CoordinateSetSlider(s.session, s, pause_frames=pf, movie_framerate=mfr, steady_atoms=sa,
                    compute_ss=css)
            return
        if 'active_coordset changed' in changes.structure_reasons():
            self.set_slider(s.active_coordset_id)

    def fill_context_menu(self, menu, x, y):
        from chimerax.md_crds.gui import fill_context_menu
        fill_context_menu(menu, self.tool_window, self.structure)
        menu.addSeparator()
        super().fill_context_menu(menu, x, y)
        action = menu.addAction("Hold Selection Steady")
        action.triggered.connect(self._hold_steady_cb)

    def models_closed_cb(self, name, models):
      if self.structure in models:
        self.delete()

    # Override ToolInstance method
    def delete(self):
        self._coordset_change_handler.remove()
        self._coordset_change_handler = None

        self.session._coord_set_sliders.remove(self)

        t = self.session.triggers
        t.remove_handler(self._model_close_handler)
        self._model_close_handler = None

        super().delete()
        self.structure = None

    @classmethod
    def coordset_sliders(cls, session):
        from copy import copy
        return copy(getattr(session, '_coord_set_sliders', []))

    @classmethod
    def remove_coordset_sliders(cls, structures):
        if structures:
            sliders = cls.coordset_sliders(structures[0].session)
            for slider in sliders:
                if slider.structure in structures:
                    slider.delete()

    @property
    def steady_atoms(self):
        return self._player.steady_atoms

    @steady_atoms.setter
    def steady_atoms(self, atoms):
        self._player.steady_atoms = atoms

    SESSION_SAVE = True
    version = 1
    def take_snapshot(self, session, flags):
        from chimerax.md_crds.gui import get_session_info
        data = {
            'structure': self.structure,
            'pause_frames': self.pause_frames,
            'movie_framerate': self.movie_framerate,
            'steady_atoms': self.steady_atoms,
            'compute_ss': self._player.compute_ss,
            'analysis_info': get_session_info(self.tool_window),
            'version': self.version
        }
        return data

    @staticmethod
    def restore_snapshot(session, data):
        css = CoordinateSetSlider(session, data['structure'],
                                  pause_frames = data['pause_frames'],
                                  movie_framerate = data['movie_framerate'],
                                  steady_atoms = data['steady_atoms'],
                                  compute_ss = data['compute_ss'])
        if 'analysis_info' in data:
            from chimerax.md_crds.gui import restore_session_info
            restore_session_info(css.tool_window, data['analysis_info'])
        return css

    def _hold_steady_cb(self, *args):
       atoms = self.structure.atoms
       sel_atoms = atoms[atoms.selecteds == True]
       self.steady_atoms = sel_atoms

# -----------------------------------------------------------------------------
#
from chimerax.mouse_modes import MouseMode
class PlayCoordinatesMouseMode(MouseMode):

    name = 'play coordinates'
    icon_file = 'coordset.png'
    def __init__(self, session):
        MouseMode.__init__(self, session)
        self._wrap = False
        self._vr_full_range = 0.5	# Meters.  Motion to play full coordset.

    def mouse_drag(self, event):

        dx,dy = self.mouse_motion(event)
        w,h = self.session.main_view.window_size
        delta = (-dy/h) if abs(dy) >= abs(dx) else (dx/w)
        self._take_step(fraction = delta)
    
    def wheel(self, event):
        d = event.wheel_value()
        self._take_step(step = d)

    def _take_step(self, fraction = None, step = None):
        if fraction is None and step is None:
            return
        from chimerax.atomic import Structure
        mlist = [m for m in self.session.models.list(type = Structure)
                 if m.num_coordsets > 1 and m.visible]
        for m in mlist:
            ids = m.coordset_ids
            nc = len(ids)
            if fraction is not None:
                step = fraction * nc
            s = step + getattr(m, '_play_coordinates_accum_step', 0)
            from math import floor, ceil
            si = int(floor(s) if s >= 0 else ceil(s))
            if s != si:
                m._play_coordinates_accum_step = s-si  # Remember fractional step.
            if si != 0:
                id = m.active_coordset_id
                p = _sequence_position(id, ids)
                np = p + si
                if self._wrap:
                    np = np % nc
                elif np >= nc:
                    np = nc-1
                elif np < 0:
                    np = 0
                nid = ids[np]
                m.active_coordset_id = nid

    def vr_motion(self, event):
        # Virtual reality hand controller motion.
        f = event.room_vertical_motion / self._vr_full_range
        self._take_step(fraction = f)

    def vr_thumbstick(self, event):
        # Virtual reality hand controller thumbstick tilt.
        step = event.thumbstick_step()
        if step != 0:
            self._take_step(step = step)

# -----------------------------------------------------------------------------
#
def _sequence_position(value, seq):
    if isinstance(seq, (tuple, list)):
        return seq.index(value)
    else:
        from numpy import ndarray, where
        if isinstance(seq, ndarray) and seq.ndim == 1:
            return where(seq == value)[0][0]
    raise RuntimeError('_sequence_position() called with non-sequence %s' % str(type(seq)))
        
# -----------------------------------------------------------------------------
#
def register_mousemode(session):
    mm = session.ui.mouse_modes
    mm.add_mode(PlayCoordinatesMouseMode(session))
