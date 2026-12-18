# vim: set expandtab shiftwidth=4 softtabstop=4:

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

# -----------------------------------------------------------------------------
# Routines to setup OpenXR 3D screens such as Sony Spatial Reality,
# Acer SpatialLabs, or Samsung Odyssey 3D (via SteamVR vrto3d driver)
# to handle the coordinate systems for these displays
# and mouse events and keyboard input.
#
def setup_openxr_screen(openxr_system_name, openxr_camera):
    if openxr_system_name == 'SonySRD System':
        _sony_spatial_reality_setup(openxr_camera)
    elif openxr_system_name == 'SpatialLabs Display Driver':
        _acer_spatial_labs_setup(openxr_camera)
    elif 'vrto3d' in openxr_system_name.lower():
        _vrto3d_screen_setup(openxr_camera)

def _sony_spatial_reality_setup(openxr_camera):
    # Flatpanel Sony Spatial Reality display with eye tracking.
    #   15.6" screen, 34 x 19 cm, tilted at 45 degree angle, screen name "SR Display"
    #   27" screen, 58 x 33 cm, screen name "SR Display GB"
    screen = find_xr_screen(openxr_camera._session)
    if screen is None or screen.model() == 'SR Display GB':
        # 27" display
        # Unknown why it needs a scale factor of 9.  Determined by Utz Ermel.
        scale = 9
        w,h = 0.58*scale, 0.33*scale
    else:
        w,h = 0.34, 0.19	# Screen size meters

    from math import sqrt
    s2 = 1/sqrt(2)
    from numpy import array
    screen_center = array((0, s2*h/2, -s2*h/2))
    from chimerax.geometry import rotation
    screen_orientation = rotation((1,0,0), -45)	# View direction 45 degree down.
    # Center model behind screen for more comfortable viewing.
    model_center = screen_center + (h/4) * array((0, -s2, -s2))

    # Room size and center for view_all() positioning.
    c = openxr_camera
    c._initial_room_scene_size = h  # meters
    c._initial_room_center = screen_center

    # Make mouse zoom always perpendicular at screen center.
    # Sony rendered camera positions always are perpendicular
    # to screen but offset based on eye-tracking head position.
    # That leads to confusing skewed mouse zooming.
    c._desktop_view_point = screen_center

    # When leaving XR keep the same camera view point in the graphics window.
    c.keep_position = True

    # Set camera position and room to scene transform preserving
    # current camera view direction.
    v = c._session.main_view
    c.fit_view_to_room(room_width = w,
                       room_center = model_center,
                       room_center_distance = 0.40,
                       screen_orientation = screen_orientation,
                       scene_center = v.center_of_rotation,
                       scene_camera = v.camera)

    enable_xr_mouse_modes(c._session, openxr_window_captures_events = True)

def _acer_spatial_labs_setup(openxr_camera):
    # Flatpanel Acer SpatialLabs 27" display with eye tracking.
    w,h = 0.60, 0.34	# Screen size meters
    from numpy import array
    screen_center = array((0, 0, 0))
    from chimerax.geometry import identity
    screen_orientation = identity()
    model_center = screen_center + h/4 * array((0,0,-1))

    # Room size and center for view_all() positioning.
    c = openxr_camera
    c._initial_room_scene_size = 0.7*h  # meters
    c._initial_room_center = screen_center

    # Make mouse zoom always perpendicular at screen center.
    # Sony rendered camera positions always are perpendicular
    # to screen but offset based on eye-tracking head position.
    # That leads to confusing skewed mouse zooming.
    c._desktop_view_point = screen_center

    # When leaving XR keep the same camera view point in the graphics window.
    c.keep_position = True

    # Set camera position and room to scene transform preserving
    # current camera view direction.
    v = c._session.main_view
    c.fit_view_to_room(room_width = w,
                       room_center = model_center,
                       room_center_distance = 0.40,
                       screen_orientation = screen_orientation,
                       scene_center = v.center_of_rotation,
                       scene_camera = v.camera)

    enable_xr_mouse_modes(c._session)

def _vrto3d_screen_setup(openxr_camera):
    # SteamVR vrto3d driver used with autostereo 3D displays such as
    # Samsung Odyssey 3D (flat vertical panel with eye tracking).
    # vrto3d emulates a VR headset via SteamVR so that OpenXR apps
    # produce stereo output which vrto3d converts to SBS for the
    # display's lenticular lens and eye tracking.
    #
    # Unlike Sony/Acer which use native OpenXR screen drivers,
    # vrto3d goes through SteamVR which handles room positioning.
    # We only need to enable mouse modes here -- no fit_view_to_room().
    #
    # direct_pick: vrto3d per-eye render is portrait (e.g. 1920x2160)
    # while the screen is landscape. The standard coordinate mapping
    # through the graphics pane loses accuracy due to aspect ratio
    # mismatch. direct_pick maps backing window coordinates directly
    # to the XR render texture, bypassing the graphics pane.
    enable_xr_mouse_modes(openxr_camera._session,
                          openxr_window_captures_events = True,
                          direct_pick = True)

def _enable_xr_mouse_modes(session, screen_model_name = None,
                           openxr_window_captures_events = False,
                           direct_pick = False):
    '''
    Allow mouse modes to work with mouse on Acer, Sony, or Samsung 3D displays.
    These displays create a fullscreen window. This mouse mode support
    works by creating a backing full-screen Qt window which receives the
    mouse events.
    '''
    screen = find_xr_screen(session, screen_model_name)
    if screen is None:
        session.logger.warning('Could not enable mouse on OpenXR screen.')
        return False
    XRBackingWindow(session, screen, in_front = openxr_window_captures_events,
                    direct_pick = direct_pick)
    session.logger.info(f'Enabled mouse on OpenXR screen "{screen.model()}"')
    return True

# The XR3D toolshed bundle replaces the XR mouse mode handling to add 3D cursors
# using the enable_xr_mouse_modes hook.
enable_xr_mouse_modes = _enable_xr_mouse_modes
xr_screen_model_names = ['ASV27-2P', '1ASV27-2P', 'DS1_156', 'SR Display', 'SR Display GB',
                         'Odyssey G90XF', 'Odyssey G90XH']

def find_xr_screen(session, screen_model_name = None):
    model_names = [screen_model_name] if screen_model_name else xr_screen_model_names
    screens = session.ui.screens()
    for screen in screens:
        if screen.model() in model_names:
            return screen
    found_names = [screen.model() for screen in screens]
    msg = f'Could not find OpenXR screen, found screens {", ".join(found_names)} which do not match any OpenXR screen names understood by ChimeraX: {", ".join(model_names)}.'
    session.logger.warning(msg)
    return None

class XRBackingWindow:
    '''
    Backing window for OpenXR autostereo 3D displays such as Acer SpatialLabs
    and Sony Spatial Reality to capture mouse and keyboard events when
    mouse is on the 3D display.
    '''
    def __init__(self, session, screen, in_front = False, hover_text = True,
                 direct_pick = False):
        self._session = session
        self._screen = screen
        self._direct_pick = direct_pick

        # Create fullscreen backing Qt window on openxr screen.
        from Qt.QtWidgets import QWidget
        self._widget = w = QWidget()

        if in_front:
            self._make_transparent_in_front(w)

        w.move(screen.geometry().topLeft())
        w.showFullScreen()

        self._register_mouse_handlers()

        # Forward key press events
        w.keyPressEvent = session.ui.forward_keystroke

        # Remove backing window when openxr is turned off.
        session.triggers.add_handler('vr stopped', self._xr_quit)

        # Show text labels for atoms and residues when mouse pauses.
        if hover_text:
            session.triggers.add_handler('graphics update',
                                         self._check_for_mouse_hover)

    def _make_transparent_in_front(self, w):
        # On Sony Spatial Reality displays the full screen
        # window made by Sony OpenXR captures mouse events
        # so we instead put a transparent Qt window in front (July 2025).
        from Qt.QtCore import Qt
        w.setAttribute(Qt.WA_TranslucentBackground)
        w.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)

        # Unforunately the top level Qt translucent frameless window
        # also does not capture mouse events unless we add a frame
        # that has a tiny bit of opacity.
        from Qt.QtWidgets import QFrame, QVBoxLayout
        self._f = f = QFrame(w)
        f.setStyleSheet("background: rgba(2, 2, 2, 2);")

        # Make frame fill the entire parent window.
        layout = QVBoxLayout(w)
        w.setLayout(layout)
        layout.addWidget(f)

        # The following settings did not avoid the need to make
        # a child QFrame.
        #  w.setWindowFlags(Qt.FramelessWindowHint)
        #  w.setAttribute(Qt.WA_AlwaysStackOnTop)
        #  w.setAttribute(Qt.WA_TransparentForMouseEvents, False)
        #  w.setStyleSheet("background:transparent;")
        #  w.setStyleSheet("background:green;")

    def _register_mouse_handlers(self):
        w = self._widget
        w.mousePressEvent = self._mouse_down
        w.mouseMoveEvent = self._mouse_drag
        w.mouseReleaseEvent = self._mouse_up
        w.mouseDoubleClickEvent = self._mouse_double_click
        w.wheelEvent = self._wheel

    def _mouse_down(self, event):
        self._dispatch_mouse_event(event, "mouse_down")
    def _mouse_drag(self, event):
        self._dispatch_mouse_event(event, "mouse_drag")
    def _mouse_up(self, event):
        self._dispatch_mouse_event(event, "mouse_up")
    def _mouse_double_click(self, event):
        self._dispatch_mouse_event(event, "mouse_double_click")
    def _wheel(self, event):
        self._dispatch_wheel_event(event)

    def _dispatch_mouse_event(self, event, action):
        '''
        Convert a mouse event from 3D screen coordinates to
        graphics pane coordinates and dispatch it.
        '''
        p = event.position()
        if self._direct_pick:
            gx, gy = self._backing_to_render_coordinates(p.x(), p.y())
        else:
            gx, gy = self._backing_to_graphics_coordinates(p.x(), p.y())
        e = self._repositioned_event(event, gx, gy)
        mm = self._session.ui.mouse_modes
        mm._dispatch_mouse_event(e, action)

    def _dispatch_wheel_event(self, event):
        '''
        Convert a wheel event from 3D screen coordinates to
        graphics pane coordinates and dispatch it.
        '''
        p = event.position()
        gx, gy = self._backing_to_graphics_coordinates(p.x(), p.y())
        e = self._repositioned_event(event, gx, gy)
        mm = self._session.ui.mouse_modes
        mm._wheel_event(e)

    def _backing_to_graphics_coordinates(self, x, y):
        '''
        Convert backing window x,y pixel coordinates to main
        graphics window coordinates. Handle different aspect ratio
        of backing and graphics windows. Graphics window has cropped
        version of openxr window image.
        '''
        w3d = self._widget
        w, h = w3d.width(), w3d.height()
        gw, gh = self._session.main_view.window_size
        if w == 0 or h == 0 or gw == 0 or gh == 0:
            return x, y
        fx,fy = x/w, y/h
        af = w*gh/(h*gw)
        if af > 1:
            afx = 0.5 + af * (fx - 0.5)
            afy = fy
        else:
            afx = fx
            afy = 0.5 + (1/af) * (fy - 0.5)
        gx, gy = afx * gw, afy * gh
        return gx, gy

    def _backing_to_render_coordinates(self, x, y):
        '''
        Map backing window coordinates directly to the XR per-eye
        render texture, bypassing the graphics pane aspect ratio
        correction. This is needed for vrto3d where the per-eye render
        (e.g. 1920x2160 portrait) has a very different aspect ratio from
        the graphics pane (e.g. 1979x1163 landscape).

        We compute what graphics pane coordinates would make ray()
        sample the correct position in the render texture by inverting
        the texture coordinate mapping that ray() applies.
        '''
        w3d = self._widget
        w, h = w3d.width(), w3d.height()
        if w == 0 or h == 0:
            return x, y
        cam = self._session.main_view.camera
        td = getattr(cam, '_texture_drawing', None)
        if td is None or td.texture is None:
            return self._backing_to_graphics_coordinates(x, y)
        fx, fy = x / w, y / h
        tc = td.texture_coordinates
        (xmin, ymin), (xmax, ymax) = tc[0], tc[2]
        gw, gh = self._session.main_view.window_size
        if (xmax - xmin) == 0 or (ymax - ymin) == 0:
            return self._backing_to_graphics_coordinates(x, y)
        gx = (fx - xmin) / (xmax - xmin) * gw
        gy = (fy - ymin) / (ymax - ymin) * gh
        return gx, gy

    def _repositioned_event(self, event, x, y):
        from Qt.QtGui import QMouseEvent, QWheelEvent
        from Qt.QtCore import QPointF
        pos = QPointF(x, y)
        if isinstance(event, QMouseEvent):
            e = QMouseEvent(event.type(), pos, event.globalPosition(), event.button(), event.buttons(), event.modifiers(), event.device())
        elif isinstance(event, QWheelEvent):
            e = QWheelEvent(pos, event.globalPosition(), event.pixelDelta(), event.angleDelta(), event.buttons(), event.modifiers(), event.phase(), event.inverted(), device = event.device())
        else:
            raise RuntimeError(f'Event type is not mouse or wheel event {event}')
        return e

    def _check_for_mouse_hover(self, *args):
        if self._widget is None:
            return 'delete handler'
        from Qt.QtGui import QCursor
        cp = QCursor.pos()
        if self._session.ui.topLevelAt(cp) != self._widget:
            return

        bp = self._widget.mapFromGlobal(cp)
        x,y = self._backing_to_graphics_coordinates(bp.x(), bp.y())
        mm = self._session.ui.mouse_modes
        paused, unpaused = mm.mouse_paused((int(x),int(y)))
        if not paused and not unpaused:
            return

        if paused:
            pick, object, label_type = self._hover_pick(x, y)
            if pick is None:
                self._hide_hover_label()
            else:
                self._show_hover_label(pick, object, label_type)
        if unpaused:
            self._hide_hover_label()

    def _show_hover_label(self, pick, object, label_type):
        text = pick.description()
        from chimerax.label.label3d import label
        label(self._session, object, label_type,
              text = text, bg_color = (0,0,0,255))
        self._hover_label_object = object, label_type

    def _hide_hover_label(self):
        if hasattr(self, '_hover_label_object'):
            object, label_type = self._hover_label_object
            if object:
                from chimerax.label.label3d import label_delete
                label_delete(self._session, object, label_type)
                self._hover_label_object = None, None

    def _hover_pick(self, x, y):
        pick = self._session.main_view.picked_object(x, y)

        from chimerax.atomic import PickedAtom, PickedResidue, PickedBond
        from chimerax.core.objects import Objects
        if isinstance(pick, PickedAtom):
            from chimerax.atomic import Atoms
            object = Objects(atoms = Atoms([pick.atom]))
            label_type = 'atoms'
        elif isinstance(pick, PickedResidue):
            object = Objects(atoms = pick.residue.atoms)
            label_type = 'residues'
        elif isinstance(pick, PickedBond):
            from chimerax.atomic import Bonds
            object = Objects(bonds = Bonds([pick.bond]))
            label_type = 'bonds'
        else:
            pick = object = label_type = None
        return pick, object, label_type

    def _xr_quit(self, *args):
        self._hide_hover_label()
        # Delete the backing window
        self._widget.deleteLater()
        self._widget = None
        return 'delete handler'

def _openxr_window(window_name = None):
    if window_name is None:
        window_name = 'Preview window Composited'  # For Sony SR 16" display
    handles = _find_window_handles_by_title(window_name)
    if len(handles) == 1:
        from Qt.QtGui import QWindow
        w = QWindow.fromWinId(handles[0])
        return w
    return None

def _find_window_handles_by_title(window_name):
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    get_text_len = user32.GetWindowTextLengthW
    get_text_len.argtypes = [wintypes.HWND]
    get_text_len.restype = ctypes.c_int

    get_text = user32.GetWindowTextW
    get_text.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    get_text.restype = ctypes.c_int

    enum_windows = user32.EnumWindows
    enum_windows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    enum_windows.restype = wintypes.BOOL

    window_handles = []

    def callback(hwnd, _lparam):
        length = get_text_len(hwnd)
        if length > 0:
            buf = ctypes.create_unicode_buffer(length + 1)
            get_text(hwnd, buf, length + 1)
            if buf.value == window_name:
                window_handles.append(hwnd)
        elif window_name == "":
            window_handles.append(hwnd)
        return True

    enum_proc = WNDENUMPROC(callback)
    enum_windows(enum_proc, 0)
    return window_handles
