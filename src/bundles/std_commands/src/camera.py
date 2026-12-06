# vim: set expandtab shiftwidth=4 softtabstop=4:

# === UCSF ChimeraX Copyright ===
# Copyright 2022 Regents of the University of California. All rights reserved.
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

def camera(session, type=None, field_of_view=None,
           eye_separation=None, pixel_eye_separation=None, convergence=None,
           cube_pixels=1024):
    '''Change camera parameters.

    Parameters
    ----------
    type : string
        Controls type of projection, currently "mono", "360", "dome", "360tb" (stereoscopic top-bottom layout),
        "360sbs" (stereoscopic side-by-side layout), "stereo", "sbs" (side by side stereo), "tb" (top bottom stereo)
    field_of_view : float
        Horizontal field of view in degrees.
    eye_separation : float
        Distance between left/right eye cameras for stereo camera modes in scene distance units.
    pixel_eye_separation : float
        Physical distance between viewer eyes for stereo camera modes in screen pixels.
        This is needed for shutter glasses stereo so that an object very far away appears
        has left/right eye images separated by the viewer's physical eye spacing.
        Usually this need not be set and will be figured out from the pixels/inch reported
        by the display.  But for projectors the size of the displayed image is unknown and
        it is necessary to set this option to get comfortable stereoscopic viewing.
    cube_pixels : int
        Controls resolution of 360 and dome modes as the width of the cube map faces in
        pixels.  For best appearance this value should be about as large as the window size.
        Default is 1024.
    '''
    view = session.main_view
    has_arg = False
    if type is not None:
        has_arg = True
        # Without a window (nogui, offscreen) there is no OpenGL context to switch to stereo.
        gui = session.ui.is_gui
        if type == 'stereo' and not gui:
            from chimerax.core.errors import UserError
            raise UserError('Camera mode stereo requires a graphics window')
        context = view.render.opengl_context if view.render is not None else None
        context_stereo = getattr(context, 'stereo', False)
        if gui and type == 'stereo' and not hasattr(context, 'enable_stereo'):
            from chimerax.core.errors import UserError
            raise UserError('Sequential shutter-glasses stereo requires the OpenGL backend; '
                            'use camera sbs or camera tb with Vulkan.')
        if gui and hasattr(context, 'enable_stereo') and (type == 'stereo') != context_stereo:
            # Need to switch stereo mode of OpenGL context.
            if not session.ui.main_window.enable_stereo(type == 'stereo'):
                from chimerax.core.errors import UserError
                raise UserError('Could not switch graphics mode.  '
                                'Graphics driver did not create OpenGL context.')
            # Close side view since it must be restarted to use new OpenGL context
            for t in tuple(session.tools.list()):
                if t.tool_name == 'Side View':
                    t.delete()
                    session.logger.info('Restarting side view because stereo mode switched')
                    from chimerax.core.commands import run
                    run(session, 'ui tool show "Side View"')
        camera = None
        from chimerax import graphics
        if type == 'mono':
            camera = graphics.MonoCamera()
        elif type == 'ortho':
            w = view.camera.view_width(view.center_of_rotation)
            camera = graphics.OrthographicCamera(w)
        elif type == 'crosseye':
            camera_position, eye_separation, convergence, field_of_view = _default_crosseye_parameters(session)
            camera = graphics.SplitStereoCamera(swap_eyes = True, eye_separation_scene = eye_separation,
                                                convergence = convergence)
            camera.field_of_view = field_of_view
            view.camera.position = camera_position
        elif type == 'walleye':
            camera_position, eye_separation, convergence, field_of_view = _default_walleye_parameters(session)
            camera = graphics.SplitStereoCamera(eye_separation_scene = eye_separation, convergence = convergence)
            camera.field_of_view = field_of_view
            view.camera.position = camera_position
        elif type == '360':
            camera = graphics.Mono360Camera(cube_face_size = cube_pixels)
        elif type == 'dome':
            camera = graphics.DomeCamera(cube_face_size = cube_pixels)
        elif type == '360tb':
            camera = graphics.Stereo360Camera(cube_face_size = cube_pixels)
        elif type == '360sbs':
            camera = graphics.Stereo360Camera(layout = 'side-by-side', cube_face_size = cube_pixels)
        elif type == 'stereo':
            camera = graphics.StereoCamera()
            b = view.drawing_bounds()
            if b:
                camera.position = view.camera.position
                camera.set_focus_depth(b.center(), view.window_size[0])
        elif type == 'sbs':
            camera = graphics.SplitStereoCamera()
        elif type == 'tb':
            camera = graphics.SplitStereoCamera(layout = 'top-bottom')

        if camera is not None:
            camera.position = view.camera.position  # Preserve current camera position
            view.camera.delete()
            view.camera = camera

    cam = session.main_view.camera
    if field_of_view is not None:
        has_arg = True
        cam.field_of_view = field_of_view
        cam.redraw_needed = True
    if eye_separation is not None:
        has_arg = True
        cam.eye_separation_scene = eye_separation
        cam.redraw_needed = True
    if pixel_eye_separation is not None:
        if cam.name != 'stereo':
            from chimerax.core.errors import UserError
            raise UserError('camera pixelEyeSeparation option only applies to stereo camera mode.')
        has_arg = True
        cam.eye_separation_pixels = pixel_eye_separation
        cam.redraw_needed = True
        b = view.drawing_bounds()
        if b:
            cam.set_focus_depth(b.center(), view.window_size[0])
    if convergence is not None:
        has_arg = True
        cam.convergence = convergence
        cam.redraw_needed = True
        
    if not has_arg:
        lines = [
            'Camera parameters:',
            '    type: %s' % cam.name,
            '    position: %.5g %.5g %.5g' % tuple(cam.position.origin()),
            '    view direction: %.5g %.5g %.5g' % tuple(cam.view_direction())
            ]
        if hasattr(cam, 'field_of_view'):
            lines.append('    field of view: %.5g degrees' % cam.field_of_view)
        if hasattr(cam, 'field_width'):
            lines.append('    field width: %.5g' % cam.field_width)
        if hasattr(cam, 'eye_separation_scene'):
            lines.append('    eye separation in scene: %.5g' % cam.eye_separation_scene)
        if hasattr(cam, 'eye_separation_pixels'):
            lines.append('    eye separation in screen pixels: %.5g' % cam.eye_separation_pixels)
        if hasattr(cam, 'convergence'):
            lines.append('    convergence (degrees): %.5g' % cam.convergence)
        session.logger.info('\n'.join(lines))

        fields = ['%s camera' % cam.name]
        if hasattr(cam, 'field_of_view'):
            fields.append('%.5g degree field of view' % cam.field_of_view)
        session.logger.status(', '.join(fields))

def _default_crosseye_parameters(session):
    # Determine optimal parameters for showing full scene 3 cm wide, 30 cm in front of eyes that are 6 cm apart.
    # Screen is at 60 cm in front of eyes.
    view = session.main_view
    bounds = view.drawing_bounds()
    current_camera_position = view.camera.position
    if bounds is None:
        return current_camera_position, 50, 6, 6
    model_center, model_diameter = bounds.center(), 2*bounds.radius()
    camera_origin = model_center - view.camera.view_direction() * (10 * model_diameter)
    from chimerax.geometry import translation
    camera_position = translation(camera_origin - current_camera_position.origin()) * current_camera_position
    eye_separation = 2 * model_diameter
    field_of_view = 6	# degrees
    convergence = 6	# degrees
    return camera_position, eye_separation, convergence, field_of_view

def _default_walleye_parameters(session):
    # Determine optimal parameters for showing full scene 6 cm wide, 60 cm in front of eyes that are 6 cm apart.
    # Screen is at 30 cm in front of eyes.
    view = session.main_view
    bounds = view.drawing_bounds()
    current_camera_position = view.camera.position
    if bounds is None:
        return current_camera_position, 10, 3, 6
    model_center, model_diameter = bounds.center(), 2*bounds.radius()
    camera_origin = model_center - view.camera.view_direction() * (10 * model_diameter)
    from chimerax.geometry import translation
    camera_position = translation(camera_origin - current_camera_position.origin()) * current_camera_position
    eye_separation = model_diameter
    field_of_view = 6	# degrees
    convergence = 3	# degrees
    return camera_position, eye_separation, convergence, field_of_view

def register_command(logger):
    from chimerax.core.commands import CmdDesc, register, FloatArg, EnumOf, IntArg
    types = EnumOf(('mono', 'ortho', 'crosseye', 'walleye', '360', 'dome', '360tb', '360sbs', 'stereo', 'sbs', 'tb'))
    desc = CmdDesc(
        optional = [('type', types)],
        keyword = [('field_of_view', FloatArg),
                   ('eye_separation', FloatArg),
                   ('pixel_eye_separation', FloatArg),
                   ('convergence', FloatArg),
                   ('cube_pixels', IntArg)],
        synopsis='adjust camera parameters'
    )
    register('camera', desc, camera, logger=logger)
