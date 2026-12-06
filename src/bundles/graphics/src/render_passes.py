"""
Concrete render pass implementations for the ChimeraX render graph.

Each pass wraps existing rendering code verbatim.  The pass objects are
thin orchestrators; the actual draw calls live in drawing.py free
functions and renderer subsystem classes (Shadow, Multishadow, etc.).
"""

from .render_graph import RenderPass


# ---------------------------------------------------------------------------
#  Shared utilities
# ---------------------------------------------------------------------------


def _shadow_bounds(drawings):
    """Bounding box of shadow-casting drawings."""
    sdrawings = [d for d in drawings if d.casts_shadows]
    from chimerax.geometry import bounds

    b = bounds.union_bounds(
        d.bounds() for d in sdrawings if not getattr(d, "skip_bounds", False)
    )
    if b is None:
        return None, 0, sdrawings
    return b.center(), b.radius(), sdrawings


def _shadow_projection(radius):
    """Orthographic projection matrix for shadow rendering."""
    from numpy import array, float64

    rinv = 1.0 / radius
    return array(
        ((rinv, 0, 0, 0), (0, rinv, 0, 0), (0, 0, -rinv, 0), (0, 0, -1, 1)), float64
    )


# ---------------------------------------------------------------------------
#  Pre-view passes (run once per frame)
# ---------------------------------------------------------------------------


class ShadowMapPass(RenderPass):
    """Compute single-shadow and multishadow depth maps."""

    name = "shadow_maps"
    _multishadow_params = None

    def enabled(self, ctx):
        lp = ctx.renderer.lighting
        return lp.shadows or lp.multishadow > 0

    def execute(self, ctx):
        r = ctx.renderer
        mp = r.material

        shadow_drawings = list(ctx.opaque_drawings)
        if mp.transparent_cast_shadows:
            shadow_drawings += ctx.transparent_drawings
        if not mp.meshes_cast_shadows:
            shadow_drawings = [d for d in shadow_drawings if d.display_style != d.Mesh]

        center, radius, sdrawings = _shadow_bounds(shadow_drawings)
        if center is None or radius == 0:
            r.enable_shader_shadows(False)
            r.enable_shader_multishadows(False)
            return

        proj = _shadow_projection(radius)

        self._render_single_shadow(ctx, r, sdrawings, center, radius, proj)
        r.enable_shader_shadows(ctx.shadow_enabled)

        self._render_multishadow(ctx, r, sdrawings, center, radius, proj)
        r.enable_shader_multishadows(ctx.multishadow_enabled)

    # -- Single directional shadow -------------------------------------------

    def _render_single_shadow(self, ctx, r, sdrawings, center, radius, proj):
        lp = r.lighting
        if not lp.shadows:
            return

        size = lp.shadow_map_size
        tex = self._ensure_texture(r, ctx.resources, "shadow_depth", size)

        if r.recording_opengl:
            light_dir = (
                lambda c=ctx.camera,
                kl=lp.key_light_direction: c.position.transform_vector(kl)
            )
        else:
            light_dir = ctx.camera.position.transform_vector(lp.key_light_direction)
        lvinv, stf = r.shadow.compute_shadow_transforms(
            light_dir, center, radius, lp.shadow_depth_bias
        )
        r.shadow.set_scene_transform(stf, tex)

        from .renderer import PassDescriptor

        r.begin_pass(
            PassDescriptor(
                depth_texture=tex,
                depth_only=True,
                clear_depth=1.0,
                viewport=(0, 0, size, size),
            )
        )
        r.set_projection_matrix(proj)
        r.set_view_matrix(lvinv)

        from .drawing import draw_depth

        draw_depth(r, sdrawings, opaque_only=not r.material.transparent_cast_shadows)
        r.end_pass()

        ctx.shadow_enabled = True

    # -- Multi-directional ambient occlusion shadow --------------------------

    def _render_multishadow(self, ctx, r, sdrawings, center, radius, proj):
        lp = r.lighting
        if lp.multishadow == 0:
            return

        ms = r.multishadow
        mat = r.material

        # Parameter-change detection.
        params = (
            lp.multishadow,
            lp.multishadow_map_size,
            lp.multishadow_depth_bias,
            mat.transparent_cast_shadows,
            mat.meshes_cast_shadows,
        )
        if params != self._multishadow_params:
            ms.multishadow_update_needed = True
        if ms.multishadow_update_needed:
            ms.reset_transforms()
            ms.multishadow_update_needed = False

        directions = ms.multishadow_directions(lp.multishadow)
        if ms.transforms_valid(len(directions)):
            ctx.multishadow_enabled = True
            return

        size = lp.multishadow_map_size
        tex = self._ensure_texture(r, ctx.resources, "multishadow_depth", size)

        from .renderer import PassDescriptor

        r.begin_pass(
            PassDescriptor(
                depth_texture=tex,
                depth_only=True,
                clear_depth=1.0,
                viewport=(0, 0, size, size),
            )
        )

        from .drawing import draw_depth
        from math import ceil, sqrt

        nl = min(len(directions), ms.max_multishadows())
        d = int(ceil(sqrt(nl)))
        tile = size // d
        bias = lp.multishadow_depth_bias
        transforms = []

        for l in range(nl):
            x, y = (l % d), (l // d)
            r.set_viewport(x * tile, y * tile, tile, tile)
            lvinv, stf = ms.compute_multishadow_transforms(
                directions[l],
                center,
                radius,
                bias,
                x * tile,
                y * tile,
                tile,
                tile,
                size,
            )
            r.set_projection_matrix(proj)
            r.set_view_matrix(lvinv)
            transforms.append(stf)
            draw_depth(r, sdrawings, opaque_only=not mat.transparent_cast_shadows)

        r.end_pass()

        ms.set_scene_transforms(transforms, 2 * radius, tex)
        self._multishadow_params = params
        ctx.multishadow_enabled = True

    # -- Resource helpers ----------------------------------------------------

    @staticmethod
    def _ensure_texture(r, resources, name, size):
        """Get or create a depth texture via the resource pool."""
        if resources.needs_resize(name, size, size):
            old = resources.remove(name)
            r.destroy_depth_texture(old)
            tex = r.create_depth_texture(size, size)
            resources.put(name, tex, width=size, height=size)
        return resources.get(name)


# ---------------------------------------------------------------------------
#  Per-view passes (run once per camera view)
# ---------------------------------------------------------------------------


class OffscreenStartPass(RenderPass):
    """Push offscreen framebuffer for 16-bit color / outline compositing."""

    name = "offscreen_start"

    def enabled(self, ctx):
        return ctx.offscreen is not None

    def execute(self, ctx):
        if ctx.view_num == 0 and getattr(ctx, "offscreen_started", False):
            return
        ctx.offscreen.start(ctx.renderer)


class SilhouetteStartPass(RenderPass):
    """Push silhouette framebuffer for depth-based edge capture."""

    name = "silhouette_start"

    def enabled(self, ctx):
        sil = ctx.silhouette
        return sil is not None and sil.enabled

    def execute(self, ctx):
        ctx.silhouette.start_silhouette_drawing(ctx.renderer)


class BackgroundPass(RenderPass):
    """Clear color and depth buffers with the background."""

    name = "background"

    def execute(self, ctx):
        ctx.camera.draw_background(ctx.view_num, ctx.renderer)


class ViewSetupPass(RenderPass):
    """Set projection, view matrix, and shadow view transforms."""

    name = "view_setup"

    def execute(self, ctx):
        r = ctx.renderer
        view = ctx.view
        camera = ctx.camera
        vnum = ctx.view_num

        view._update_projection(camera, vnum)

        if r.recording_opengl:
            from . import gllist

            cp = gllist.ViewMatrixFunc(view, vnum)
        else:
            cp = camera.get_position(vnum)

        ctx.camera_position = cp
        view._view_matrix = vm = cp.inverse(is_orthonormal=True)
        r.set_view_matrix(vm)

        if ctx.shadow_enabled:
            r.shadow.set_shadow_view(cp)
        if ctx.multishadow_enabled:
            r.multishadow.set_multishadow_view(cp)

        view._start_timing()


class DepthPrepass(RenderPass):
    """Early depth pass to avoid lighting on hidden geometry."""

    name = "depth_prepass"

    def enabled(self, ctx):
        return ctx.multishadow_enabled and len(ctx.opaque_drawings) > 0

    def execute(self, ctx):
        from .drawing import draw_depth

        draw_depth(ctx.renderer, ctx.opaque_drawings)
        ctx.renderer.allow_equal_depth(True)


class OpaquePass(RenderPass):
    """Render opaque geometry with full lighting and shadows."""

    name = "opaque"

    def enabled(self, ctx):
        return len(ctx.opaque_drawings) > 0

    def execute(self, ctx):
        r = ctx.renderer
        from .drawing import draw_opaque

        draw_opaque(r, ctx.opaque_drawings)



class OutlineMaskPass(RenderPass):
    """Copy depth to the outline mask framebuffer for selection outlines."""

    name = "outline_mask"

    def enabled(self, ctx):
        return len(ctx.highlight_drawings) > 0

    def execute(self, ctx):
        ctx.renderer.outline.set_outline_mask()


class SilhouetteDrawPass(RenderPass):
    """Draw silhouette edges behind transparent surfaces."""

    name = "silhouette_draw"

    def enabled(self, ctx):
        sil = ctx.silhouette
        return sil is not None and sil.enabled and len(ctx.transparent_drawings) > 0

    def execute(self, ctx):
        ctx.silhouette.draw_silhouette(ctx.renderer)


def _is_volume(d):
    """A volume image drawing (full 3D raycast or plane-based)."""
    return hasattr(d, 'draw_volume_raycast') or \
        getattr(d, '_draw_planes', None) is not None


def _pt_volume_drawing(ctx):
    """The VolumeRaycastDrawing the path tracer renders as a participating
    medium, or None.

    Scans both the opaque and transparent lists (a volume image lands in
    whichever matches its color mode). The flat list contains both the Image3d
    container AND its child drawings. The actual raycast drawing only exists in
    ``projectionMode rays``; it is reachable as the container's
    ``_volume_raycast_drawing`` and is the only class with BOTH
    ``set_shader_options`` and ``_update_coloring`` (the container has the
    former via the base Drawing but not the latter; plane drawings have the
    latter but not the former)."""
    for d in list(ctx.transparent_drawings) + list(ctx.opaque_drawings):
        # Image3d container -> its rays-mode raycast child (None otherwise).
        vrd = getattr(d, '_volume_raycast_drawing', None)
        if vrd is not None:
            return vrd
        # Or the VolumeRaycastDrawing itself, if it appears directly.
        if (hasattr(d, 'set_shader_options')
                and hasattr(d, '_update_coloring')
                and hasattr(d, 'colormap_range')):
            return d
    return None


class TransparentPass(RenderPass):
    """Render transparent geometry with OIT when available."""

    name = "transparent"

    def enabled(self, ctx):
        return len(ctx.transparent_drawings) > 0

    def execute(self, ctx):
        from .drawing import draw_transparent

        r = ctx.renderer
        drawings = ctx.transparent_drawings

        # When the path tracer rendered a volume this frame as a participating
        # medium, skip its rasterized draw so it isn't composited a second
        # time over the path-traced image.
        handled = getattr(r, '_pt_handled_volume_id', None)
        r._pt_handled_volume_id = None
        if handled:
            drawings = [d for d in drawings if id(d) not in handled]
            if not drawings:
                return

        # Use OIT if the renderer supports and enables it.  Volume raycasting
        # drawings use VK_BLEND_OP_MAX which is incompatible with
        # WBOIT, so they go through the standard transparency path.
        use_oit = (hasattr(r, 'begin_oit_pass') and
                   getattr(r, 'order_independent_transparency', True))
        if use_oit:
            from .drawing import _draw_multiple, Drawing

            oit_drawings = [d for d in drawings if not _is_volume(d)]
            vol_drawings = [d for d in drawings if _is_volume(d)]

            if oit_drawings:
                r.begin_oit_pass()
                _draw_multiple(oit_drawings, r, Drawing.TRANSPARENT_DRAW_PASS)
                r.end_oit_pass()

            if vol_drawings:
                draw_transparent(r, vol_drawings)
        else:
            draw_transparent(r, drawings)


class DepthResetPass(RenderPass):
    """Finish geometry timing and restore strict depth test."""

    name = "depth_reset"

    def execute(self, ctx):
        ctx.view._finish_timing()
        if ctx.multishadow_enabled:
            ctx.renderer.allow_equal_depth(False)


class SilhouetteFinishPass(RenderPass):
    """Composite silhouette edges into the scene."""

    name = "silhouette_finish"

    def enabled(self, ctx):
        sil = ctx.silhouette
        return sil is not None and sil.enabled

    def execute(self, ctx):
        ctx.silhouette.finish_silhouette_drawing(ctx.renderer)


class HighlightOutlinePass(RenderPass):
    """Draw selection highlight outlines."""

    name = "highlight_outline"

    def enabled(self, ctx):
        # Outline rendering needs renderer support (OpenGL's mask
        # framebuffer technique). The Vulkan renderer carries a stub
        # outline object without these methods; running the pass there
        # raised AttributeError on the first selection, aborting the frame.
        outline = getattr(ctx.renderer, "outline", None)
        return (len(ctx.highlight_drawings) > 0
                and hasattr(outline, "start_rendering_outline"))

    def execute(self, ctx):
        from .drawing import draw_highlight_outline

        view = ctx.view
        draw_highlight_outline(
            ctx.renderer,
            ctx.highlight_drawings,
            color=view._highlight_color,
            pixel_width=view._highlight_width,
        )


class OnTopPass(RenderPass):
    """Render always-on-top geometry (labels, arrows, etc.)."""

    name = "on_top"

    def enabled(self, ctx):
        return len(ctx.on_top_drawings) > 0

    def execute(self, ctx):
        from .drawing import draw_on_top

        draw_on_top(ctx.renderer, ctx.on_top_drawings)


class RTAOPass(RenderPass):
    """Ray-Traced Ambient Occlusion.

    Builds a Metal acceleration structure from all visible atom spheres,
    then dispatches a compute kernel that casts short AO rays from each
    visible surface point.  Produces true 3D occlusion — no faceting,
    no screen-space artifacts, correct burial darkening.
    """

    name = "rtao"
    _frame_counter = 0
    _accum_count = 0
    _last_atom_count = 0
    _last_sphere_data = None
    _last_view_matrix = None
    _last_proj_matrix = None
    _ping = 0  # ping-pong index: 0 or 1

    def _view_state(self, view_num):
        states = getattr(self, "_view_states", None)
        if states is None:
            states = {}
            self._view_states = states
        st = states.get(view_num)
        if st is None:
            st = {
                "accum_count": 0,
                "ping": 0,
                "last_view": None,
                "last_proj": None,
            }
            states[view_num] = st
        return st

    def _reset_all_views(self):
        self._accum_count = 0
        for st in getattr(self, "_view_states", {}).values():
            st["accum_count"] = 0

    def enabled(self, ctx):
        r = ctx.renderer
        return (
            hasattr(r, "supports_ray_tracing")
            and r.supports_ray_tracing()
            and getattr(r.lighting, "rtao", 0) > 0
        )

    def execute(self, ctx):
        import numpy as np

        r = ctx.renderer
        lp = r.lighting
        vnum = int(getattr(ctx, "view_num", 0))
        num_views = int(ctx.camera.number_of_views()) if hasattr(ctx, "camera") and ctx.camera is not None else 1
        vp = getattr(r, "current_viewport", None)
        rw, rh = r.render_size()
        sub_viewport = (
            vp is not None and num_views > 1 and (int(vp[2]) != rw or int(vp[3]) != rh)
        )
        if sub_viewport:
            w, h = int(vp[2]), int(vp[3])
        else:
            w, h = rw, rh
        if w <= 0 or h <= 0:
            return

        sphere_data = self._collect_spheres(ctx)
        if sphere_data is None or len(sphere_data) == 0:
            return

        # Rebuild when the geometry *content* changes, not just the count,
        # or if another RT pass (e.g. PathTracePass) replaced the shared AS.
        if (len(sphere_data) != self._last_atom_count
                or self._last_sphere_data is None
                or not np.array_equal(sphere_data, self._last_sphere_data)
                or getattr(r, "_rt_accel_owner", "rtao") != "rtao"):
            r.build_sphere_acceleration_structure(sphere_data)
            r._rt_accel_owner = "rtao"
            self._last_atom_count = len(sphere_data)
            self._last_sphere_data = np.array(sphere_data, copy=True)
            self._reset_all_views()

        st = self._view_state(vnum)
        suffix = "" if vnum == 0 else f"_v{vnum}"
        res = ctx.resources
        ao_name = f"rtao_ao{suffix}"
        if res.needs_resize(ao_name, w, h):
            r.destroy_texture(res.remove(ao_name))
            res.put(ao_name, r.create_color_texture(w, h), width=w, height=h)
            st["accum_count"] = 0
        ao_tex = res.get(ao_name)

        accum0_name = f"rtao_accum_0{suffix}"
        accum1_name = f"rtao_accum_1{suffix}"
        for name in (accum0_name, accum1_name):
            if res.needs_resize(name, w, h):
                r.destroy_texture(res.remove(name))
                res.put(name, r.create_r32f_texture(w, h), width=w, height=h)
                st["accum_count"] = 0
        prev_tex = res.get(accum0_name if st["ping"] == 0 else accum1_name)
        accum_tex = res.get(accum1_name if st["ping"] == 0 else accum0_name)

        pm = r.current_projection_matrix
        cp = ctx.camera_position  # camera position = inverse view matrix
        if pm is None or cp is None:
            return
        inv_proj = np.linalg.inv(np.asarray(pm, dtype=np.float32))
        inv_view = np.asarray(cp.opengl_matrix(), dtype=np.float32)

        # Reset this view's accumulation when its camera or projection changes.
        if (
            st["last_view"] is None
            or not np.allclose(inv_view, st["last_view"], atol=1e-6)
            or not np.allclose(inv_proj, st["last_proj"], atol=1e-6)
        ):
            st["accum_count"] = 0
        st["last_view"] = inv_view.copy()
        st["last_proj"] = inv_proj.copy()

        num_rays = int(getattr(lp, "rtao", 8))
        ao_radius = getattr(lp, "rtao_radius", 5.0)
        intensity = getattr(lp, "rtao_intensity", 1.5)
        self._frame_counter += 1
        st["accum_count"] += 1
        if vnum == 0:
            self._accum_count = st["accum_count"]
            self._ping = st["ping"]
            self._last_view_matrix = st["last_view"]
            self._last_proj_matrix = st["last_proj"]

        r._ensure_rtao_pipeline()

        try:
            r.dispatch_rtao(
                ao_tex,
                prev_tex,
                accum_tex,
                inv_proj,
                inv_view,
                ao_radius=ao_radius,
                intensity=intensity,
                num_rays=num_rays,
                frame=self._frame_counter,
                accum_count=st["accum_count"],
                texture_size=(w, h),
            )
        except TypeError:
            r.dispatch_rtao(
                ao_tex,
                prev_tex,
                accum_tex,
                inv_proj,
                inv_view,
                ao_radius=ao_radius,
                intensity=intensity,
                num_rays=num_rays,
                frame=self._frame_counter,
                accum_count=st["accum_count"],
            )
        st["ping"] = 1 - st["ping"]
        if vnum == 0:
            self._ping = st["ping"]

        # Depth-aware 5x5 cross-bilateral spatial blur when full-view scene
        # depth is available (matches the Metal backend's denoised RTAO).
        blur_tex = None
        depth_tex = (
            r.get_scene_depth_texture()
            if (
                not sub_viewport
                and hasattr(r, "get_scene_depth_texture")
                and hasattr(r, "draw_rtao_blur")
            )
            else None
        )
        if depth_tex is not None:
            blur_name = f"rtao_blurred{suffix}"
            if res.needs_resize(blur_name, w, h):
                r.destroy_texture(res.remove(blur_name))
                res.put(blur_name, r.create_color_texture(w, h), width=w, height=h)
            blur_tex = res.get(blur_name)

            blur_uniforms = np.zeros(4, dtype=np.float32)
            blur_uniforms[0] = 1.0 / w
            blur_uniforms[1] = 1.0 / h
            blur_uniforms[2] = float(getattr(lp, "rtao_blur_threshold", 0.005))
            blur_data = np.ascontiguousarray(blur_uniforms)

            r.begin_color_pass(blur_tex, w, h, clear=True)
            r.draw_rtao_blur(ao_tex, depth_tex, blur_data)
            if hasattr(r, "_vulkan") and hasattr(r, "_ctx"):
                r._vulkan.end_render_pass(context=r._ctx)

        # --- Composite: multiply AO into the scene color buffer ---
        r.restart_main_pass()
        r.draw_rtao_composite(blur_tex if blur_tex is not None else ao_tex)

        # Request another frame while accumulating, without marking the
        # camera as moved or drawings as changed.
        max_accum = max(8192 // num_rays, 1)
        if st["accum_count"] < max_accum:
            ctx.view._refinement_redraw_needed = True

    @staticmethod
    def _collect_spheres(ctx):
        """Collect all visible atom spheres as (x, y, z, radius) in world space."""
        import numpy as np

        all_spheres = []
        for drawing in ctx.opaque_drawings:
            sas = drawing.positions.shift_and_scale_array()
            if sas is None or len(sas) == 0:
                continue
            coords = sas[:, :3].copy()
            radii = sas[:, 3:4].copy()

            # shift_and_scale positions are in parent-local space.
            # The rendering code sets model_matrix = parent.scene_position
            # for instanced drawings, so we must apply that same transform
            # to get world-space coordinates for the acceleration structure.
            if drawing.parent is not None:
                scene_pos = drawing.parent.get_scene_positions(displayed_only=True)
                if len(scene_pos) == 0:
                    continue
                if scene_pos.is_identity():
                    all_spheres.append(np.hstack([coords, radii]))
                else:
                    for p in scene_pos:
                        rot = np.asarray(p.matrix[:3, :3], dtype=np.float64)
                        trans = np.asarray(p.matrix[:3, 3], dtype=np.float64)
                        all_spheres.append(np.hstack([(coords @ rot.T) + trans, radii]))
            else:
                all_spheres.append(np.hstack([coords, radii]))

        if not all_spheres:
            return None
        return np.vstack(all_spheres).astype(np.float32)


class PathTracePass(RenderPass):
    """Full path tracer for impostor spheres.

    Replaces rasterized rendering with a compute-kernel path tracer
    that casts primary rays, shadow rays, and bounce rays against the
    sphere acceleration structure.  Accumulates over frames for
    progressive refinement.
    """

    name = "pathtrace"
    _frame_counter = 0
    _accum_count = 0
    _last_atom_count = 0
    _last_view_matrix = None
    _last_proj_matrix = None
    _last_lighting_key = None
    _last_geom_key = None
    _last_geom_data = None
    _last_color_data = None
    _geom_cache = None        # _collect_geometry() result reused while unchanged
    _geom_cache_key = None    # (renderer, view drawing change count)
    _ping = 0
    _color_buffer = None
    _cyl_color_buffer = None
    _tri_color_buffer = None
    _pt_colormap_tex = None   # 2D Nx1 transfer-function texture for the medium
    _pt_cmap_key = None       # cache key: rebuild only when the colormap changes

    def release_resources(self, r):
        if r is not None and hasattr(r, "destroy_data_buffer"):
            for attr in ("_color_buffer", "_cyl_color_buffer", "_tri_color_buffer"):
                buf = getattr(self, attr, None)
                if buf is not None:
                    try:
                        r.destroy_data_buffer(buf)
                    except Exception:
                        pass
                    setattr(self, attr, None)
        else:
            self._color_buffer = self._cyl_color_buffer = self._tri_color_buffer = None
        if self._pt_colormap_tex is not None:
            try:
                self._pt_colormap_tex.delete_texture()
            except Exception:
                pass
            self._pt_colormap_tex = None
        self._pt_cmap_key = None
        self._last_geom_data = None
        self._last_color_data = None
        self._last_geom_key = None
        self._geom_cache = None
        self._geom_cache_key = None
        self._reset_all_views()

    def _view_state(self, view_num):
        states = getattr(self, "_view_states", None)
        if states is None:
            states = {}
            self._view_states = states
        st = states.get(view_num)
        if st is None:
            st = {
                "accum_count": 0,
                "ping": 0,
                "last_view": None,
                "last_proj": None,
                "last_lighting_key": None,
            }
            states[view_num] = st
        return st

    def _reset_all_views(self):
        self._accum_count = 0
        for st in getattr(self, "_view_states", {}).values():
            st["accum_count"] = 0

    def enabled(self, ctx):
        r = ctx.renderer
        return (
            hasattr(r, "supports_ray_tracing")
            and r.supports_ray_tracing()
            and r.lighting.pathtrace
        )

    def execute(self, ctx):
        import numpy as np

        r = ctx.renderer
        lp = r.lighting
        # Cleared each frame; set below only when a volume is path traced, so
        # an early return (or pathtrace off) leaves the rasterized volume to
        # the TransparentPass.
        r._pt_handled_volume_id = None
        vnum = int(getattr(ctx, "view_num", 0))
        num_views = int(ctx.camera.number_of_views()) if hasattr(ctx, "camera") and ctx.camera is not None else 1
        vp = getattr(r, "current_viewport", None)
        rw, rh = r.render_size()
        sub_viewport = (
            vp is not None and num_views > 1
            and (int(vp[2]) != rw or int(vp[3]) != rh)
        )
        w, h = (int(vp[2]), int(vp[3])) if sub_viewport else (rw, rh)
        if w <= 0 or h <= 0:
            return

        # Collecting and uploading geometry costs tens of milliseconds for
        # large structures, so reuse it while no drawing has changed.  A
        # drawing change after the last check (e.g. "color" then "save" in
        # a script) leaves the drawing manager flag set.  The render graph
        # outlives backend switches, so the renderer is part of the key.
        view = ctx.view
        cache_key = (r, getattr(view, "_drawing_change_count", 0))
        reuse = (self._geom_cache is not None
                 and cache_key == self._geom_cache_key
                 and not view._drawing_manager.redraw_needed)
        if self._geom_cache_key is not None and self._geom_cache_key[0] is not r:
            # Buffers and the acceleration structure belong to the old
            # renderer; release/reset state before building on this one.
            old_r = self._geom_cache_key[0]
            self.release_resources(old_r)
        if reuse:
            sphere_data, sphere_colors, cyl_data, cyl_colors, \
                tri_data, tri_colors = self._geom_cache
        else:
            self._geom_cache = self._collect_geometry(ctx)
            self._geom_cache_key = cache_key
            sphere_data, sphere_colors, cyl_data, cyl_colors, \
                tri_data, tri_colors = self._geom_cache
        if sphere_data is None or len(sphere_data) == 0:
            # No atoms. If cylinders, triangles, or a density volume are shown,
            # still path trace them; inject a single zero-radius placeholder
            # sphere (rejected by ray_sphere) so both Vulkan and Metal RT AS
            # builders always see a non-empty sphere geometry without wiping
            # cylinder/triangle data.
            has_other_geom = (
                (cyl_data is not None and len(cyl_data) > 0)
                or (tri_data is not None and len(tri_data) > 0)
                or _pt_volume_drawing(ctx) is not None
            )
            if not has_other_geom:
                return
            sphere_data = np.zeros((1, 4), dtype=np.float32)
            sphere_colors = np.zeros((1, 4), dtype=np.uint8)

        if not reuse or getattr(r, "_rt_accel_owner", "pathtrace") != "pathtrace":
            self._upload_geometry(
                r, sphere_data, sphere_colors, cyl_data, cyl_colors,
                tri_data, tri_colors)

        # Ensure per-view RGBA textures for output and ping-pong accumulation.
        st = self._view_state(vnum)
        suffix = "" if vnum == 0 else f"_v{vnum}"
        res = ctx.resources
        color_name = f"pt_color{suffix}"
        accum0_name = f"pt_accum_0{suffix}"
        accum1_name = f"pt_accum_1{suffix}"
        for name in (color_name, accum0_name, accum1_name):
            if res.needs_resize(name, w, h):
                r.destroy_texture(res.remove(name))
                res.put(name, r.create_rgba_texture(w, h), width=w, height=h)
                st["accum_count"] = 0
        color_tex = res.get(color_name)
        prev_tex = res.get(accum0_name if st["ping"] == 0 else accum1_name)
        accum_tex = res.get(accum1_name if st["ping"] == 0 else accum0_name)

        pm = r.current_projection_matrix
        cp = ctx.camera_position
        if pm is None or cp is None:
            return
        inv_proj = np.linalg.inv(np.asarray(pm, dtype=np.float32))
        inv_view = np.asarray(cp.opengl_matrix(), dtype=np.float32)

        # Light directions: ChimeraX convention is direction light travels
        # (away from source); shader expects direction toward the light.
        kld = -np.array(lp.key_light_direction, dtype=np.float64)
        key_light_world = cp.transform_vector(kld)
        key_light_world = key_light_world / np.linalg.norm(key_light_world)

        fld = -np.array(lp.fill_light_direction, dtype=np.float64)
        fill_light_world = cp.transform_vector(fld)
        fill_light_world = fill_light_world / np.linalg.norm(fill_light_world)

        bg = r._background_color[:3]
        ambient = tuple(
            lp.ambient_light_intensity * c for c in lp.ambient_light_color
        )

        # Participating-medium volume. PathTracePass runs before the volume's
        # own rasterized draw (TransparentPass), so drive its per-frame GPU
        # prep here and read back the world-space box / transfer function.
        vol_kwargs, vol_key = self._collect_volume(ctx, r, lp)
        r._pt_handled_volume_id = vol_key[0] if vol_key else None

        # Reset this view's accumulation on camera, projection, lighting, or volume change.
        lighting_key = (
            tuple(float(x) for x in key_light_world),
            float(lp.key_light_intensity),
            tuple(float(x) for x in fill_light_world),
            float(lp.fill_light_intensity),
            tuple(float(x) for x in ambient),
            tuple(float(x) for x in bg),
            vol_key,
        )
        if (
            st["last_view"] is None
            or not np.allclose(inv_view, st["last_view"], atol=1e-6)
            or not np.allclose(inv_proj, st["last_proj"], atol=1e-6)
            or lighting_key != st["last_lighting_key"]
        ):
            st["accum_count"] = 0
        st["last_view"] = inv_view.copy()
        st["last_proj"] = inv_proj.copy()
        st["last_lighting_key"] = lighting_key

        self._frame_counter += 1
        st["accum_count"] += 1
        if vnum == 0:
            self._accum_count = st["accum_count"]
            self._last_view_matrix = st["last_view"]
            self._last_proj_matrix = st["last_proj"]
            self._last_lighting_key = st["last_lighting_key"]

        r._ensure_pt_pipeline()
        pt_dispatch_kw = dict(
            frame=self._frame_counter,
            accum_count=st["accum_count"],
            key_light_dir=tuple(key_light_world),
            key_light_intensity=lp.key_light_intensity,
            fill_light_dir=tuple(fill_light_world),
            fill_light_intensity=lp.fill_light_intensity,
            ambient_color=ambient,
            background_color=bg,
            max_bounces=int(lp.pt_max_bounces),
            **vol_kwargs,
        )
        try:
            r.dispatch_pathtracer(
                color_tex,
                prev_tex,
                accum_tex,
                self._color_buffer,
                self._cyl_color_buffer,
                self._tri_color_buffer,
                inv_proj,
                inv_view,
                texture_size=(w, h),
                **pt_dispatch_kw,
            )
        except TypeError:
            r.dispatch_pathtracer(
                color_tex,
                prev_tex,
                accum_tex,
                self._color_buffer,
                self._cyl_color_buffer,
                self._tri_color_buffer,
                inv_proj,
                inv_view,
                **pt_dispatch_kw,
            )
        st["ping"] = 1 - st["ping"]
        if vnum == 0:
            self._ping = st["ping"]

        # Cross-bilateral denoise: only when depth buffer matches the view's
        # full dimensions (sub-viewport stereo depth spans the full window).
        depth_tex = (
            r.get_scene_depth_texture()
            if (not sub_viewport and hasattr(r, "get_scene_depth_texture"))
            else None
        )
        denoise_tex = None
        if (depth_tex is not None
                and hasattr(r, "draw_pt_denoise")):
            denoise_name = f"pt_denoised{suffix}"
            if res.needs_resize(denoise_name, w, h):
                r.destroy_texture(res.remove(denoise_name))
                mk_tex = getattr(r, "create_rgba_texture", r.create_color_texture)
                res.put(denoise_name, mk_tex(w, h),
                        width=w, height=h)
            denoise_tex = res.get(denoise_name)

            denoise_uniforms = np.zeros(4, dtype=np.float32)
            denoise_uniforms[0] = 1.0 / w     # texel_size.x
            denoise_uniforms[1] = 1.0 / h     # texel_size.y
            denoise_uniforms[2] = float(lp.pt_denoise_threshold)
            denoise_data = np.ascontiguousarray(denoise_uniforms)

            r.begin_color_pass(denoise_tex, w, h, clear=True)
            r.draw_pt_denoise(color_tex, depth_tex, denoise_data)
            if hasattr(r, "_vulkan") and hasattr(r, "_ctx"):
                r._vulkan.end_render_pass(context=r._ctx)

        # Blit the result to the framebuffer. Preserve color for secondary
        # sub-viewport stereo eyes sharing the same framebuffer.
        preserve = sub_viewport and vnum > 0
        try:
            r.begin_pt_blit_pass(preserve_color=preserve)
        except TypeError:
            r.begin_pt_blit_pass()
        r.draw_pt_blit(denoise_tex if denoise_tex is not None else color_tex)

        # Keep accumulating until every view has reached max_accum.
        configured_accum = max(int(lp.pt_max_accum), 1)
        recording_accum = getattr(
            r, "_pathtrace_recording_max_accum", configured_accum
        )
        max_accum = min(configured_accum, max(int(recording_accum), 1))
        r._pathtrace_accumulation_count = st["accum_count"]
        r._pathtrace_accumulation_target = max_accum
        r._pathtrace_accumulation_complete = st["accum_count"] >= max_accum
        if st["accum_count"] < max_accum:
            ctx.view._refinement_redraw_needed = True

    def _upload_geometry(self, r, sphere_data, sphere_colors, cyl_data,
                         cyl_colors, tri_data, tri_colors):
        import numpy as np

        geom_key = (len(sphere_data),
                     len(cyl_data) if cyl_data is not None else 0,
                     len(tri_data) if tri_data is not None else 0)
        # Compare content, not just counts: trajectory playback / model
        # dragging move geometry without changing counts, and tracing
        # against the stale BVH accumulates wrong images. memcmp-speed.
        geom_data = (sphere_data, cyl_data, tri_data)
        changed = (geom_key != self._last_geom_key
                   or self._last_geom_data is None
                   or getattr(r, "_rt_accel_owner", "pathtrace") != "pathtrace")
        if not changed:
            for a, b in zip(geom_data, self._last_geom_data):
                if (a is None) != (b is None) or (
                        a is not None and not np.array_equal(a, b)):
                    changed = True
                    break
        if changed:
            has_cyls = cyl_data is not None and len(cyl_data) > 0
            has_tris = tri_data is not None and len(tri_data) > 0
            if has_cyls or has_tris:
                r.build_scene_acceleration_structure(
                    sphere_data,
                    cyl_data if has_cyls else None,
                    tri_data if has_tris else None,
                )
            else:
                r.build_sphere_acceleration_structure(sphere_data)
            r._rt_accel_owner = "pathtrace"
            self._last_geom_key = geom_key
            self._last_geom_data = tuple(
                None if a is None else np.array(a, copy=True)
                for a in geom_data)
            self._reset_all_views()

        # Reset temporal accumulation when only colors change (e.g. `color red`).
        color_data = (sphere_colors, cyl_colors, tri_colors)
        colors_changed = self._last_color_data is None
        if not colors_changed:
            for a, b in zip(color_data, self._last_color_data):
                if (a is None) != (b is None) or (
                        a is not None and not np.array_equal(a, b)):
                    colors_changed = True
                    break
        if colors_changed:
            self._last_color_data = tuple(
                None if a is None else np.array(a, copy=True)
                for a in color_data)
            self._reset_all_views()

        # Upload sphere colors.
        color_bytes = np.ascontiguousarray(sphere_colors, dtype=np.uint8)
        r.destroy_data_buffer(self._color_buffer)
        self._color_buffer = r.create_data_buffer(color_bytes)

        # Upload cylinder colors.
        if cyl_colors is not None and len(cyl_colors) > 0:
            cyl_color_bytes = np.ascontiguousarray(cyl_colors, dtype=np.uint8)
            r.destroy_data_buffer(self._cyl_color_buffer)
            self._cyl_color_buffer = r.create_data_buffer(cyl_color_bytes)
        else:
            r.destroy_data_buffer(self._cyl_color_buffer)
            self._cyl_color_buffer = None

        # Upload triangle colors.
        if tri_colors is not None and len(tri_colors) > 0:
            tri_color_bytes = np.ascontiguousarray(tri_colors, dtype=np.uint8)
            r.destroy_data_buffer(self._tri_color_buffer)
            self._tri_color_buffer = r.create_data_buffer(tri_color_bytes)
        else:
            r.destroy_data_buffer(self._tri_color_buffer)
            self._tri_color_buffer = None

    @staticmethod
    def _collect_geometry(ctx):
        """Collect spheres, cylinders, and triangle meshes with colors.

        Returns (sphere_data, sphere_colors, cylinder_data, cylinder_colors,
                 triangle_data, triangle_colors).
        """
        import numpy as np
        from .renderer import SHADER_IMPOSTOR_SPHERE, SHADER_IMPOSTOR_CYLINDER

        all_spheres = []
        all_sphere_colors = []
        all_cyls = []
        all_cyl_colors = []
        all_tris = []
        all_tri_colors = []

        for drawing in ctx.opaque_drawings:
            sas = drawing.positions.shift_and_scale_array()
            if sas is not None and len(sas) > 0:
                # Sphere impostor drawing (instanced in parent space).
                parent_positions = (
                    drawing.parent.get_scene_positions(displayed_only=True)
                    if drawing.parent is not None else None
                )
                if parent_positions is not None and len(parent_positions) == 0:
                    continue
                coords0 = sas[:, :3].copy()
                radii = sas[:, 3:4].copy()
                colors = drawing.colors
                if colors is None or len(colors) != len(sas):
                    colors = np.full((len(sas), 4), 255, dtype=np.uint8)
                if parent_positions is None or parent_positions.is_identity():
                    all_spheres.append(np.hstack([coords0, radii]))
                    all_sphere_colors.append(colors)
                else:
                    for p in parent_positions:
                        rot = np.asarray(p.matrix[:3, :3], dtype=np.float64)
                        trans = np.asarray(p.matrix[:3, 3], dtype=np.float64)
                        all_spheres.append(np.hstack([(coords0 @ rot.T) + trans, radii]))
                        all_sphere_colors.append(colors)
                continue

            # Check for cylinder impostor (bond/pseudobond drawings have
            # impostor_dashes attribute and use instance matrices).
            if hasattr(drawing, 'impostor_dashes'):
                matrices = drawing.positions.opengl_matrices()
                if matrices is not None and len(matrices) > 0:
                    parent_positions = (
                        drawing.parent.get_scene_positions(displayed_only=True)
                        if drawing.parent is not None else None
                    )
                    if parent_positions is not None and len(parent_positions) == 0:
                        continue
                    n = len(matrices)
                    dashes = getattr(drawing, 'impostor_dashes', 0)
                    center0 = matrices[:, 3, :3]
                    half_axis = 0.5 * matrices[:, 2, :3]
                    p0_base = center0 - half_axis
                    p1_base = center0 + half_axis
                    radii_cyl = 0.995 * np.linalg.norm(matrices[:, 0, :3], axis=1)

                    colors = drawing.colors
                    if colors is None or len(colors) != n:
                        colors = np.full((n, 4), 200, dtype=np.uint8)
                    color2_floats = matrices[:, :4, 3]
                    color2 = np.clip(color2_floats * 255.0, 0, 255).astype(np.uint8)
                    paired = np.empty((n, 2, 4), dtype=np.uint8)
                    paired[:, 0, :] = colors
                    paired[:, 1, :] = color2
                    paired_flat = paired.reshape(n * 2, 4)

                    transforms = (
                        [None] if (parent_positions is None or parent_positions.is_identity())
                        else list(parent_positions)
                    )
                    for p in transforms:
                        if p is not None:
                            rot = np.asarray(p.matrix[:3, :3], dtype=np.float64)
                            trans = np.asarray(p.matrix[:3, 3], dtype=np.float64)
                            p0 = (p0_base @ rot.T) + trans
                            p1 = (p1_base @ rot.T) + trans
                        else:
                            p0, p1 = p0_base, p1_base
                        cyl_data = np.empty((n, 8), dtype=np.float32)
                        cyl_data[:, :3] = p0
                        cyl_data[:, 3] = radii_cyl
                        cyl_data[:, 4:7] = p1
                        cyl_data[:, 7] = float(dashes)
                        all_cyls.append(cyl_data)
                        all_cyl_colors.append(paired_flat)
                continue

            # Check for triangle mesh drawing (e.g. SNFG sugar symbols).
            verts = drawing.vertices
            tris = getattr(drawing, 'masked_triangles', drawing.triangles)
            if verts is None or tris is None:
                continue
            if len(verts) == 0 or len(tris) == 0:
                continue

            mesh_positions = drawing.get_scene_positions(displayed_only=True)
            if len(mesh_positions) == 0:
                continue

            verts_base = np.asarray(verts, dtype=np.float64)
            idx = np.asarray(tris, dtype=np.int32)
            n_tri = len(idx)
            vc = drawing.vertex_colors
            if vc is not None and len(vc) == len(drawing.vertices):
                base_tri_colors = np.asarray(vc, dtype=np.uint8)[idx[:, 0]]
            else:
                c = drawing.colors
                if c is not None and len(c) > 0:
                    base_tri_colors = np.tile(
                        np.asarray(c[0], dtype=np.uint8), (n_tri, 1)
                    )
                else:
                    base_tri_colors = np.full((n_tri, 4), 200, dtype=np.uint8)

            for p in mesh_positions:
                if p.is_identity():
                    v = verts_base
                else:
                    rot = np.asarray(p.matrix[:3, :3], dtype=np.float64)
                    trans = np.asarray(p.matrix[:3, 3], dtype=np.float64)
                    v = (verts_base @ rot.T) + trans
                tri_verts = v[idx]  # (n_tri, 3, 3)
                tri_data = np.zeros((n_tri, 12), dtype=np.float32)
                tri_data[:, 0:3] = tri_verts[:, 0, :]
                tri_data[:, 4:7] = tri_verts[:, 1, :]
                tri_data[:, 8:11] = tri_verts[:, 2, :]
                all_tris.append(tri_data)
                all_tri_colors.append(base_tri_colors)

        sphere_data = (np.vstack(all_spheres).astype(np.float32)
                       if all_spheres else None)
        sphere_colors = (np.vstack(all_sphere_colors).astype(np.uint8)
                         if all_sphere_colors else None)
        cyl_data = (np.vstack(all_cyls).astype(np.float32)
                    if all_cyls else None)
        cyl_colors = (np.vstack(all_cyl_colors).astype(np.uint8)
                      if all_cyl_colors else None)
        tri_data = (np.vstack(all_tris).astype(np.float32)
                    if all_tris else None)
        tri_colors = (np.vstack(all_tri_colors).astype(np.uint8)
                      if all_tri_colors else None)
        return (sphere_data, sphere_colors, cyl_data, cyl_colors,
                tri_data, tri_colors)

    def _collect_volume(self, ctx, r, lp):
        """Prepare the displayed density volume for path tracing.

        Returns ``(vol_kwargs, vol_key)`` where ``vol_kwargs`` is the set of
        ``volume_*`` keyword arguments for ``dispatch_pathtracer`` (empty when
        no path-traceable volume is shown) and ``vol_key`` is a hashable
        accumulation-reset key that changes whenever the medium changes.

        Requires a full-raycast volume (``projectionMode rays``), which builds
        a VolumeRaycastDrawing with a 3D density texture. In rays mode the
        density is scalar and a transfer function colors it; the path tracer
        samples the density (3D) and a transfer function rebuilt here as a 2D
        Nx1 texture (a 1D texture doesn't survive export to Metal).

        PathTracePass runs before the volume's own rasterized draw, so this
        drives the drawing's per-frame update (coloring, textures, bounding
        box) directly rather than relying on that draw having happened.
        """
        vol = _pt_volume_drawing(ctx)
        if vol is None:
            return {}, None

        try:
            vol._update_coloring()
            density = getattr(vol, "texture", None)
            if density is None:
                return {}, None
            # Force lazy allocation/upload so the C handles exist.
            density.bind_texture()
            density_handle = getattr(density, "_handle", None)
            if density_handle is None:
                return {}, None
            # Populates r._raycast_bbox_* / _raycast_full_region_* (world space).
            vol.set_shader_options(r)
            bbox_min = tuple(float(x) for x in r._raycast_bbox_min)
            bbox_max = tuple(float(x) for x in r._raycast_bbox_max)
            region_min = tuple(float(x) for x in r._raycast_full_region_min)
            region_max = tuple(float(x) for x in r._raycast_full_region_max)

            # Transfer function. With a GPU colormap the 3D texture is scalar
            # density and a separate transfer function colors it; otherwise
            # the 3D texture is already RGBA (the shader branches on whether a
            # colormap is passed). The volume's own colormap is a 1D texture,
            # which doesn't survive export to Metal, so build a 2D (Nx1)
            # texture from the same transfer-function data and rebuild it only
            # when it changes.
            import numpy as np
            colormap_handle = None
            colormap_key = None
            cmap_off, cmap_inv = 0.0, 1.0
            cmap_data, crange = vol._image_render._color_table(vol._axis)
            if cmap_data is not None:
                arr = np.ascontiguousarray(cmap_data)
                if arr.ndim == 2:                       # (N, C) -> (1, N, C)
                    arr = arr.reshape(1, arr.shape[0], arr.shape[1])
                key = (arr.shape, arr.dtype.str, arr.tobytes())
                colormap_key = key
                if self._pt_cmap_key != key:
                    from chimerax.graphics import Texture
                    if self._pt_colormap_tex is not None:
                        self._pt_colormap_tex.delete_texture()
                    t = Texture(arr, dimension=2, clamp_to_edge=True)
                    t.bind_texture()
                    self._pt_colormap_tex = t
                    self._pt_cmap_key = key
                colormap_handle = getattr(self._pt_colormap_tex, "_handle", None)
            if colormap_handle is not None:
                # Match vulkan.set_colormap: pre-scale (v0, v1) by the density
                # texture's sampler normalization so the shader's
                # (sample - offset) * inv_range recovers (value - v0)/(v1 - v0).
                v0, v1 = crange
                s = (density.normalization()
                     if hasattr(density, "normalization") else 1.0)
                denom = s * (v1 - v0)
                cmap_off = s * float(v0)
                cmap_inv = (1.0 / denom) if denom != 0.0 else 0.0
        except Exception:
            import traceback, sys
            traceback.print_exc(file=sys.stderr)
            return {}, None

        vol_kwargs = dict(
            volume_density_texture=density_handle,
            volume_colormap_texture=colormap_handle,
            volume_bbox_min=bbox_min,
            volume_bbox_max=bbox_max,
            volume_region_min=region_min,
            volume_region_max=region_max,
            volume_sigma_max=float(lp.pt_volume_density),
            volume_phase_g=float(lp.pt_volume_g),
            volume_colormap_range=(cmap_off, cmap_inv),
        )
        # Suppress the rasterized volume so it isn't composited over the PT
        # blit. Cover both the raycast drawing and its Image3d container, since
        # either may be the unit the TransparentPass draws.
        container = getattr(vol, "parent", None)
        suppress = frozenset(id(x) for x in (vol, container) if x is not None)
        vol_key = (suppress, bbox_min, bbox_max, region_min, region_max,
                   colormap_key,
                   round(cmap_off, 6), round(cmap_inv, 6),
                   float(lp.pt_volume_density), float(lp.pt_volume_g))
        return vol_kwargs, vol_key


class OffscreenFinishPass(RenderPass):
    """Composite offscreen framebuffer back to the screen."""

    name = "offscreen_finish"

    def enabled(self, ctx):
        return ctx.offscreen is not None

    def execute(self, ctx):
        ctx.offscreen.finish(ctx.renderer)
