"""Regression tests for the deep Vulkan C++, GLSL, and Python audit fixes."""

from types import SimpleNamespace
import threading
import numpy as np
import pytest

from chimerax.graphics import _vulkan
from chimerax.graphics import vulkan
from chimerax.graphics.vulkan import (
    OffScreenVulkanContext,
    VulkanFramebuffer,
    VulkanRender,
    VulkanTexture,
)
from chimerax.graphics.drawing import Drawing
from chimerax.geometry import Place, Places


def _make_headless_render(width=64, height=64):
    ctx = OffScreenVulkanContext(width=width, height=height)
    render = VulkanRender(ctx)
    return ctx, render


def _close_headless(ctx, render):
    render.delete()
    ctx.delete()


# ---------------------------------------------------------------------------
#  1. C++ Uniform Ring Overflow (>2 MB) — no vector-reallocation UAF
# ---------------------------------------------------------------------------

def test_uniform_ring_overflow_does_not_uaf():
    ctx, r = _make_headless_render(32, 32)
    try:
        r.draw_background()
        # Each upload is 4096 bytes; 700 uploads = ~2.8 MB > 2 MB initial chunk,
        # forcing UniformRing::chunks to grow while bound_ubo_buffers[] holds
        # pointers into chunk 0.
        payload = np.zeros(1024, dtype=np.float32)
        for i in range(700):
            payload[0] = float(i)
            ok = _vulkan.upload_uniform(context=r._ctx, index=0, data=payload)
            assert ok is True
        r._draw_test_triangle()
        r.end_frame()
        img = r.frame_buffer_image(32, 32)
        assert img.shape == (32, 32, 4)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  2. C++ Color Pass finalLayout -> SHADER_READ_ONLY_OPTIMAL
# ---------------------------------------------------------------------------

def test_color_pass_transitions_to_shader_read_only():
    ctx, r = _make_headless_render(32, 32)
    try:
        src_tex = r.create_rgba_texture(32, 32)
        mid_tex = r.create_rgba_texture(32, 32)
        try:
            # Fill src_tex with solid bright green.
            green = np.zeros((32, 32, 4), dtype=np.float16)
            green[:, :, 1] = 1.0
            green[:, :, 3] = 1.0
            _vulkan.update_texture(texture=src_tex, data=green)

            r.draw_background()
            # Render src_tex -> mid_tex via color-only pass (finalLayout must
            # transition mid_tex to SHADER_READ_ONLY_OPTIMAL).
            r.begin_color_pass(mid_tex, 32, 32, clear=True)
            r.draw_pt_blit(src_tex)
            _vulkan.end_render_pass(context=r._ctx)

            # Now sample mid_tex into the main headless target.
            r.restart_main_pass()
            r.draw_pt_blit(mid_tex)
            r.end_frame()

            img = r.frame_buffer_image(32, 32)
            assert int(img[16, 16, 1]) > 200
            assert int(img[16, 16, 0]) < 20
        finally:
            r.destroy_texture(mid_tex)
            r.destroy_texture(src_tex)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  3. C++ OIT on Fresh UNDEFINED Depth + Composite
# ---------------------------------------------------------------------------

def test_oit_pass_on_fresh_depth_and_composite():
    ctx, r = _make_headless_render(32, 32)
    try:
        r.begin_frame()
        # Immediately enter OIT before any main pass has touched depth.
        r.begin_oit_pass()
        r.end_oit_pass()
        r.end_frame()
        img = r.frame_buffer_image(32, 32)
        assert img.shape == (32, 32, 4)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  4. C++ Resource / Handle / Bounds Validation
# ---------------------------------------------------------------------------

def test_native_validation_guards():
    ctx, r = _make_headless_render(32, 32)
    try:
        # Non-square cubemap rejected.
        with pytest.raises(ValueError):
            _vulkan.create_texture(
                context=r._ctx, width=16, height=8, format=0,
                linear_filter=1, depth_compare=0, cube_map=1,
            )

        # Bogus texture and pipeline handles rejected.
        with pytest.raises(ValueError):
            _vulkan.set_fragment_texture(context=r._ctx, texture=0xDEADBEEF, index=0)
        with pytest.raises(ValueError):
            _vulkan.set_pipeline(context=r._ctx, pipeline=0xDEADBEEF)

        # Misaligned UBO offset rejected.
        buf = _vulkan.create_buffer(context=r._ctx, data=np.zeros(256, dtype=np.float32))
        try:
            with pytest.raises(ValueError):
                _vulkan.set_descriptor_buffer(
                    context=r._ctx, buffer=buf, index=0, offset=1,
                )
        finally:
            _vulkan.destroy_buffer(buffer=buf)

        # Out-of-bounds draw_indexed rejected.
        ibuf = _vulkan.create_buffer(
            context=r._ctx, data=np.array([0, 1, 2], dtype=np.uint32),
        )
        try:
            r.draw_background()
            r._create_test_pipeline()
            _vulkan.set_pipeline(context=r._ctx, pipeline=r._test_pipeline)
            _vulkan.set_vertex_buffer(
                context=r._ctx, buffer=r._test_vbuf, index=10, offset=0,
            )
            with pytest.raises(ValueError):
                _vulkan.draw_indexed(
                    context=r._ctx, index_buffer=ibuf, primitive_type=0,
                    index_count=6, index_offset=0, instance_count=1,
                )
            r.end_frame()
        finally:
            _vulkan.destroy_buffer(buffer=ibuf)

        # blend_texture_batch: src == dst rejected; empty ops + clear works;
        # use_colormap=1 with cmap=0 does not crash.
        t0 = r.create_color_texture(8, 8)
        t1 = r.create_color_texture(8, 8)
        try:
            shader_src = r.blend._shader_source(2)
            with pytest.raises(ValueError):
                _vulkan.blend_texture_batch(
                    context=r._ctx, dst_texture=t0,
                    ops=[(t0, 0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0)],
                    shader_source=shader_src, clear_dst=True,
                )
            _vulkan.blend_texture_batch(
                context=r._ctx, dst_texture=t0,
                ops=[], shader_source=shader_src, clear_dst=True,
            )
            _vulkan.blend_texture_batch(
                context=r._ctx, dst_texture=t0,
                ops=[(t1, 0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1)],
                shader_source=shader_src, clear_dst=True,
            )
        finally:
            r.destroy_texture(t1)
            r.destroy_texture(t0)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  5. C++ Ray Tracing: Growable Descriptor Pools (>32 dispatches) & Sphere-less AS
# ---------------------------------------------------------------------------

def test_rt_growable_descriptor_pools_and_sphereless_scene():
    ctx, r = _make_headless_render(32, 32)
    try:
        if not r.supports_ray_tracing():
            pytest.skip("Hardware Vulkan ray tracing not available")

        # Undersized UBO rejected.
        spheres = np.array([[0.0, 0.0, -5.0, 1.0]], dtype=np.float32)
        r.build_sphere_acceleration_structure(spheres)
        ao_tex = r.create_color_texture(32, 32)
        prev_tex = r.create_r32f_texture(32, 32)
        accum_tex = r.create_r32f_texture(32, 32)
        try:
            r._ensure_rtao_pipeline()
            r.draw_background()
            with pytest.raises(ValueError):
                _vulkan.dispatch_rtao(
                    context=r._ctx,
                    accel_struct=r._rtao_accel_struct,
                    sphere_buffer=r._rtao_sphere_buffer,
                    ao_texture=ao_tex, prev_texture=prev_tex, accum_texture=accum_tex,
                    uniforms=np.zeros(4, dtype=np.float32),
                )
            # >32 dispatches in a single frame must grow the RT descriptor pool.
            inv_p = np.eye(4, dtype=np.float32)
            inv_v = np.eye(4, dtype=np.float32)
            for i in range(36):
                r.dispatch_rtao(
                    ao_tex, prev_tex, accum_tex, inv_p, inv_v,
                    frame=i, accum_count=1, texture_size=(32, 32),
                )
            r.end_frame()
        finally:
            r.destroy_texture(accum_tex)
            r.destroy_texture(prev_tex)
            r.destroy_texture(ao_tex)

        # Sphere-less scene AS (triangles + cylinders only) builds & dispatches.
        empty_spheres = np.zeros((0, 4), dtype=np.float32)
        cyls = np.array([[0.0, -1.0, -5.0, 0.5, 0.0, 1.0, -5.0, 0.0]], dtype=np.float32)
        tris = np.array([[
            -2.0, -2.0, -6.0, 0.0,
             2.0, -2.0, -6.0, 0.0,
             0.0,  2.0, -6.0, 0.0,
        ]], dtype=np.float32)
        r.build_scene_acceleration_structure(empty_spheres, cyls, tris)
        c_tex = r.create_rgba_texture(32, 32)
        p_tex = r.create_rgba_texture(32, 32)
        a_tex = r.create_rgba_texture(32, 32)
        sb = r.create_data_buffer(np.zeros((1, 4), dtype=np.uint8))
        cb = r.create_data_buffer(np.full((2, 4), 255, dtype=np.uint8))
        tb = r.create_data_buffer(np.array([[255, 0, 0, 255]], dtype=np.uint8))
        try:
            r.draw_background()
            r.dispatch_pathtracer(
                c_tex, p_tex, a_tex, sb, cb, tb,
                np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32),
                frame=1, accum_count=1, texture_size=(32, 32),
            )
            r.end_frame()
        finally:
            r.destroy_data_buffer(tb)
            r.destroy_data_buffer(cb)
            r.destroy_data_buffer(sb)
            r.destroy_texture(a_tex)
            r.destroy_texture(p_tex)
            r.destroy_texture(c_tex)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  6. Impostor Sphere & Cylinder Shadow Map Rendering (No Near-Plane Clipping)
# ---------------------------------------------------------------------------

def test_impostor_sphere_and_cylinder_render_into_shadow_map():
    from chimerax.graphics.renderer import (
        PassDescriptor, SHADER_IMPOSTOR_SPHERE, SHADER_IMPOSTOR_CYLINDER,
    )
    from chimerax.graphics.render_passes import _shadow_projection

    ctx, r = _make_headless_render(64, 64)
    try:
        # Main camera near/far clip is HUGE compared to shadow ortho depth!
        # Previously impostor_*.vert used depth_range.x (50.0) as near_guard
        # during shadow passes, clipping 100% of impostors out of shadow maps.
        r.set_near_far_clip((50.0, 200.0))

        # Unit billboard quad for impostors.
        quad_v = np.array(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32,
        )
        quad_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

        # Sphere centered at (0, 0, -5), radius 2 (inside shadow frustum [0, -10]).
        sphere_d = Drawing("shadow_sphere")
        sphere_d.set_geometry(quad_v, None, quad_t)
        sphere_d.positions = Places(
            shift_and_scale=np.array([[0.0, 0.0, -5.0, 2.0]], dtype=np.float32),
        )
        sphere_d.colors = np.array([[255, 255, 255, 255]], dtype=np.uint8)

        # Cylinder along X at z = -5, length 4, radius 0.8.
        cyl_mat = np.array([[
            [0.0, 0.0, 4.0, 1.0],
            [0.8, 0.0, 0.0, 1.0],
            [0.0, 0.8, 0.0, 1.0],
            [0.0, 0.0, -5.0, 1.0],
        ]], dtype=np.float32)
        # Build standard column-major placement matrix with radius 0.8, length 4 along Y.
        cyl_place = Place(matrix=np.array([
            [0.8, 0.0, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0],
            [0.0, 0.0, 4.0, -5.0],
        ], dtype=np.float64))
        cyl_d = Drawing("shadow_cyl")
        cyl_d.set_geometry(quad_v, None, quad_t)
        cyl_d.positions = Places([cyl_place])
        cyl_d._force_instancing = lambda: True
        cyl_d.colors = np.array([[255, 255, 255, 255]], dtype=np.uint8)

        shadow_tex = r.create_depth_texture(64, 64)
        try:
            proj = _shadow_projection(5.0)
            r.begin_pass(PassDescriptor(
                depth_texture=shadow_tex, depth_only=True,
                clear_depth=1.0, viewport=(0, 0, 64, 64),
            ))
            r.set_projection_matrix(proj)
            r.set_view_matrix(Place())
            r.draw_drawing(sphere_d, SHADER_IMPOSTOR_SPHERE)
            r.end_pass()
            r.end_frame()

            depth = np.ones((64, 64), dtype=np.float32)
            _vulkan.read_texture(texture=shadow_tex, data=depth)
            assert depth[32, 32] < 0.5, f"Impostor sphere clipped from shadow map: center depth={depth[32, 32]}"

            # Now test impostor cylinder in shadow map.
            r.begin_pass(PassDescriptor(
                depth_texture=shadow_tex, depth_only=True,
                clear_depth=1.0, viewport=(0, 0, 64, 64),
            ))
            r.set_projection_matrix(proj)
            r.set_view_matrix(Place())
            r.draw_drawing(cyl_d, SHADER_IMPOSTOR_CYLINDER)
            r.end_pass()
            r.end_frame()

            depth2 = np.ones((64, 64), dtype=np.float32)
            _vulkan.read_texture(texture=shadow_tex, data=depth2)
            assert depth2[32, 32] < 0.5, f"Impostor cylinder clipped from shadow map: center depth={depth2[32, 32]}"
        finally:
            r.destroy_depth_texture(shadow_tex)
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  7. Python Layer: In-Place Transparency, draw_transparent, triangle_mask,
#     display_positions, Binding 13, and Top-Down Texture V-Flip
# ---------------------------------------------------------------------------

def test_in_place_transparency_mutation_and_draw_transparent():
    from chimerax.graphics.renderer import (
        SHADER_VERTEX_COLORS, SHADER_TRANSPARENT_ONLY,
    )

    ctx, r = _make_headless_render(32, 32)
    try:
        r.set_background_color((0.0, 0.0, 0.0, 1.0))
        d = Drawing("trans_quad")
        verts = np.array(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        d.set_geometry(verts, None, tris)
        d.vertex_colors = np.full((4, 4), [255, 0, 0, 255], dtype=np.uint8)

        # Frame 1: draw opaque so vertex_colors is cached on GPU.
        r.draw_background()
        r.set_projection_matrix(np.eye(4, dtype=np.float32))
        r.set_view_matrix(Place())
        r.draw_drawing(d, SHADER_VERTEX_COLORS)
        r.end_frame()
        img1 = r.frame_buffer_image(32, 32)
        assert int(img1[16, 16, 0]) > 200

        # Mutate transparency in-place (reuses exact same numpy array!).
        d.set_transparency(128)
        assert "_vertex_colors" in d._attribute_changes

        # Simulate DepthResetPass setting strict LESS before TransparentPass.
        r.allow_equal_depth(False)
        assert r._depth_compare_op == 1

        r.draw_background()
        r.set_projection_matrix(np.eye(4, dtype=np.float32))
        r.set_view_matrix(Place())

        def _draw_depth():
            # draw_depth inside draw_transparent must NOT disable vertex colors.
            assert not (r.disable_capabilities & SHADER_VERTEX_COLORS)
            r.draw_drawing(d, SHADER_VERTEX_COLORS | SHADER_TRANSPARENT_ONLY)

        def _draw_color():
            assert r._depth_compare_op == 3  # LESS_OR_EQUAL
            r.draw_drawing(d, SHADER_VERTEX_COLORS | SHADER_TRANSPARENT_ONLY)

        r.draw_transparent(_draw_depth, _draw_color)
        assert r._depth_compare_op == 1  # Restored
        r.end_frame()

        img2 = r.frame_buffer_image(32, 32)
        # Half-transparent red over black background -> ~128 red, NOT 0!
        assert 90 <= int(img2[16, 16, 0]) <= 165
    finally:
        _close_headless(ctx, r)


def test_single_color_drawing_does_not_bind_oob_4byte_color_buffer():
    ctx, r = _make_headless_render(32, 32)
    try:
        d = Drawing("single_color_mesh")
        verts = np.array(
            [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        d.set_geometry(verts, None, tris)
        d.color = (0, 255, 0, 255)  # len(d.colors) == 1, len(verts) == 4

        r.draw_background()
        r.set_projection_matrix(np.eye(4, dtype=np.float32))
        r.set_view_matrix(Place())
        r.draw_drawing(d, 0)
        r.end_frame()

        bufs = r._drawing_buffers[id(d)]
        assert "colors" not in bufs  # Must NOT upload a 4-byte buffer for 4 vertices
        img = r.frame_buffer_image(32, 32)
        assert int(img[16, 16, 1]) > 200
    finally:
        _close_headless(ctx, r)


def test_triangle_mask_and_display_positions_respected():
    ctx, r = _make_headless_render(32, 32)
    try:
        r.set_background_color((0.0, 0.0, 0.0, 1.0))
        d = Drawing("masked_solid")
        verts = np.array([
            [-1, -1, 0], [0, -1, 0], [0, 1, 0], [-1, 1, 0],  # left half
            [0, -1, 0], [1, -1, 0], [1, 1, 0], [0, 1, 0],    # right half
        ], dtype=np.float32)
        tris = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32)
        d.set_geometry(verts, None, tris)
        d.color = (255, 255, 255, 255)
        # Hide right half triangles.
        d.triangle_mask = np.array([True, True, False, False], dtype=bool)

        r.draw_background()
        r.set_projection_matrix(np.eye(4, dtype=np.float32))
        r.set_view_matrix(Place())
        r.draw_drawing(d, 0)
        r.end_frame()

        img = r.frame_buffer_image(32, 32)
        assert int(img[16, 8, 0]) > 200   # left half drawn
        assert int(img[16, 24, 0]) < 10   # right half masked out

        # Instanced display_positions mask: hide instance 1 (right half).
        inst = Drawing("masked_inst")
        quad_v = np.array(
            [[-0.5, -1, 0], [0.5, -1, 0], [0.5, 1, 0], [-0.5, 1, 0]], dtype=np.float32,
        )
        quad_t = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        inst.set_geometry(quad_v, None, quad_t)
        inst.positions = Places(shift_and_scale=np.array([
            [-0.5, 0.0, 0.0, 1.0],
            [0.5, 0.0, 0.0, 1.0],
        ], dtype=np.float32))
        inst.colors = np.array([[0, 255, 0, 255], [0, 0, 255, 255]], dtype=np.uint8)
        inst.display_positions = np.array([True, False], dtype=bool)

        r.draw_background()
        r.set_projection_matrix(np.eye(4, dtype=np.float32))
        r.set_view_matrix(Place())
        from chimerax.graphics.renderer import SHADER_SHIFT_AND_SCALE
        r.draw_drawing(inst, SHADER_SHIFT_AND_SCALE)
        r.end_frame()

        img2 = r.frame_buffer_image(32, 32)
        assert int(img2[16, 8, 1]) > 200   # left instance drawn
        assert int(img2[16, 24, 2]) < 10   # right instance hidden
    finally:
        _close_headless(ctx, r)


def test_top_down_framebuffer_texture_not_inverted_in_draw_overlays():
    from chimerax.graphics.drawing import _texture_drawing, draw_overlays

    ctx, r = _make_headless_render(32, 32)
    try:
        fb = r.create_framebuffer("eye", 32, 32, alpha=True)
        assert fb.activate()
        try:
            assert getattr(fb.color_texture, "_top_down", False) is True

            # Draw a bright red quad in the TOP half of GL NDC (y in [0, 1]).
            top_quad = Drawing("top_red")
            top_quad.set_geometry(
                np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32),
                None,
                np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
            )
            top_quad.color = (255, 0, 0, 255)

            r.set_background_color((0.0, 0.0, 0.0, 1.0))
            r.push_framebuffer(fb)
            r.draw_background()
            r.set_projection_matrix(np.eye(4, dtype=np.float32))
            r.set_view_matrix(Place())
            r.draw_drawing(top_quad, 0)
            r.end_frame()
            r.pop_framebuffer()

            fb.color_texture.prepare_for_sampling()

            # Composite onto the screen using standard GL-UV _texture_drawing
            # (the exact path used by SplitStereoCamera and VR mirrors).
            overlay = _texture_drawing(fb.color_texture)
            overlay.opaque_texture = True
            r.draw_background()
            draw_overlays([overlay], r)
            r.end_frame()

            # frame_buffer_image returns GL bottom-up order: row 0 = bottom,
            # row 31 = top. The red quad must still be in the TOP half!
            img = r.frame_buffer_image(32, 32)
            assert int(img[24, 16, 0]) > 200, "Top half should be red (not Y-inverted)"
            assert int(img[8, 16, 0]) < 10, "Bottom half should be black"
            overlay.texture = None
        finally:
            fb.delete()
    finally:
        _close_headless(ctx, r)


# ---------------------------------------------------------------------------
#  8. RenderPass & Cross-Bundle Fixes
# ---------------------------------------------------------------------------

def test_shadow_map_pass_disables_shadows_on_empty_scene():
    from chimerax.graphics.render_passes import ShadowMapPass

    calls = []
    r = SimpleNamespace(
        material=SimpleNamespace(transparent_cast_shadows=False, meshes_cast_shadows=True),
        enable_shader_shadows=lambda en: calls.append(("shadow", en)),
        enable_shader_multishadows=lambda en: calls.append(("multishadow", en)),
    )
    ctx = SimpleNamespace(renderer=r, opaque_drawings=[], transparent_drawings=[])
    ShadowMapPass().execute(ctx)
    assert ("shadow", False) in calls
    assert ("multishadow", False) in calls


def test_pathtrace_keeps_triangles_without_spheres():
    from chimerax.graphics.render_passes import PathTracePass
    from chimerax.graphics.render_graph import ResourcePool

    uploaded = []
    p = PathTracePass()
    tris = np.array([[0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0]], dtype=np.float32)
    tcols = np.array([[255, 0, 0, 255]], dtype=np.uint8)
    p._collect_geometry = lambda ctx: (None, None, None, None, tris, tcols)
    p._upload_geometry = lambda r, sd, sc, cd, cc, td, tc: uploaded.append((sd, td))
    p._collect_volume = lambda ctx, r, lp: ({}, None)

    r = SimpleNamespace(
        lighting=SimpleNamespace(
            pathtrace=True, pt_max_bounces=1, pt_max_accum=1,
            pt_denoise_threshold=0.01,
            key_light_direction=(0, 0, -1), key_light_intensity=1.0,
            fill_light_direction=(1, 0, 0), fill_light_intensity=0.5,
            ambient_light_color=(1, 1, 1), ambient_light_intensity=0.2,
        ),
        render_size=lambda: (16, 16),
        current_viewport=(0, 0, 16, 16),
        current_projection_matrix=np.eye(4, dtype=np.float32),
        _background_color=(0, 0, 0, 1),
        create_rgba_texture=lambda w, h: object(),
        destroy_texture=lambda t: None,
        _ensure_pt_pipeline=lambda: None,
        dispatch_pathtracer=lambda *a, **kw: None,
        begin_pt_blit_pass=lambda **kw: None,
        draw_pt_blit=lambda tex: None,
    )
    ctx = SimpleNamespace(
        renderer=r,
        view=SimpleNamespace(_drawing_change_count=1, _drawing_manager=SimpleNamespace(redraw_needed=False)),
        camera=SimpleNamespace(number_of_views=lambda: 1),
        camera_position=Place(),
        resources=ResourcePool(),
        opaque_drawings=[], transparent_drawings=[],
        view_num=0,
    )
    p.execute(ctx)
    assert len(uploaded) == 1
    assert uploaded[0][1] is tris  # Triangle data preserved!


def test_frame_buffer_image_front_buffer_raises_during_active_offscreen_frame():
    ctx, r = _make_headless_render(16, 16)
    try:
        fb = r.create_framebuffer("cap", 16, 16, alpha=True)
        assert fb.activate()
        try:
            r.push_framebuffer(fb)
            r.draw_background()
            assert r._in_frame is True
            with pytest.raises(ValueError):
                r.frame_buffer_image(16, 16, front_buffer=True)
            assert r._in_frame is True  # Active frame was NOT prematurely ended!
            r.end_frame()
            r.pop_framebuffer()
        finally:
            fb.delete()
    finally:
        _close_headless(ctx, r)


def test_worker_thread_skips_zero_copy_gpu_contour():
    from chimerax.map.volume import VolumeSurface

    surf = VolumeSurface.__new__(VolumeSurface)
    surf.was_deleted = True
    result = []

    def worker():
        result.append(surf._try_gpu_contour(None, 0.5, None))

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert result == [None]


# ---------------------------------------------------------------------------
#  9. Second-Pass Audit Regression Tests
# ---------------------------------------------------------------------------

def test_begin_render_pass_restores_sub_viewport_after_color_pass():
    """Sub-viewport (right-eye stereo / quilt tile) must be restored when
    begin_render_pass resumes after a (0,0)-origin color pass (denoise/blur)."""
    ctx, r = _make_headless_render(64, 64)
    try:
        src_tex = r.create_rgba_texture(32, 64)
        mid_tex = r.create_rgba_texture(32, 64)
        try:
            green = np.zeros((64, 32, 4), dtype=np.float16)
            green[:, :, 1] = 1.0
            green[:, :, 3] = 1.0
            _vulkan.update_texture(texture=src_tex, data=green)

            r.set_background_color((0.0, 0.0, 0.0, 1.0))
            r.draw_background()
            # Target RIGHT half of the 64x64 image.
            r.set_viewport(32, 0, 32, 64)

            # Run a color pass at (0, 0, 32, 64) which temporarily changes the
            # command-buffer viewport/scissor to origin (0, 0).
            r.begin_color_pass(mid_tex, 32, 64, clear=True)
            r.draw_pt_blit(src_tex)
            _vulkan.end_render_pass(context=r._ctx)

            # Resume main pass without an explicit set_viewport: must restore
            # pending_viewport = (32, 0, 32, 64)!
            r.restart_main_pass()
            r.draw_pt_blit(mid_tex)
            r.end_frame()

            img = r.frame_buffer_image(64, 64)
            assert int(img[32, 48, 1]) > 200, "Right half should be green"
            assert int(img[32, 16, 1]) < 10, "Left half should remain black"
        finally:
            r.destroy_texture(mid_tex)
            r.destroy_texture(src_tex)
    finally:
        _close_headless(ctx, r)


def test_release_window_mid_frame_and_destroyed_qwindow_safe():
    ctx, r = _make_headless_render(32, 32)
    try:
        r.draw_background()
        with pytest.raises(RuntimeError):
            _vulkan.release_window(context=r._ctx, window_handle=12345)
        r.end_frame()

        # Destroyed QWindow (handle() is None) must not trigger winId().
        win_id_called = []
        fake_destroyed = SimpleNamespace(
            handle=lambda: None,
            winId=lambda: win_id_called.append(True) or 999,
        )
        ctx.release_window(fake_destroyed)
        assert win_id_called == []
    finally:
        _close_headless(ctx, r)


def test_cross_context_texture_handles_rejected():
    ctx1, r1 = _make_headless_render(32, 32)
    ctx2, r2 = _make_headless_render(32, 32)
    try:
        tex2 = r2.create_color_texture(32, 32)
        try:
            r1.draw_background()
            with pytest.raises(ValueError):
                _vulkan.set_fragment_texture(context=r1._ctx, texture=tex2, index=0)
            with pytest.raises(ValueError):
                _vulkan.begin_color_pass(
                    context=r1._ctx, color_texture=tex2, width=32, height=32, do_clear=1,
                )
            with pytest.raises(ValueError):
                _vulkan.begin_depth_pass(
                    context=r1._ctx, depth_texture=tex2, width=32, height=32,
                )
            with pytest.raises(ValueError):
                _vulkan.begin_mask_pass(
                    context=r1._ctx, color_texture=tex2, width=32, height=32,
                )
            with pytest.raises(ValueError):
                _vulkan.copy_depth_texture(context=r1._ctx, texture=tex2)
            r1.end_frame()
        finally:
            r2.destroy_texture(tex2)
    finally:
        _close_headless(ctx2, r2)
        _close_headless(ctx1, r1)


def test_destroy_context_mid_render_pass_clean_and_line_width_nan():
    ctx, r = _make_headless_render(32, 32)
    tex = r.create_color_texture(32, 32)
    r.draw_background()
    _vulkan.set_line_width(context=r._ctx, width=float("nan"))
    r.begin_color_pass(tex, 32, 32, clear=True)
    # Intentionally destroy without ending the color pass or frame;
    # vulkan_destroy_context must drain owned render_pass_stack handles cleanly.
    r.destroy_texture(tex)
    r._in_frame = False
    r.delete()
    ctx.delete()


def test_metal_shader_precision_and_nan_invariants():
    import os
    shader_dir = os.path.join(os.path.dirname(vulkan.__file__), "shaders")
    pt = open(os.path.join(shader_dir, "pathtracer.metal"), encoding="utf-8").read()
    rtao = open(os.path.join(shader_dir, "rtao.metal"), encoding="utf-8").read()
    assert "if (radius <= 0.0f)" in pt
    assert "if (p <= 0.0f) break;" in pt
    assert "float(w >> 8u)" in pt
    assert "dash_frac > 0.75f" in pt
    assert "nlen > 1e-12f" in rtao
    assert "if (radius <= 0.0f)" in rtao


def test_motion_blur_context_change_and_nogui_commands():
    from chimerax.graphics.crossfade import MotionBlur
    from chimerax.std_commands.graphics import graphics_backend
    from chimerax.core.errors import UserError

    rb_calls = []
    mb = MotionBlur.__new__(MotionBlur)
    mb.was_deleted = True
    mb.viewer = SimpleNamespace(
        render=SimpleNamespace(set_screen_readback=lambda en: rb_calls.append(en)),
    )
    mb.graphics_context_changed()
    assert rb_calls == [True]

    logs = []
    fake_session = SimpleNamespace(
        ui=SimpleNamespace(is_gui=False),
        main_view=SimpleNamespace(render=None),
        logger=SimpleNamespace(info=lambda msg: logs.append(msg)),
    )
    graphics_backend(fake_session, None)
    assert logs == ["Current graphics backend: none"]
    with pytest.raises(UserError):
        graphics_backend(fake_session, "vulkan")


def test_view_release_graphics_context_and_delete_with_real_render_graph():
    from chimerax.graphics.view import View
    from chimerax.graphics.render_graph import RenderGraph, RenderPass

    released = []

    class _TrackedPass(RenderPass):
        def __init__(self, name):
            self.name = name

        def execute(self, ctx):
            pass

        def release_resources(self, renderer):
            released.append((self.name, renderer))

    for method_name in ("release_graphics_context", "delete"):
        released.clear()
        rg = RenderGraph()
        rg.add_pre_view(_TrackedPass("pre"))
        rg.add_per_view(_TrackedPass("per"))
        destroyed_tex = []
        rg.resources.put("shadow_depth", "fake_depth_tex", width=64, height=64)

        v = View.__new__(View)
        fake_r = SimpleNamespace(
            destroy_depth_texture=lambda tex: destroyed_tex.append(tex),
            delete=lambda: None,
        )
        v._render = fake_r
        v._render_graph = rg
        v._render_endpoint = None
        v._camera = SimpleNamespace(release_graphics_resources=lambda: None)
        v.drawing = SimpleNamespace(release_graphics_resources=lambda: None)
        v._overlays = []

        getattr(v, method_name)()
        assert released == [("pre", fake_r), ("per", fake_r)]
        assert destroyed_tex == ["fake_depth_tex"]
        assert not hasattr(v, "_render_graph")
