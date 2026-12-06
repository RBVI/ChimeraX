"""Regression tests for Vulkan C++, shader, and Python layer audit fixes."""
from types import SimpleNamespace
import os
import numpy as np
import pytest

from chimerax.graphics import vulkan
from chimerax.graphics.vulkan import (
    VulkanRender,
    VulkanTexture,
    VulkanSilhouette,
    VulkanOutline,
    _FORMAT_R8,
    _FORMAT_R16_UNORM,
    _FORMAT_RGBA16F,
    _expand_to_rgba8,
    _infer_format_from_data,
)


def test_vulkan_native_null_and_invalid_handles_do_not_crash():
    import chimerax.graphics._vulkan as vk

    with pytest.raises(ValueError):
        vk.resize_drawable(context=0, width=10, height=10)
    with pytest.raises(ValueError):
        vk.set_viewport(context=0, x=0, y=0, width=10, height=10)
    with pytest.raises(ValueError):
        vk.create_texture(context=0, width=4, height=4, format=0,
                          linear_filter=0, depth_compare=0)
    with pytest.raises(ValueError):
        vk.create_buffer(context=0, data=np.zeros(4, dtype=np.float32))
    with pytest.raises(ValueError):
        vk.create_oit_resources(context=0, width=4, height=4)
    with pytest.raises(ValueError):
        vk.set_pipeline(context=0, pipeline=0)
    with pytest.raises(ValueError):
        vk.update_texture(texture=123456, data=np.zeros(4, dtype=np.uint8))
    with pytest.raises(ValueError):
        vk.read_texture(texture=123456, data=np.zeros(4, dtype=np.uint8))
    # Destroying an unknown / stale texture or accel_struct must be a safe no-op.
    assert vk.destroy_texture(texture=0) is None
    assert vk.destroy_texture(texture=123456) is None
    assert vk.destroy_accel_struct(accel_struct=0, sphere_buffer=0) is None
    assert vk.destroy_accel_struct(accel_struct=123456, sphere_buffer=0) is None


def test_auxiliary_window_resize_does_not_hijack_main_swapchain():
    main_win = SimpleNamespace(
        winId=lambda: 1, width=lambda: 800, height=lambda: 600,
        devicePixelRatio=lambda: 1.0,
    )
    side_win = SimpleNamespace(
        winId=lambda: 2, width=lambda: 200, height=lambda: 150,
        devicePixelRatio=lambda: 1.0,
    )
    resized = []
    native = SimpleNamespace(
        resize_drawable=lambda **kw: resized.append((kw["width"], kw["height"])),
        set_viewport=lambda **kw: None,
        set_surface_for_window=lambda **kw: False,
        end_frame=lambda **kw: None,
        swapchain_state=lambda **kw: (1, 800, 600),
    )
    ctx = SimpleNamespace(
        window=main_win,
        _vulkan=native,
        _ctx=1,
        _window_surfaces={1: (10, True), 2: (20, True)},
        surface_for_window=lambda w: (20 if w is side_win else 10, True),
        pixel_scale=lambda: 1.0,
        make_current=lambda: True,
        shader_programs={},
        _primary_render=None,
    )
    side_render = VulkanRender.__new__(VulkanRender)
    side_render._context = ctx
    side_render._vulkan = native
    side_render._ctx = 1
    side_render._target_window = side_win
    side_render._in_frame = False
    side_render._framebuffer_stack = []
    side_render._pipeline_cache = {}
    side_render._postprocess_pipelines = {}
    side_render._width, side_render._height = 200, 150
    side_render._swapchain_generation = 1
    side_render._release_exported_textures = lambda: None

    # Draw on side_win and restore main_win as _draw_shared_surface does.
    prev = side_render.use_shared_context(side_win)
    assert prev is main_win
    side_render.use_shared_context(prev)

    # side_render must still remember side_win as its own target window.
    assert side_render._target_window is side_win
    assert ctx.window is main_win

    # Resizing side_render must NOT resize main_win's swapchain.
    side_render.set_default_framebuffer_size(250, 180)
    assert resized == []


def test_configure_window_surface_preserves_primary_renderer_target():
    from chimerax.graphics.auxiliary import configure_window_surface

    main_win = object()
    lg_win = object()
    primary = SimpleNamespace(
        _target_window=main_win,
        set_target_window=lambda w: setattr(primary, "_target_window", w),
    )
    device = SimpleNamespace(
        primary_renderer=primary,
        configure_surface=lambda w: None,
    )
    primary.opengl_context = SimpleNamespace(graphics_device=device)

    configure_window_surface(lg_win, primary)
    assert primary._target_window is main_win


def test_ral_endpoint_retarget_uses_shared_context_for_vulkan():
    from chimerax.graphics.ral import RenderEndpoint

    calls = []
    renderer = SimpleNamespace(
        use_shared_context=lambda w: calls.append(("shared", w)) or "prev",
        set_target_window=lambda w: calls.append(("target", w)),
    )
    ep = RenderEndpoint(device=None, surface="aux", view=None, renderer=renderer)
    prev = ep.retarget()
    assert prev == "prev"
    ep.restore(prev)
    assert calls == [("shared", "aux"), ("shared", "prev")]


def test_set_model_matrix_none_clears_stale_model_matrix():
    r = VulkanRender.__new__(VulkanRender)
    r.current_view_matrix = "view"
    r.current_model_matrix = "stale_model"
    r.current_model_view_matrix = "old_mv"
    r.lighting = SimpleNamespace(move_lights_with_camera=True)

    r.set_model_matrix(None)
    assert r.current_model_matrix is None
    assert r.current_model_view_matrix == "view"


def test_end_frame_resets_color_pass_active():
    r = VulkanRender.__new__(VulkanRender)
    r._vulkan = SimpleNamespace(
        end_frame=lambda **kw: None,
        swapchain_state=lambda **kw: (1, 100, 100),
    )
    r._ctx = 1
    r._in_frame = True
    r._color_pass_active = True
    r._color_pass_target = 9
    r._swapchain_generation = 1
    r._width, r._height = 100, 100
    r._framebuffer_stack = []
    r._release_exported_textures = lambda: None

    r.end_frame()
    assert not r._color_pass_active
    assert r._color_pass_target is None


def test_texture_format_inference_and_prebind_normalization():
    # 2D single-channel (H, W) with W in (2, 3, 4) must stay single-channel R8.
    img_2d = np.zeros((5, 3), dtype=np.uint8)
    expanded = _expand_to_rgba8(img_2d, dimension=2)
    assert expanded.shape == (5, 3)
    assert _infer_format_from_data(expanded, dimension=2) == (_FORMAT_R8, 1)

    # 16-bit RGBA colormap converts to float16 RGBA16F (not RGBA8).
    cmap16 = np.full((16, 4), 65535, dtype=np.uint16)
    exp16 = _expand_to_rgba8(cmap16, dimension=1)
    assert exp16.dtype == np.float16
    assert _infer_format_from_data(exp16, dimension=1) == (_FORMAT_RGBA16F, 4)

    # normalization() before bind_texture() must derive scale from self.data.
    t16 = VulkanTexture(np.zeros((4, 4), dtype=np.uint16), dimension=2)
    assert t16.normalization() == pytest.approx(1.0 / 65535.0)
    t8 = VulkanTexture(np.zeros((4, 4), dtype=np.uint8), dimension=2)
    assert t8.normalization() == pytest.approx(1.0 / 255.0)

    # read_texture_data() handles deleted external framebuffer returning None.
    ext = VulkanTexture(dimension=2)
    ext._handle = 99
    ext._external = True
    ext._framebuffer = SimpleNamespace(read_image=lambda raw=False: None)
    assert ext.read_texture_data() is None


def test_dummy_vertex_buffers_grow_for_large_draws():
    created_sizes = []
    destroyed = []
    bound = []

    def create_buffer(context, data):
        created_sizes.append(data.nbytes)
        return len(created_sizes)

    r = VulkanRender.__new__(VulkanRender)
    r._ctx = 1
    r._vulkan = SimpleNamespace(
        create_buffer=create_buffer,
        destroy_buffer=lambda buffer: destroyed.append(buffer),
        set_vertex_buffer=lambda **kw: bound.append((kw["index"], kw["buffer"])),
    )
    r._dummy_float_buffer = None
    r._dummy_color_buffer = None
    r._dummy_shift_scale_buffer = None
    r._dummy_matrix_buffer = None

    r._bind_dummy_vertex_buffers(min_verts=2000, min_instances=100)
    assert r._dummy_float_cap >= 2000
    assert r._dummy_color_cap >= 2000
    assert r._dummy_sas_cap >= 100
    assert r._dummy_mat_cap >= 100
    # 2048 * 12 bytes for vec3 floats, 2048 * 4 bytes for RGBA8 colors
    assert created_sizes[0] >= 2000 * 12
    assert created_sizes[1] >= 2000 * 4


def test_draw_fullscreen_quad_textures_unbinds_slots_and_opaque_blit_disables_blend():
    tex_binds = []
    pipe_kwargs = []
    r = VulkanRender.__new__(VulkanRender)
    r._ctx = 1
    r._quad_vbuf = 10
    r._quad_tcbuf = 11
    r._quad_ibuf = 12
    r._postprocess_pipelines = {}
    r._color_pass_active = False
    r._color_pass_target = None
    r._framebuffer_stack = []
    r._set_current_depth_state = lambda: None
    r._bind_dummy_vertex_buffers = lambda **kw: None
    r._vulkan = SimpleNamespace(
        create_pipeline=lambda **kw: pipe_kwargs.append(kw) or 77,
        set_pipeline=lambda **kw: None,
        set_depth_stencil_state=lambda **kw: None,
        set_vertex_buffer=lambda **kw: None,
        set_fragment_texture=lambda **kw: tex_binds.append((kw["index"], kw["texture"])),
        draw_indexed=lambda **kw: None,
    )

    r.draw_fullscreen_quad_textures([101, 102, 103], "pt_blit", "main", "main", has_depth=True)
    assert pipe_kwargs[0]["blending"] == 0
    assert pipe_kwargs[0]["has_depth"] == 0
    assert pipe_kwargs[0]["depth_write"] == 0
    # After draw, bindings 0, 1, 2 must be unbound (texture=0).
    assert tex_binds == [(0, 101), (1, 102), (2, 103), (0, 0), (1, 0), (2, 0)]


def test_silhouette_and_outline_use_native_depth_size_and_disable_mask_blend():
    created_tex = []
    mask_calls = []
    r = VulkanRender.__new__(VulkanRender)
    r._ctx = 1
    r._width, r._height = 800, 600
    r._framebuffer_stack = []
    r.enable_capabilities = 0
    r.disable_capabilities = 0
    r._depth_write_enabled = True
    r._blending_enabled = True
    r.SHADER_VERTEX_COLORS = 1
    r.SHADER_TEXTURE_2D = 2
    r.SHADER_TEXTURE_3D = 4
    r.SHADER_TEXTURE_CUBEMAP = 8
    r.SHADER_LIGHTING = 16
    r.SHADER_ALL_WHITE = 32
    r.current_framebuffer = lambda: None
    r.draw_fullscreen_quad = lambda *a, **kw: None
    r._vulkan = SimpleNamespace(
        depth_texture_size=lambda context: (801, 601),
        create_texture=lambda **kw: created_tex.append((kw["width"], kw["height"])) or len(created_tex),
        destroy_texture=lambda **kw: None,
        copy_depth_texture=lambda **kw: None,
        begin_render_pass=lambda **kw: None,
        end_render_pass=lambda **kw: None,
        begin_mask_pass=lambda **kw: mask_calls.append((kw["width"], kw["height"])),
    )

    sil = VulkanSilhouette(r)
    sil.params = SimpleNamespace(
        color=(0, 0, 0, 1), depth_jump=0.01, perspective_near_far_ratio=0.1, thickness=1
    )
    sil.finish_silhouette_drawing(r)
    assert created_tex[0] == (801, 601)

    outline = VulkanOutline(r)
    outline.start_rendering_outline()
    assert mask_calls == [(801, 601)]
    assert r._blending_enabled is False
    outline.finish_rendering_outline()
    assert r._blending_enabled is True


def test_frame_buffer_image_flips_caller_buffer_in_place_on_swapchain():
    r = VulkanRender.__new__(VulkanRender)
    r._ctx = 1
    r._framebuffer_stack = []

    def read_screen(context, data):
        data[0, 0] = [10, 20, 30, 255]
        data[1, 0] = [40, 50, 60, 255]

    r._vulkan = SimpleNamespace(read_screen=read_screen)
    buf = np.zeros((2, 1, 4), dtype=np.uint8)
    out = r.frame_buffer_image(1, 2, rgba=buf)
    assert out is buf
    assert tuple(buf[0, 0]) == (40, 50, 60, 255)
    assert tuple(buf[1, 0]) == (10, 20, 30, 255)


def test_pathtrace_resets_accumulation_on_color_change_and_releases_resources():
    from chimerax.graphics.render_passes import PathTracePass

    destroyed = []
    p = PathTracePass()
    p._accum_count = 10
    r = SimpleNamespace(
        build_sphere_acceleration_structure=lambda s: None,
        destroy_data_buffer=lambda b: destroyed.append(b) if b is not None else None,
        create_data_buffer=lambda arr: len(destroyed) + 100,
    )
    sph = np.array([[0, 0, 0, 1]], dtype=np.float32)
    col1 = np.array([[255, 0, 0, 255]], dtype=np.uint8)
    col2 = np.array([[0, 0, 255, 255]], dtype=np.uint8)

    p._upload_geometry(r, sph, col1, None, None, None, None)
    assert p._accum_count == 0
    p._accum_count = 5
    # Same geometry, same colors -> accumulation preserved.
    p._upload_geometry(r, sph, col1, None, None, None, None)
    assert p._accum_count == 5
    # Same geometry, changed color -> accumulation must reset to 0.
    p._upload_geometry(r, sph, col2, None, None, None, None)
    assert p._accum_count == 0

    p.release_resources(r)
    assert p._color_buffer is None
    assert p._accum_count == 0


def test_halfbond_impostor_transparency_detects_atom2_alpha():
    from chimerax.graphics.drawing import Drawing
    from chimerax.geometry import Places

    d = Drawing("bonds")
    d._use_impostor_cylinder = True
    mats = np.zeros((1, 4, 4), dtype=np.float32)
    mats[0, 0, 0] = 1.0
    mats[0, 1, 1] = 1.0
    mats[0, 2, 2] = 1.0
    mats[0, 3, 3] = 0.5  # atom 2 is semi-transparent
    d.positions = Places(opengl_array=mats)
    d.colors = np.array([[255, 0, 0, 255]], dtype=np.uint8)  # atom 1 is opaque
    any_opaque, any_transparent = d._transparency()
    assert any_opaque is True
    assert any_transparent is True


def test_cubemap_camera_abort_rendering_restores_lighting():
    from chimerax.graphics.camera360 import CubeMapCamera, _adjust_light_directions
    from chimerax.geometry import rotation

    lighting = SimpleNamespace(
        key_light_direction=(0.0, 0.0, -1.0),
        fill_light_direction=(1.0, 0.0, 0.0),
    )
    render = SimpleNamespace(
        lighting=lighting,
        update_lighting_parameters=lambda: None,
    )
    _adjust_light_directions(render, rotation((0, 1, 0), 90))
    assert hasattr(lighting, "_original_key_light_direction")

    cam = CubeMapCamera.__new__(CubeMapCamera)
    cam.abort_rendering(render)
    assert not hasattr(lighting, "_original_key_light_direction")
    assert lighting.key_light_direction == (0.0, 0.0, -1.0)
    assert lighting.fill_light_direction == (1.0, 0.0, 0.0)


def test_glsl_shader_invariants():
    shader_dir = os.path.join(os.path.dirname(vulkan.__file__), "shaders")
    if not os.path.isdir(shader_dir):
        shader_dir = os.path.join(os.path.dirname(__file__), "..", "src", "shaders")

    mesh_vert = open(os.path.join(shader_dir, "mesh.vert"), encoding="utf-8").read()
    assert "gl_PointSize" in mesh_vert

    for fname in ("impostor_sphere.frag", "impostor_cylinder.frag"):
        src = open(os.path.join(shader_dir, fname), encoding="utf-8").read()
        assert "USE_ALL_WHITE" in src
        assert "float z = gl_FragCoord.z;" not in src

    mesh_frag = open(os.path.join(shader_dir, "mesh.frag"), encoding="utf-8").read()
    assert "float z = gl_FragCoord.z;" not in mesh_frag
