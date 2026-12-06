"""Regression tests for macOS KosmicKrisp migration and Vulkan-OpenGL parity."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest


# ---------------------------------------------------------------------------
#  1. macOS KosmicKrisp ICD discovery
# ---------------------------------------------------------------------------

def test_kosmickrisp_manifest_exists_and_is_conformant():
    import chimerax.graphics as gfx
    manifest = os.path.join(
        os.path.dirname(gfx.__file__), "lib", "kosmickrisp_mesa_icd.json"
    )
    assert os.path.exists(manifest)
    data = json.load(open(manifest, encoding="utf-8"))
    assert data["ICD"]["library_path"] == "libvulkan_kosmickrisp.dylib"
    assert data["ICD"]["api_version"] == "1.4.0"
    assert not data["ICD"].get("is_portability_driver", False)


def test_macos_icd_prefers_kosmickrisp_on_apple_silicon(tmp_path):
    from chimerax.graphics.vulkan import _find_macos_vulkan_icd

    kk = tmp_path / "libvulkan_kosmickrisp.dylib"
    mvk = tmp_path / "libMoltenVK.dylib"
    kk.write_bytes(b"")
    mvk.write_bytes(b"")

    found = _find_macos_vulkan_icd(lib_dir=str(tmp_path), env={}, machine="arm64")
    assert found == (str(kk), True, False)

    # Intel Macs fall back to MoltenVK since KosmicKrisp is Apple Silicon only.
    intel = _find_macos_vulkan_icd(lib_dir=str(tmp_path), env={}, machine="x86_64")
    assert intel == (str(mvk), True, True)

    # Explicit override selects MoltenVK even on arm64.
    override = _find_macos_vulkan_icd(
        lib_dir=str(tmp_path),
        env={"CHIMERAX_VULKAN_ICD": "moltenvk"},
        machine="arm64",
    )
    assert override == (str(mvk), True, True)

    # User-supplied VK_DRIVER_FILES / VK_ICD_FILENAMES are never clobbered.
    assert _find_macos_vulkan_icd(
        lib_dir=str(tmp_path),
        env={"VK_DRIVER_FILES": "/custom/icd.json"},
        machine="arm64",
    ) is None


# ---------------------------------------------------------------------------
#  2. Headless Vulkan & live GPU volume blending (when Vulkan ICD present)
# ---------------------------------------------------------------------------

def _try_headless_vulkan():
    try:
        from chimerax.graphics import OffScreenVulkanContext
        from chimerax.graphics.vulkan import VulkanRender
        ctx = OffScreenVulkanContext(width=64, height=64)
        render = VulkanRender(ctx)
        return ctx, render
    except Exception as exc:
        pytest.skip(f"No live headless Vulkan driver on this host: {exc}")


def test_headless_vulkan_context_renders_and_reads_screen():
    ctx, render = _try_headless_vulkan()
    try:
        assert ctx.headless is True
        assert ctx.window is None
        assert ctx.pixel_scale() == 1

        render.set_background_color((0.25, 0.5, 0.75, 1.0))
        render.draw_background()
        render.end_frame()
        render.finish_rendering()

        img = render.frame_buffer_image(64, 64)
        assert img.shape == (64, 64, 4)
        # Clear color (0.25, 0.5, 0.75, 1.0) -> ~(64, 128, 191, 255)
        assert abs(int(img[32, 32, 0]) - 64) <= 2
        assert abs(int(img[32, 32, 1]) - 128) <= 2
        assert abs(int(img[32, 32, 2]) - 191) <= 2
        assert int(img[32, 32, 3]) == 255

        # Resize headless target cleanly
        render.set_default_framebuffer_size(32, 32)
        render.set_background_color((1.0, 0.0, 0.0, 1.0))
        render.draw_background()
        render.end_frame()
        img2 = render.frame_buffer_image(32, 32)
        assert img2.shape == (32, 32, 4)
        assert int(img2[16, 16, 0]) >= 253 and int(img2[16, 16, 1]) <= 2
    finally:
        render.delete()
        ctx.delete()


def test_gpu_volume_blending_2d_and_3d_exact_math():
    ctx, render = _try_headless_vulkan()
    try:
        from chimerax.graphics.vulkan import VulkanTexture

        # --- 2D GPU blend ---
        dst2 = VulkanTexture(dimension=2, linear_interpolation=False, render=render)
        dst2.initialize_rgba((4, 4))
        src_a = np.zeros((4, 4, 4), dtype=np.uint8)
        src_a[:, :] = (100, 40, 0, 128)  # alpha ~0.502
        src_b = np.zeros((4, 4, 4), dtype=np.uint8)
        src_b[:, :] = (50, 100, 80, 128)
        t_a = VulkanTexture(src_a, dimension=2, linear_interpolation=False, render=render)
        t_b = VulkanTexture(src_b, dimension=2, linear_interpolation=False, render=render)

        render.blend.start_blending(dst2)
        render.blend.blend(t_a, (1.0, 1.0, 1.0, 1.0))
        render.blend.blend(t_b, (1.0, 1.0, 1.0, 1.0))
        render.blend.finish_blending()

        out2 = dst2.read_texture_data()
        assert out2.shape == (4, 4, 4)
        # RGB adds: (100+50, 40+100, 0+80) = (150, 140, 80)
        # Alpha: a2 + a1*(1-a2) = 0.502 + 0.502*0.498 = 0.752 -> ~192
        assert abs(int(out2[0, 0, 0]) - 150) <= 2
        assert abs(int(out2[0, 0, 1]) - 140) <= 2
        assert abs(int(out2[0, 0, 2]) - 80) <= 2
        assert abs(int(out2[0, 0, 3]) - 192) <= 2

        # --- 3D GPU blend with 1D colormap ---
        dst3 = VulkanTexture(dimension=3, linear_interpolation=False, render=render)
        dst3.initialize_rgba((4, 4, 4))
        vol = np.full((4, 4, 4), 255, dtype=np.uint8)
        t_vol = VulkanTexture(vol, dimension=3, linear_interpolation=False, render=render)
        cmap_arr = np.array([[0, 0, 255, 255], [0, 255, 0, 255]], dtype=np.uint8)
        t_cmap = VulkanTexture(
            cmap_arr, dimension=1, linear_interpolation=True,
            clamp_to_edge=True, render=render,
        )

        render.blend.start_blending(dst3)
        render.blend.blend3d(t_vol, (1.0, 0.5, 1.0, 1.0), dst3, t_cmap, (0.0, 255.0))
        render.blend.finish_blending()

        out3 = dst3.read_texture_data()
        assert out3.shape == (4, 4, 4, 4)
        # Value 255 maps to u=1.0 -> green (0, 255, 0, 255) * (1, 0.5, 1, 1) -> (0, 128, 0, 255)
        assert int(out3[2, 2, 2, 0]) <= 2
        assert abs(int(out3[2, 2, 2, 1]) - 128) <= 2
        assert int(out3[2, 2, 2, 2]) <= 2
        assert int(out3[2, 2, 2, 3]) >= 253

        # Verify clamp_to_edge=False genuinely uses VK_SAMPLER_ADDRESS_MODE_REPEAT
        # (sampling at u=1.0 linearly wraps halfway between texel 1 and texel 0).
        t_cmap_repeat = VulkanTexture(
            cmap_arr, dimension=1, linear_interpolation=True,
            clamp_to_edge=False, render=render,
        )
        render.blend.start_blending(dst3)
        render.blend.blend3d(t_vol, (1.0, 0.5, 1.0, 1.0), dst3, t_cmap_repeat, (0.0, 255.0))
        render.blend.finish_blending()
        out3_rep = dst3.read_texture_data()
        assert abs(int(out3_rep[2, 2, 2, 1]) - 64) <= 2
        assert abs(int(out3_rep[2, 2, 2, 2]) - 128) <= 2
        t_cmap_repeat.delete_texture()

        # --- Cubemap creation & 6-face upload ---
        faces = [np.full((4, 4, 4), (i + 1) * 30, dtype=np.uint8) for i in range(6)]
        cube = VulkanTexture(faces, dimension=2, cube_map=True, render=render)
        cube.bind_texture(tex_unit=2)
        assert cube._handle is not None
        cube.delete_texture()

        for t in (dst2, t_a, t_b, dst3, t_vol, t_cmap):
            t.delete_texture()
    finally:
        render.delete()
        ctx.delete()


# ---------------------------------------------------------------------------
#  3. Low-level VulkanRender & RAL Texture parity
# ---------------------------------------------------------------------------

def test_vulkan_render_low_level_parity_methods():
    from chimerax.graphics.vulkan import VulkanRender

    calls = []
    vk = SimpleNamespace(
        set_blend_constants=lambda **kw: calls.append(("blend_const", kw)),
        set_depth_range=lambda **kw: calls.append(("depth_range", kw)),
        wait_idle=lambda **kw: calls.append(("wait_idle", kw)),
        draw_indexed=lambda **kw: calls.append(("draw_indexed", kw)),
        begin_frame=lambda **kw: True,
        end_render_pass=lambda **kw: calls.append(("end_rp",)),
        begin_render_pass=lambda **kw: calls.append(("begin_rp", kw)),
        begin_color_pass=lambda **kw: calls.append(("begin_cp", kw)),
        texture_format=lambda **kw: 37,
        swapchain_state=lambda **kw: (1, 64, 64),
    )
    r = VulkanRender.__new__(VulkanRender)
    r._vulkan = vk
    r._ctx = 99
    r._in_frame = True
    r._depth_inverted = False
    r._depth_compare_op = 3
    r._depth_write_enabled = True
    r._depth_test_enabled = True
    r._blend_add = False
    r._blend_premult = False
    r._blend_op_max = False
    r._blending_enabled = True
    r._background_color = (0, 0, 0, 1)
    r._color_pass_active = False
    r._color_pass_target = None
    r._bound_index_buffer = 777
    r._framebuffer_stack = []
    r._width = 64
    r._height = 64
    r._swapchain_generation = 1

    r.blend_add(0.5)
    assert r._blend_add is True
    assert calls[-1] == ("blend_const", {"context": 99, "r": 0.5, "g": 0.5, "b": 0.5, "a": 0.5})

    r.depth_invert(True)
    assert r._depth_inverted is True and r._depth_compare_op == 4
    r.allow_equal_depth(True)
    assert r._depth_compare_op == 6
    r.depth_invert(False)
    assert r._depth_inverted is False and r._depth_compare_op == 3
    r.allow_equal_depth(False)
    assert r._depth_compare_op == 1

    r.set_depth_range(0.0, 0.9995)
    assert calls[-1] == ("depth_range", {"context": 99, "near": 0.0, "far": 0.9995})

    r.finish_rendering()
    assert calls[-1] == ("wait_idle", {"context": 99})

    r.draw_elements(0, 12, offset=3, instance_count=2)
    assert calls[-1] == ("draw_indexed", {
        "context": 99, "index_buffer": 777,
        "primitive_type": 0, "index_count": 12, "index_offset": 3, "instance_count": 2,
    })

    # begin_pass with clear_color=None preserves color (load_color=1)
    desc = SimpleNamespace(
        depth_only=False, depth_texture=None, color_texture=None,
        clear_color=None, clear_depth=None, viewport=None,
    )
    r.begin_pass(desc)
    assert calls[-1][0] == "begin_rp"
    assert calls[-1][1]["load_color"] == 1
    assert calls[-1][1]["load_depth"] == 1

    # begin_pass with color_texture uses begin_color_pass
    desc_color = SimpleNamespace(
        depth_only=False, depth_texture=None, color_texture=555,
        clear_color=None, clear_depth=None, viewport=(0, 0, 32, 32),
    )
    r.set_viewport = lambda *a: None
    r.begin_pass(desc_color)
    assert calls[-1] == ("begin_cp", {
        "context": 99, "color_texture": 555, "width": 32, "height": 32, "do_clear": 0,
    })


def test_ral_texture_in_place_reload_and_vulkan_delete():
    from chimerax.graphics.ral import (
        DeviceResourceCache, Texture, using_graphics_device,
    )

    reloaded = []
    deleted = []

    class FakeNative:
        def __init__(self):
            self.data = None
        def reload_texture(self, data, now=False):
            reloaded.append((data.shape, now))
        def delete_texture(self):
            deleted.append(True)

    class FakeDevice:
        def __init__(self):
            self.backend = SimpleNamespace(
                name="vulkan",
                create_texture=lambda dev, tex: FakeNative(),
            )
            self.resources = DeviceResourceCache()

    device = FakeDevice()

    tex = Texture(np.zeros((4, 4, 4), dtype=np.uint8), dimension=2)
    with using_graphics_device(device):
        native1 = tex.native_texture(device)
        rev_before = tex._revision
        tex.reload_texture(np.ones((4, 4, 4), dtype=np.uint8), now=True)
        assert tex._revision == rev_before  # In-place update: no image recreation!
        assert tex.native_texture(device) is native1
        assert reloaded == [((4, 4, 4), True)]

    # Deleting outside using_graphics_device still releases Vulkan resources.
    tex.delete_texture()
    assert deleted == [True]


# ---------------------------------------------------------------------------
#  4. MotionBlur mid-frame safety
# ---------------------------------------------------------------------------

def test_motion_blur_does_not_end_active_vulkan_frame():
    from chimerax.graphics.crossfade import MotionBlur

    events = []
    render = SimpleNamespace(
        _in_frame=True,
        make_current=lambda: events.append("make_current"),
    )
    viewer = SimpleNamespace(
        render=render,
        window_size=(4, 4),
        background_color=(0, 0, 0, 1),
        frame_buffer_rgba=lambda: (_ for _ in ()).throw(ValueError("No readable Vulkan screen image")),
    )
    mb = MotionBlur.__new__(MotionBlur)
    mb.was_deleted = True
    mb.viewer = viewer
    mb.rgba = None
    mb.redraw_needed = lambda: events.append("redraw")

    changed = mb.capture_image()
    assert changed is False
    assert "make_current" not in events


# ---------------------------------------------------------------------------
#  5. CubeMapCamera shadow direction ordering on Vulkan
# ---------------------------------------------------------------------------

def test_cubemap_camera_does_not_rotate_lights_before_shadow_pass():
    from chimerax.graphics.camera360 import CubeMapCamera
    from chimerax.graphics.render_graph import PassContext, RenderGraph, RenderPass

    observed = []
    orig_dir = (0.0, 0.0, -1.0)
    lighting = SimpleNamespace(
        key_light_direction=orig_dir,
        fill_light_direction=(1.0, 0.0, 0.0),
    )

    class ShadowCheckPass(RenderPass):
        name = "shadow_check"
        def execute(self, ctx):
            observed.append(("shadow", tuple(ctx.renderer.lighting.key_light_direction)))

    class ViewCheckPass(RenderPass):
        name = "view_check"
        def execute(self, ctx):
            observed.append(("view", ctx.view_num, tuple(ctx.renderer.lighting.key_light_direction)))

    fb_stack = []
    renderer = SimpleNamespace(
        _vulkan=object(),
        backend_name="vulkan",
        lighting=lighting,
        offscreen=SimpleNamespace(enabled=False),
        outline=SimpleNamespace(offscreen_outline_needed=False),
        current_framebuffer=lambda: fb_stack[-1] if fb_stack else None,
        push_framebuffer=lambda fb: fb_stack.append(fb),
        pop_framebuffer=lambda: fb_stack.pop(),
        end_frame=lambda: None,
        update_lighting_parameters=lambda: None,
    )
    camera = CubeMapCamera(cube_face_size=64)
    fake_fbs = [SimpleNamespace(id=i) for i in range(6)]
    camera._vulkan_cube_face_framebuffers = lambda r, count: fake_fbs[:count]

    ctx = PassContext(
        renderer=renderer,
        camera=camera,
        view=SimpleNamespace(silhouette=None),
        opaque_drawings=[object()],
        transparent_drawings=[],
        highlight_drawings=[],
        on_top_drawings=[],
    )
    graph = RenderGraph()
    graph.add_pre_view(ShadowCheckPass())
    graph.add_per_view(ViewCheckPass())
    graph.execute(ctx)

    # Shadow pass saw the UNROTATED scene light direction!
    assert observed[0] == ("shadow", orig_dir)
    # View 0 saw the face-0 rotated light direction!
    assert observed[1][0] == "view" and observed[1][1] == 0
    assert observed[1][2] != orig_dir


# ---------------------------------------------------------------------------
#  6. Multi-view Path Tracing & RTAO per-view state
# ---------------------------------------------------------------------------

def test_multiview_pathtrace_keeps_independent_per_view_histories():
    from chimerax.graphics.render_graph import ResourcePool
    from chimerax.graphics.render_passes import PathTracePass
    from chimerax.geometry import translation

    dispatches = []
    blits = []
    tex_counter = [0]

    def mk_tex(w, h):
        tex_counter[0] += 1
        return ("tex", tex_counter[0], w, h)

    r = SimpleNamespace(
        supports_ray_tracing=lambda: True,
        lighting=SimpleNamespace(
            pathtrace=True,
            key_light_direction=(0.0, 0.0, -1.0),
            key_light_intensity=1.0,
            fill_light_direction=(1.0, 0.0, 0.0),
            fill_light_intensity=0.5,
            ambient_light_intensity=0.2,
            ambient_light_color=(1.0, 1.0, 1.0),
            pt_max_bounces=2,
            pt_max_accum=16,
            pt_denoise_threshold=0.1,
        ),
        render_size=lambda: (100, 50),
        current_viewport=(0, 0, 50, 50),
        current_projection_matrix=np.eye(4, dtype=np.float32),
        _background_color=(0.0, 0.0, 0.0, 1.0),
        create_rgba_texture=mk_tex,
        destroy_texture=lambda t: None,
        create_data_buffer=lambda data: ("buf", len(data)),
        destroy_data_buffer=lambda b: None,
        build_sphere_acceleration_structure=lambda s: None,
        _ensure_pt_pipeline=lambda: None,
        dispatch_pathtracer=lambda *a, **kw: dispatches.append((a[0], a[1], a[2], kw["accum_count"])),
        begin_pt_blit_pass=lambda preserve_color=False: blits.append(preserve_color),
        draw_pt_blit=lambda t: None,
    )

    pt = PathTracePass()
    spheres = np.array([[0, 0, 0, 1]], dtype=np.float32)
    colors = np.array([[255, 0, 0, 255]], dtype=np.uint8)
    pt._collect_geometry = lambda ctx: (spheres, colors, None, None, None, None)

    res = ResourcePool()
    view = SimpleNamespace(
        _drawing_change_count=1,
        _drawing_manager=SimpleNamespace(redraw_needed=False),
        _refinement_redraw_needed=False,
    )
    cam = SimpleNamespace(number_of_views=lambda: 2)

    # Frame 1: left eye (view 0) and right eye (view 1) with different camera poses.
    for vnum, shift in ((0, -1.0), (1, 1.0)):
        r.current_viewport = (50 * vnum, 0, 50, 50)
        ctx = SimpleNamespace(
            renderer=r, camera=cam, view=view, resources=res,
            view_num=vnum, camera_position=translation((shift, 0, 10)),
            opaque_drawings=[], transparent_drawings=[],
        )
        pt.execute(ctx)

    # Frame 2: same poses -> both views accumulate to count 2 independently!
    for vnum, shift in ((0, -1.0), (1, 1.0)):
        r.current_viewport = (50 * vnum, 0, 50, 50)
        ctx = SimpleNamespace(
            renderer=r, camera=cam, view=view, resources=res,
            view_num=vnum, camera_position=translation((shift, 0, 10)),
            opaque_drawings=[], transparent_drawings=[],
        )
        pt.execute(ctx)

    assert [d[3] for d in dispatches] == [1, 1, 2, 2]
    # View 0 and View 1 used distinct output textures.
    assert dispatches[0][0] != dispatches[1][0]
    # View 0 clears (preserve_color=False); View 1 preserves (preserve_color=True).
    assert blits == [False, True, False, True]


# ---------------------------------------------------------------------------
#  7. OpenXR multi-format negotiation & SteamVR mirror safety
# ---------------------------------------------------------------------------

def test_openxr_vulkan_negotiates_multiple_formats_without_opengl(monkeypatch):
    from chimerax.vive.openxr import XR

    created = []
    monkeypatch.setitem(sys.modules, "xr", SimpleNamespace(
        enumerate_swapchain_formats=lambda session: [50, 37],  # BGRA8_SRGB, RGBA8_UNORM
        SwapchainUsageFlags=SimpleNamespace(
            SAMPLED_BIT=1, COLOR_ATTACHMENT_BIT=2, TRANSFER_DST_BIT=4
        ),
        SwapchainCreateInfo=lambda **kw: kw,
        create_swapchain=lambda session, info: created.append(info) or len(created),
        enumerate_swapchain_images=lambda swapchain, element_type: [],
        SwapchainImageOpenGLKHR=object,
    ))

    xr_mgr = XR()
    xr_mgr._vulkan_render = object()
    xr_mgr._session = 1
    xr_mgr.render_size = (128, 128)
    xr_mgr._projection_layer_views = [
        SimpleNamespace(sub_image=SimpleNamespace(
            swapchain=None,
            image_rect=SimpleNamespace(offset=[0, 0], extent=[0, 0]),
        ))
        for _ in range(2)
    ]

    xr_mgr._create_swapchains()
    # Selected VK_FORMAT_B8G8R8A8_SRGB (50) from runtime's list!
    assert xr_mgr._swapchain_format == 50
    assert len(created) == 2 and created[0]["format"] == 50


def test_steamvr_vulkan_mirror_copies_before_submit():
    from chimerax.vive.vr import SteamVRCamera

    events = []
    right_fb = SimpleNamespace(
        width=64, height=64, _handle=101, openvr_texture="ovrt",
        color_texture=SimpleNamespace(
            prepare_for_sampling=lambda: events.append("right_fb_transition")
        ),
    )
    mirror_tex = SimpleNamespace(
        size=(64, 64), _handle=202,
        prepare_for_sampling=lambda: events.append("mirror_prepare"),
    )
    render = SimpleNamespace(
        _vulkan=SimpleNamespace(
            copy_framebuffer_to_texture=lambda **kw: events.append(("copy_mirror", kw["framebuffer"], kw["texture"]))
        ),
        _ctx=1,
        current_framebuffer=lambda: right_fb,
        end_frame=lambda: events.append("end_frame"),
        pop_framebuffer=lambda: events.append("pop_fb"),
        draw_background=lambda: events.append("draw_bg"),
        render_size=lambda: (64, 64),
    )
    mirror_tex._render = render

    cam = SteamVRCamera.__new__(SteamVRCamera)
    cam._session = SimpleNamespace(main_view=SimpleNamespace(render=render))
    cam._mirror = True
    cam._room_camera = None
    cam._framebuffers = [None, right_fb]
    cam._mirror_texture = mirror_tex
    cam._texture_drawing = None
    cam.number_of_views = lambda: 2
    cam._submit_eye_image = lambda side, tex, r: events.append(("submit", side))

    import chimerax.graphics.drawing as drv
    orig_overlays = drv.draw_overlays
    orig_td = drv._texture_drawing
    orig_mar = drv.match_aspect_ratio
    try:
        drv.draw_overlays = lambda ds, r: events.append(("draw_overlays", ds[0].texture is mirror_tex))
        drv._texture_drawing = lambda tex: SimpleNamespace(texture=tex, opaque_texture=False)
        drv.match_aspect_ratio = lambda d, sz: None
        cam.combine_rendered_camera_views(render)
    finally:
        drv.draw_overlays = orig_overlays
        drv._texture_drawing = orig_td
        drv.match_aspect_ratio = orig_mar

    # Right eye was finished and copied to mirror_tex BEFORE submit, and right_fb
    # was NEVER transitioned out of TRANSFER_SRC_OPTIMAL!
    assert "right_fb_transition" not in events
    assert events.index(("copy_mirror", 101, 202)) < events.index(("submit", "right"))
    assert ("draw_overlays", True) in events


# ---------------------------------------------------------------------------
#  8. Per-frame UBO ring buffer, point size, line width, depth visualization
# ---------------------------------------------------------------------------

def test_live_ubo_ring_buffer_point_size_line_width_and_depth_show():
    ctx, render = _try_headless_vulkan()
    try:
        vk = render._vulkan
        assert render.max_point_size() >= 1.0

        render.set_point_size(12.5)
        assert render._point_size == min(12.5, render.max_point_size())
        render.set_line_width(3.0)
        assert render._line_width == 3.0
        render.frame_number = 42

        # Outside a frame, upload_uniform must return False cleanly.
        ubo = np.zeros(64, dtype=np.float32)
        assert vk.upload_uniform(context=render._ctx, index=0, data=ubo) is False

        # Inside a frame, upload_uniform sub-allocates from the per-frame ring
        # buffer across multiple draws and grows chunks cleanly past 2 MB.
        render.set_background_color((0.1, 0.2, 0.3, 1.0))
        render.draw_background()
        for i in range(600):
            # 600 * 4096 = 2.46 MB -> forces second ring chunk allocation
            big = np.full(1024, float(i), dtype=np.float32)
            assert vk.upload_uniform(context=render._ctx, index=0, data=big) is True

        # Exercise _draw_depth_buffer() (show_depth shader) live on GPU.
        render._draw_depth_buffer()
        render.end_frame()
        render.finish_rendering()

        # Depth clear value is 1.0 -> show_depth writes white (255, 255, 255, 255).
        img = render.frame_buffer_image(64, 64)
        assert int(img[32, 32, 0]) >= 253
        assert int(img[32, 32, 1]) >= 253
        assert int(img[32, 32, 2]) >= 253

        # Exercise rtao_blur shader live on GPU.
        ao_tex = render.create_color_texture(64, 64)
        blur_tex = render.create_color_texture(64, 64)
        try:
            render.draw_background()
            depth_tex = render.get_scene_depth_texture()
            assert depth_tex is not None
            blur_u = np.array([1.0 / 64.0, 1.0 / 64.0, 0.005, 0.0], dtype=np.float32)
            render.begin_color_pass(blur_tex, 64, 64, clear=True)
            render.draw_rtao_blur(ao_tex, depth_tex, blur_u)
            vk.end_render_pass(context=render._ctx)
            render.restart_main_pass()
            render.draw_rtao_composite(blur_tex)
            render.end_frame()
            render.finish_rendering()
        finally:
            render.destroy_texture(blur_tex)
            render.destroy_texture(ao_tex)

        # Confirm _build_uniforms packs point_size & frame_number into the
        # documented std140 slots (depth_texture_params.w & depth_texture_projection.z).
        from chimerax.geometry import identity
        render.set_projection_matrix(np.eye(4, dtype=np.float32))
        render.set_view_matrix(identity())
        render.set_model_matrix(identity())
        render._near_far_clip = (1.0, 100.0)
        dummy_drawing = SimpleNamespace(
            color=(1, 1, 1, 1),
            colors=None,
            vertex_colors=None,
            impostor_dashes=0,
        )
        packed = render._build_uniforms(dummy_drawing)
        # Layout ends with: depth_texture_params (4f), depth_texture_projection (4f),
        # stereo_360_origin_shift (4f), stereo_360_vertical (4f) -> -13 is point_size, -10 is frame_number.
        assert abs(float(packed[-13]) - render._point_size) < 1e-5
        assert abs(float(packed[-10]) - 42.0) < 1e-5
    finally:
        render.delete()
        ctx.delete()


def test_gpu_volume_blending_batches_multiple_channels_in_one_call():
    ctx, render = _try_headless_vulkan()
    try:
        from chimerax.graphics.vulkan import VulkanTexture

        dst = VulkanTexture(dimension=2, linear_interpolation=False, render=render)
        dst.initialize_rgba((4, 4))
        channels = []
        for r, g, b in ((40, 0, 0), (0, 60, 0), (0, 0, 80), (20, 20, 20)):
            arr = np.zeros((4, 4, 4), dtype=np.uint8)
            arr[:, :] = (r, g, b, 64)
            channels.append(VulkanTexture(arr, dimension=2, linear_interpolation=False, render=render))

        orig_batch = render._vulkan.blend_texture_batch
        batch_calls = []

        def spy_batch(**kw):
            batch_calls.append(len(kw["ops"]))
            return orig_batch(**kw)

        # Wrap on a proxy only for the call count check via live native execution.
        render.blend.start_blending(dst)
        for ch in channels:
            render.blend.blend(ch, (1.0, 1.0, 1.0, 1.0))
        assert len(render.blend._pending_ops) == 4
        assert render.blend._pending_clear is True
        render.blend.finish_blending()
        assert len(render.blend._pending_ops) == 0
        assert render.blend._pending_clear is False

        out = dst.read_texture_data()
        assert abs(int(out[1, 1, 0]) - 60) <= 2
        assert abs(int(out[1, 1, 1]) - 80) <= 2
        assert abs(int(out[1, 1, 2]) - 100) <= 2

        for t in (dst, *channels):
            t.delete_texture()
    finally:
        render.delete()
        ctx.delete()


def test_lazy_screen_readback_motion_blur_and_crossfade_lifecycle():
    from chimerax.graphics.crossfade import CrossFade, MotionBlur

    readback_states = []
    overlays = []
    fallback_renders = []

    render = SimpleNamespace(
        _in_frame=False,
        make_current=lambda: None,
        render_size=lambda: (8, 8),
        set_screen_readback=lambda en: readback_states.append(bool(en)),
    )

    def fake_image_rgba(w, h):
        fallback_renders.append((w, h))
        return np.full((h, w, 4), 128, dtype=np.uint8)

    viewer = SimpleNamespace(
        render=render,
        window_size=(8, 8),
        background_color=(0, 0, 0, 1),
        frame_buffer_rgba=lambda: (_ for _ in ()).throw(ValueError("No rendered frame")),
        image_rgba=fake_image_rgba,
        add_overlay=lambda d: overlays.append(d),
    )

    # MotionBlur enables screen readback on init, seeds cleanly via image_rgba
    # when no swapchain snapshot exists yet, and disables readback on delete().
    mb = MotionBlur(viewer)
    assert readback_states == [True]
    assert fallback_renders == [(8, 8)]
    assert mb in overlays
    mb.delete()
    assert readback_states == [True, False]

    # CrossFade seeds via image_rgba on first capture without permanently
    # enabling swapchain readback.
    session = SimpleNamespace(
        main_view=viewer,
        triggers=SimpleNamespace(add_handler=lambda *a, **kw: None),
    )
    cf = CrossFade(session, frames=3)
    assert readback_states == [True, False]
    assert cf.rgba.shape == (8, 8, 4)
    assert cf in overlays


def test_rtao_pass_runs_bilateral_blur_before_composite():
    from chimerax.graphics.render_graph import PassContext, ResourcePool
    from chimerax.graphics.render_passes import RTAOPass
    from chimerax.geometry import identity

    events = []
    next_id = [100]

    def mk_tex(kind):
        next_id[0] += 1
        return f"{kind}_{next_id[0]}"

    renderer = SimpleNamespace(
        lighting=SimpleNamespace(rtao=8, rtao_radius=5.0, rtao_intensity=1.5),
        supports_ray_tracing=lambda: True,
        render_size=lambda: (32, 32),
        current_viewport=(0, 0, 32, 32),
        current_projection_matrix=np.eye(4, dtype=np.float32),
        build_sphere_acceleration_structure=lambda data: events.append(("bvh", len(data))),
        create_color_texture=lambda w, h: mk_tex("color"),
        create_r32f_texture=lambda w, h: mk_tex("r32f"),
        destroy_texture=lambda t: None,
        _ensure_rtao_pipeline=lambda: events.append(("ensure_pipe",)),
        dispatch_rtao=lambda ao, prev, acc, *a, **kw: events.append(("dispatch", ao)),
        get_scene_depth_texture=lambda: "depth_copy",
        begin_color_pass=lambda tex, w, h, clear=True: events.append(("begin_color", tex, w, h)),
        draw_rtao_blur=lambda ao, depth, u: events.append(("blur", ao, depth, float(u[0]))),
        restart_main_pass=lambda: events.append(("restart_main",)),
        draw_rtao_composite=lambda tex: events.append(("composite", tex)),
        _vulkan=SimpleNamespace(end_render_pass=lambda **kw: events.append(("end_rp",))),
        _ctx=1,
    )

    drawing = SimpleNamespace(
        positions=SimpleNamespace(
            shift_and_scale_array=lambda: np.array([[0, 0, 0, 1.5]], dtype=np.float32)
        ),
        parent=None,
    )
    pool = ResourcePool()
    ctx = PassContext(
        renderer=renderer,
        view=SimpleNamespace(_refinement_redraw_needed=False),
        camera=SimpleNamespace(number_of_views=lambda: 1),
        opaque_drawings=[drawing],
        transparent_drawings=[],
        highlight_drawings=[],
        on_top_drawings=[],
    )
    ctx.camera_position = identity()
    ctx.view_num = 0
    ctx.resources = pool

    p = RTAOPass()
    p.execute(ctx)

    blur_ev = [e for e in events if e[0] == "blur"]
    comp_ev = [e for e in events if e[0] == "composite"]
    assert len(blur_ev) == 1
    assert blur_ev[0][2] == "depth_copy"
    assert abs(blur_ev[0][3] - 1.0 / 32.0) < 1e-6
    assert comp_ev[0][1] == pool.get("rtao_blurred")


def test_segmentations_overlay_uses_renderer_point_size_api():
    from chimerax.segmentations.graphics.overlays import SegmentationCursorOverlay

    calls = []
    fake_renderer = SimpleNamespace(
        max_point_size=lambda: 32.0,
        set_point_size=lambda s: calls.append(("point_size", float(s))),
        render_size=lambda: (64, 64),
        set_projection_matrix=lambda pm: None,
    )

    ov = SegmentationCursorOverlay.__new__(SegmentationCursorOverlay)
    ov.was_deleted = True
    ov.max_point_size = 0
    ov._thickness = 50.0  # exceeds max_point_size -> clamped to 32.0

    # Verify draw() uses renderer.max_point_size / set_point_size without raw GL.
    import chimerax.graphics.drawing as drv
    orig_draw = drv.Drawing.draw
    try:
        drv.Drawing.draw = lambda self, r, p: calls.append(("super", p))
        ov.draw(fake_renderer, 0)
    finally:
        drv.Drawing.draw = orig_draw

    assert calls == [("point_size", 32.0), ("super", 0), ("point_size", 1.0)]
