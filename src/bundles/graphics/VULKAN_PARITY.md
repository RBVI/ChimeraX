# Vulkan renderer parity status

The Vulkan backend targets full feature parity with the OpenGL renderer across
Linux, Windows, and macOS (via **KosmicKrisp**, Mesa's conformant Vulkan-on-Metal
driver on Apple Silicon, with MoltenVK retained as a fallback for Intel/legacy Macs).

## Implemented

- **macOS KosmicKrisp driver migration & strict `VK_EXT_metal_objects` interop**:
  Automatic ICD discovery prefers KosmicKrisp (`libvulkan_kosmickrisp.dylib` /
  `kosmickrisp_mesa_icd.json`) on Apple Silicon with MoltenVK fallback for Intel
  Macs or explicit `CHIMERAX_VULKAN_ICD` / `VK_DRIVER_FILES` overrides. Device,
  queue, image, and VMA buffer memory creation chain the required
  `VkExportMetalObjectCreateInfoEXT` export structs, and depth texture export
  sets `VK_IMAGE_ASPECT_DEPTH_BIT` for KosmicKrisp's strict validation. Debug
  builds enable Khronos validation layers when installed on macOS as well as
  Linux/Windows.
- **Headless Vulkan (`OffScreenVulkanContext`)**: Native windowless/surfaceless
  Vulkan initialization (`headless=1`, no `VK_KHR_surface` or swapchain) wired
  into `nogui` offscreen rendering when `CHIMERAX_GRAPHICS_BACKEND=vulkan`.
- **GPU volume blending (`blendOnGpu`)**: `VulkanBlendTextures` batches 2D and
  3D multichannel volume blending into a single compute submission (`blend_texture_batch`,
  `blend_texture_2d.comp`, `blend_texture_3d.comp`) with optional 1D GPU
  colormap lookup and exact OpenGL RGB-add / Porter-Duff-alpha compositing.
- **Per-frame UBO ring buffer & lazy screen readback**: Uniform uploads
  (`_draw_single`, colormaps, volume raycasting, postprocess quads) sub-allocate
  from a persistently-mapped per-frame ring buffer with exact per-binding ranges
  (eliminating per-draw buffer allocation/update churn and shadow-vs-main UBO
  races). Swapchain readback staging buffers and copies are opt-in via
  `set_screen_readback(enabled)` (enabled automatically during `MotionBlur` and
  released on teardown; `CrossFade` seeds cleanly via offscreen capture when
  readback is disabled).
- **RTAO spatial bilateral blur & depth visualization**: Vulkan RTAO runs a
  5x5 depth-aware cross-bilateral spatial blur (`rtao_blur`) before compositing
  for full parity with Metal RTAO. `start_depth_render` and `_draw_depth_buffer`
  (`show_depth` shader) match OpenGL's depth-buffer visualization path.
- **OpenXR multi-format negotiation**: Negotiates across `R8G8B8A8_SRGB`,
  `B8G8R8A8_SRGB`, `R16G16B16A16_SFLOAT`, `R8G8B8A8_UNORM`, and
  `B8G8R8A8_UNORM` without importing PyOpenGL, using bit-preserving copies for
  same-layout targets and GPU blits for swizzled/float targets.
- **SteamVR mirror & teardown safety**: Desktop mirror copies the right-eye
  target into a dedicated texture so OpenVR's `TRANSFER_SRC_OPTIMAL` layout
  contract is never violated; backend-switch teardown skips redundant swapchain
  vsync recreation.
- **Low-level renderer & texture parity**:
  - `max_point_size()`, `set_point_size(size)` (wired to `gl_PointSize` in
    `mesh.vert` and used by `segmentations` overlays without raw GL calls), and
    dynamic `set_line_width(width)` (clamped to device `wideLines` limits).
  - `frame_number` packed into the main uniform block.
  - `blend_add(f)` via `VK_BLEND_FACTOR_CONSTANT_COLOR` + dynamic blend constants.
  - `allow_equal_depth` and `depth_invert` baked into pipeline depth compare op
    plus inverted depth clear value (`0.0`).
  - `set_depth_range(near, far)` applied to dynamic `VkViewport` minDepth/maxDepth.
  - `finish_rendering()` / `finish()` backed by `vkDeviceWaitIdle`.
  - `draw_elements(...)` backed by `vulkan_draw_indexed`.
  - `begin_pass(PassDescriptor)` honors color preservation (`clear_color=None`)
    and custom `color_texture` targets.
  - True 6-layer cubemaps (`cube_map=True`), repeat wrap mode
    (`clamp_to_edge=False`), in-place `Texture.reload_texture`, and immediate
    Vulkan deferred deletion on `Texture.delete_texture`.
- **Scene & camera parity**:
  - Per-fragment analytic clip-plane slicing on sphere and cylinder impostors
    (including inner surface rendering of sliced spheres).
  - `MotionBlur` works mid-frame without prematurely ending/presenting frames.
  - `CubeMapCamera` / `Stereo360Camera` prepare face 0's target without
    rotating scene lights before `ShadowMapPass`.
  - `LookingGlassCamera` batches all quilt tiles and blits into a single
    offscreen Vulkan submission per frame.
  - Multi-view Path Tracing and RTAO maintain independent per-view accumulation
    histories and textures for stereo and cube-map cameras.
  - Swapchain render passes (4 load/clear variants) and framebuffers are cached
    and reused across frames.

## Hardware / platform limits

- **Quad-buffered sequential stereo (shutter glasses)**: Requires an OpenGL
  quad-buffered stereo context; Vulkan and Qt do not expose a synchronized
  sequential stereo presentation mode on desktop platforms.
- **VSync on FIFO-only surfaces**: Disabling vsync requests Mailbox, then
  Immediate. On a FIFO-only surface, desktop mirroring remains limited by the
  display refresh rate.
