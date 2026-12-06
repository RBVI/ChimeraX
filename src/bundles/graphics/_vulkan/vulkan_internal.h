/*
 * Internal header shared between Vulkan .cpp files.
 * Defines state structs so all files can access their fields.
 *
 * Uses vk-bootstrap for device/swapchain setup and VMA for memory.
 * Both are included as single-header/few-file vendored libraries.
 */

#ifndef CHIMERAX_VULKAN_INTERNAL_H
#define CHIMERAX_VULKAN_INTERNAL_H

#include <vulkan/vulkan.h>
#ifdef __APPLE__
#include <vulkan/vulkan_metal.h>
#endif

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnullability-completeness"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-private-field"
#include <vk_mem_alloc.h>
#pragma GCC diagnostic pop
#pragma GCC diagnostic pop
#pragma GCC diagnostic pop

#include <vector>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <cstdint>

#include <cstdio>
#include <cstdarg>

#include <cstdlib>
#include <cstring>

// Trace logging for debugging the Vulkan backend, off unless the
// CHIMERAX_VULKAN_TRACE environment variable is set when the first trace
// point runs.  "1" writes to vulkan_trace.log in the current directory;
// any other value (except "0") is used as the log file path.  Lines also go
// to stderr, flushed one at a time so the last call before a hard crash is
// visible.
struct VkTraceState {
    bool enabled;
    FILE* file;
};

inline VkTraceState& vk_trace_state() {
    static VkTraceState state = [] {
        VkTraceState s{false, nullptr};
        const char* value = getenv("CHIMERAX_VULKAN_TRACE");
        if (value && *value && strcmp(value, "0") != 0) {
            s.enabled = true;
            s.file = fopen(strcmp(value, "1") == 0 ? "vulkan_trace.log" : value, "w");
        }
        return s;
    }();
    return state;
}

inline void vk_trace(const char* fmt, ...) {
    FILE* f = vk_trace_state().file;
    va_list ap;
    va_start(ap, fmt);
    if (f) {
        va_list ap2;
        va_copy(ap2, ap);
        vfprintf(f, fmt, ap2);
        fputc('\n', f);
        fflush(f);
        va_end(ap2);
    }
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    va_end(ap);
}

// Arguments are only evaluated when tracing is enabled.
#define VK_TRACE(...) \
    do { if (vk_trace_state().enabled) vk_trace(__VA_ARGS__); } while (0)

// Maximum frames in flight for double-buffering.
static constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 2;

// Set 0 buffer bindings (mix of UBO and SSBO; the layout below picks
// per-binding type to match the GLSL shader declarations):
//   0,1,5,6 = uniform blocks (UBO)  (6 = volume raycast params)
//   2,3,4   = readonly storage blocks (SSBO) for variable-length data
//             (multishadow matrices, AO offsets, AO neighbors).
static constexpr uint32_t MAX_UBO_BINDINGS = 7;
static constexpr uint32_t MAX_TEXTURE_BINDINGS = 8;

inline VkDescriptorType set0_descriptor_type(uint32_t binding) {
    return (binding == 2 || binding == 3 || binding == 4)
        ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}

// ---------------------------------------------------------------------------
//  Per-frame synchronisation objects and command buffer.
// ---------------------------------------------------------------------------
struct FrameData {
    VkCommandBuffer command_buffer;
    VkCommandBuffer post_rt_command_buffer;  // used after flush_gpu for post-RT work
    VkSemaphore     image_available;
    VkSemaphore     render_finished;
    VkFence         in_flight_fence;
    // True after one of this frame's two command buffers has been submitted
    // without the frame fence.  A second flush must wait before rotating back
    // to and resetting that still-in-flight buffer.
    bool            interim_submit_pending;
};

// Forward declarations so wrappers can carry a back-pointer to the context
// (used by destroy paths to defer frees onto the current frame's queue).
struct VulkanContext;

// ---------------------------------------------------------------------------
//  Vulkan buffer wrapper (vertex, index, or uniform data).
// ---------------------------------------------------------------------------
struct VulkanBuffer {
    VkBuffer      buffer;
    VmaAllocation allocation;
    VkDeviceSize  size;
};

// Per-frame persistently-mapped linear UBO arena. Eliminates thousands of
// per-draw VMA buffer allocations/destructions per frame (especially during
// multishadow passes). Reset to offset 0 at begin_frame after the frame fence.
struct UniformRingChunk {
    VulkanBuffer  buf;
    void*         mapped;
    VkDeviceSize  capacity;
    VkDeviceSize  offset;
};

struct UniformRing {
    std::vector<std::unique_ptr<UniformRingChunk>> chunks;
    size_t                                         active_chunk;
};

// Allocator-aware buffer wrapper used by vulkan_buffer.cpp. Lives here so
// the deferred-deletion queue can free it without a back-reference to the
// .cpp file. Carries the owning context so destroy_buffer can route the
// release through the right per-frame deletion queue.
struct BufferWithAllocator {
    VulkanBuffer    base;
    VmaAllocator    allocator;
    VulkanContext*  ctx;
    // True for buffers from create_mapped_buffer: Python holds the raw
    // mapped pointer, so update_buffer must never orphan/reallocate the
    // underlying VkBuffer out from under it.
    bool            persistently_mapped;
};

// Python sees monotonically increasing opaque buffer IDs, never wrapper
// addresses.  A deferred delete can free BufferWithAllocator while stale
// Python owners still retain the integer; resolving through this registry
// makes those late calls harmless and prevents allocator address reuse from
// aliasing an unrelated new buffer.
Py_ssize_t register_buffer_handle(BufferWithAllocator* buffer);
BufferWithAllocator* resolve_buffer_handle(Py_ssize_t handle,
                                           bool set_error = true);
void unregister_buffer_handle(BufferWithAllocator* buffer);

// ---------------------------------------------------------------------------
//  Vulkan texture wrapper (VkImage + VkImageView + VkSampler).
// ---------------------------------------------------------------------------
struct VulkanTexture {
    VkImage       image;
    VmaAllocation allocation;
    VkImageView   image_view;
    VkSampler     sampler;
    VkFormat      format;
    uint32_t      width;
    uint32_t      height;
    uint32_t      depth;        // 1 for 1D / 2D textures, >1 for 3D
    uint32_t      dimension;    // 1, 2, or 3
    uint32_t      layer_count;  // 1 normally, 6 for cubemaps
    VkImageLayout current_layout;
};

// All objects whose lifetime is tied to one presentation surface.  The
// active record lives in VulkanContext's traditional fields so the render
// code stays simple; inactive records live in window_swapchains and are
// moved back into those fields when that QWindow is selected again.
struct WindowSwapchainState {
    VkSurfaceKHR              surface;
    bool                      owns_surface;
    VkSwapchainKHR            swapchain;
    VkFormat                  swapchain_format;
    VkExtent2D                swapchain_extent;
    std::vector<VkImage>      swapchain_images;
    std::vector<VkImageView>  swapchain_image_views;
    std::vector<VkSemaphore>  render_finished_per_image;
    std::vector<uint8_t>      swapchain_image_used;
    std::vector<VkBuffer>     screen_readback_buffers;
    std::vector<VmaAllocation> screen_readback_allocations;
    std::vector<uint8_t>      screen_readback_valid;
    uint32_t                  last_presented_image_index;
    VulkanTexture             depth_image;
    VkRenderPass              main_render_pass;
    VkRenderPass              swapchain_render_passes[4];
    VkRenderPass              depth_only_render_pass;
    std::vector<VkFramebuffer> swapchain_framebuffers;
    VkPresentModeKHR          present_mode;
    bool                      swapchain_suboptimal;
    bool                      swapchain_abandoned;
    uint32_t                  width;
    uint32_t                  height;
};

// Device-aware texture wrapper used by vulkan_texture.cpp.
struct TextureWithDevice : VulkanTexture {
    VkDevice       device;
    VmaAllocator   allocator;
    VulkanContext* ctx;
};

// Registry of owned TextureWithDevice* wrappers so update/read/destroy can
// distinguish valid owned textures from stale or non-owning VulkanTexture*
// handles (offscreen color, scene depth wrapper, OIT textures) before
// dereferencing TextureWithDevice fields.
void register_owned_texture(TextureWithDevice* tex);
bool is_owned_texture(const void* ptr);
void unregister_owned_texture(TextureWithDevice* tex);

// Per-frame deferred-deletion queue. Populated as objects are released
// during recording, drained at begin_frame after the corresponding fence
// has signalled (i.e. the GPU is finished with that frame's commands).
struct OffscreenFramebuffer;
void destroy_offscreen_resource_internal(VulkanContext* ctx,
                                         OffscreenFramebuffer* framebuffer);
OffscreenFramebuffer* create_offscreen_framebuffer_internal(
    VulkanContext* ctx, uint32_t width, uint32_t height, bool alpha, int color_bits);
bool read_offscreen_framebuffer_internal(
    VulkanContext* ctx, OffscreenFramebuffer* fb, void* dst, Py_ssize_t dst_len);
void destroy_accel_struct_deferred(VulkanContext* ctx, void* accel_struct);
struct PendingDeletes {
    std::vector<VkFramebuffer>                    framebuffers;
    std::vector<VkRenderPass>                     render_passes;
    std::vector<VkImageView>                      image_views;
    std::vector<VkSampler>                        samplers;
    std::vector<std::pair<VkImage, VmaAllocation>> images;
    std::vector<BufferWithAllocator*>             buffers;
    std::vector<TextureWithDevice*>               textures;
    std::vector<OffscreenFramebuffer*>            offscreens;
    std::vector<void*>                            accel_structs;
};

// ---------------------------------------------------------------------------
//  Vulkan pipeline wrapper.
// ---------------------------------------------------------------------------
struct VulkanPipeline {
    VkPipeline       pipeline;
    VkPipelineLayout layout;
};

// Ray-tracing compute pipelines are device children and therefore must be
// owned by a context, not by process-global statics.  Keeping the complete
// state here also makes simultaneous/recreated contexts independent.
struct VkRtaoPipelineState {
    VkDescriptorSetLayout         set_layout;
    VkPipelineLayout              pipeline_layout;
    VkPipeline                    pipeline;
    std::vector<VkDescriptorPool> descriptor_pools[MAX_FRAMES_IN_FLIGHT];
    uint32_t                      descriptor_pool_indices[MAX_FRAMES_IN_FLIGHT];
    VkSampler                     sampler;
    bool                          compiled;
};

struct VkPathTracerPipelineState {
    VkDescriptorSetLayout         set_layout;
    VkPipelineLayout              pipeline_layout;
    VkPipeline                    pipeline;
    std::vector<VkDescriptorPool> descriptor_pools[MAX_FRAMES_IN_FLIGHT];
    uint32_t                      descriptor_pool_indices[MAX_FRAMES_IN_FLIGHT];
    VkSampler                     sampler;
    VkSampler                     nearest_sampler;
    VkBuffer                      dummy_buffer;
    VmaAllocation                 dummy_buffer_alloc;
    bool                          compiled;
};

struct VkBlendPipelineState {
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout      pipeline_layout;
    VkPipeline            pipeline;
    VkDescriptorPool      descriptor_pool;
    bool                  compiled;
};

// ---------------------------------------------------------------------------
//  Render pass state for begin_pass / end_pass tracking.
// ---------------------------------------------------------------------------
struct RenderPassState {
    VkRenderPass  render_pass;
    VkFramebuffer framebuffer;
    bool          owns_render_pass;   // true if we created it (not the swapchain pass)
    bool          owns_framebuffer;
};

// ---------------------------------------------------------------------------
//  Offscreen framebuffer used for image capture. Owns its color/depth
//  attachments and a render pass. While push_framebuffer makes one active,
//  the swapchain code path is bypassed: begin_frame skips vkAcquireNextImage
//  and end_frame skips vkQueuePresentKHR. The color image is always
//  R8G8B8A8_UNORM with TRANSFER_SRC_BIT so vulkan_read_framebuffer can copy
//  it into a staging buffer for read-back into a numpy array.
// ---------------------------------------------------------------------------
struct OffscreenFramebuffer {
    VkImage       color_image;
    VmaAllocation color_alloc;
    VkImageView   color_view;
    VkImage       depth_image;
    VmaAllocation depth_alloc;
    VkImageView   depth_view;
    VkFramebuffer framebuffer;
    VkRenderPass  render_pass;
    uint32_t      width;
    uint32_t      height;
    VkFormat      color_format;
    bool          alpha;          // false -> opaque output (alpha forced to 1)
    VkImageLayout color_layout;   // tracked across begin/end + readback
    VkImageLayout depth_layout;   // tracked across begin/end + RTAO + OIT
    VulkanTexture color_texture;  // non-owning sampleable color wrapper
};

// ---------------------------------------------------------------------------
//  Main Vulkan context — one per graphics window.
// ---------------------------------------------------------------------------
struct VulkanContext {
    // Core objects
    VkInstance       instance;
    VkPhysicalDevice physical_device;
    VkDevice         device;
    VkQueue          graphics_queue;
    VkQueue          present_queue;
    uint32_t         graphics_family;
    uint32_t         present_family;
    VkSurfaceKHR     surface;
    bool             owns_instance;
    bool             owns_surface;   // true when create_context made the surface
                                     // or ownership was explicitly transferred
    // Linux: Qt's xcb_connection_t*, used to create surfaces for further
    // QWindows.  Borrowed from Qt; never disconnected here.
    void*            xcb_connection;
    VmaAllocator     allocator;

    // Stable per-QWindow presentation state.  Switching windows moves the
    // active fields below into/out of this cache; it never recreates or
    // shows a Qt window and does not wait for the whole device.
    std::uintptr_t current_window_handle;
    std::unordered_map<std::uintptr_t, WindowSwapchainState> window_swapchains;

    // Swapchain
    VkSwapchainKHR           swapchain;
    VkFormat                 swapchain_format;
    VkExtent2D               swapchain_extent;
    // Present mode of the active swapchain.  With wait_for_vsync off,
    // swapchains prefer MAILBOX (uncapped, no tearing), then IMMEDIATE.
    VkPresentModeKHR         present_mode;
    bool                     wait_for_vsync = true;
    // Incremented by every create_swapchain, including recreations the
    // native side starts on its own (out-of-date, suboptimal, recovery after
    // a failed frame), so Python can resync its size and release texture
    // exports of the destroyed images.  See vulkan_swapchain_state.
    uint64_t                 swapchain_generation;
    std::vector<VkImage>     swapchain_images;
    std::vector<VkImageView> swapchain_image_views;
    // One render-finished semaphore per swapchain image. The semaphore
    // passed to vkQueuePresentKHR is held by the presentation engine
    // until the image is re-acquired, so reusing it from a frame slot
    // (FrameData::render_finished) trips
    // VUID-vkQueueSubmit-pSignalSemaphores-00067 when the same image
    // index is acquired multiple times in a row. Index this vector by
    // current_image_index so each present uses a semaphore tied to the
    // image being presented.
    std::vector<VkSemaphore> render_finished_per_image;

    // Per-swapchain-image flag: has this image ever been rendered to since
    // the swapchain was (re)created? A load_color render pass on a fresh
    // image must clear instead of load — the image's actual layout is
    // UNDEFINED and its contents are garbage until first use.
    std::vector<uint8_t> swapchain_image_used;

    // A host-visible snapshot is copied from each rendered swapchain image
    // before presentation.  Reading a swapchain image after presentation is
    // invalid until it is acquired again, so consumers such as motion blur
    // read these per-image buffers instead.
    std::vector<VkBuffer> screen_readback_buffers;
    std::vector<VmaAllocation> screen_readback_allocations;
    std::vector<uint8_t> screen_readback_valid;
    uint32_t last_presented_image_index;

    // Depth buffer (for the main render pass)
    VulkanTexture depth_image;

    // Reusable wrapper handed to Python by vulkan_get_depth_texture so the
    // main depth image can be bound like a texture. One per context;
    // refreshed on every call. Never routed through destroy_texture.
    VulkanTexture* depth_texture_wrapper;

    // Main render pass, cached (load_color | load_depth<<1) variants, and framebuffers
    VkRenderPass              main_render_pass;
    VkRenderPass              swapchain_render_passes[4];
    VkRenderPass              depth_only_render_pass;
    std::vector<VkFramebuffer> swapchain_framebuffers;

    // OIT (Weighted Blended Order-Independent Transparency).
    // Two color attachments: accum (RGBA16F, additive) and revealage
    // (R8, multiplicative). Shares the main depth buffer (read-only).
    VkRenderPass  oit_render_pass;
    VkFramebuffer oit_framebuffer;
    VkImage       oit_accum_image;
    VmaAllocation oit_accum_alloc;
    VkImageView   oit_accum_view;
    VkImage       oit_reveal_image;
    VmaAllocation oit_reveal_alloc;
    VkImageView   oit_reveal_view;
    VulkanTexture oit_accum_texture;   // samplable handle for composite
    VulkanTexture oit_reveal_texture;  // samplable handle for composite
    uint32_t      oit_width, oit_height;

    // Command pool and per-frame data
    VkCommandPool command_pool;
    FrameData     frames[MAX_FRAMES_IN_FLIGHT];
    uint32_t      current_frame;        // index into frames[]
    uint32_t      current_image_index;  // swapchain image acquired this frame
    bool          in_frame;
    bool          in_render_pass;

    // True between a successful vkAcquireNextImageKHR and the first queue
    // submit of the frame. Whichever submit runs first (flush_gpu or
    // end_frame) must wait on frame.image_available — otherwise GPU writes
    // to the acquired swapchain image can race the presentation engine.
    bool          image_acquired_unconsumed;

    // Set when vkAcquireNextImageKHR returns VK_SUBOPTIMAL_KHR.  MoltenVK
    // reports this when the CAMetalLayer's size no longer matches the
    // swapchain; end_frame recreates the swapchain after presenting.
    bool          swapchain_suboptimal;

    // Set when a frame that acquired a swapchain image fails before it is
    // presented.  The image stays owned by the application and the frame's
    // image_available semaphore keeps a pending signal, so begin_frame
    // rebuilds the swapchain and acquire semaphores before acquiring again.
    bool          swapchain_abandoned;

    // Snapshot of the target mode selected by begin_frame.  active_offscreen
    // can change while a command buffer is being recorded (for example when
    // a camera target is pushed), but submission must still consume and
    // present any swapchain image acquired at frame start.
    bool          frame_uses_swapchain;

    // Active render pass stack (for nested begin_pass/end_pass)
    std::vector<RenderPassState> render_pass_stack;

    // While non-null, the next frame renders to this offscreen target
    // instead of the swapchain. Set by vulkan_set_active_offscreen,
    // cleared by passing 0. begin_frame and begin_render_pass branch on this;
    // end_frame uses frame_uses_swapchain, captured by begin_frame, so a
    // mid-frame target change cannot strand an acquired image semaphore.
    OffscreenFramebuffer* active_offscreen;

    // Dummy resources written to descriptor-set bindings the shader
    // statically references but the user hasn't bound for this draw.
    // Vulkan validation requires every layout-declared binding the
    // bound pipeline references to have a valid descriptor written; if
    // a sampler/buffer slot is left unwritten, the runtime fires
    // VUID-vkCmdDrawIndexed-None-08114 even when the shader's runtime
    // path never samples from it. flush_descriptors fills any unbound
    // slot with the matching dummy below.
    struct {
        // 2D R8G8B8A8 color (samplers at set 1 bindings 0, 7)
        VkImage       tex2d_image;
        VmaAllocation tex2d_alloc;
        VkImageView   tex2d_view;
        // 3D R8G8B8A8 color (sampler3D at bindings 1, 5)
        VkImage       tex3d_image;
        VmaAllocation tex3d_alloc;
        VkImageView   tex3d_view;
        // Cube R8G8B8A8 color (samplerCube at binding 2)
        VkImage       texcube_image;
        VmaAllocation texcube_alloc;
        VkImageView   texcube_view;
        // 1D R8G8B8A8 color (sampler1D at binding 6)
        VkImage       tex1d_image;
        VmaAllocation tex1d_alloc;
        VkImageView   tex1d_view;
        // D32 depth with compare sampler (sampler2DShadow at bindings 3, 4)
        VkImage       depth_image;
        VmaAllocation depth_alloc;
        VkImageView   depth_view;
        // Two samplers: regular for color textures, shadow-compare for depth
        VkSampler     color_sampler;
        VkSampler     shadow_sampler;
        // Buffers for set-0 UBO / SSBO bindings
        VkBuffer      ubo_buffer;
        VmaAllocation ubo_alloc;
        VkBuffer      ssbo_buffer;
        VmaAllocation ssbo_alloc;
    } dummy;

    // Pipeline layout shared across all pipelines
    // (uniform buffers at set 0, textures at set 1)
    VkDescriptorSetLayout descriptor_set_layout_ubo;
    VkDescriptorSetLayout descriptor_set_layout_textures;
    VkPipelineLayout      shared_pipeline_layout;

    // Growable descriptor-pool chains, one chain per frame in flight.
    // flush_descriptors allocates a fresh pair of sets for every resource
    // state recorded into the command buffer.  Multishadow rendering can
    // multiply a large surface model into thousands of draws, so a fixed
    // per-frame pool is not sufficient.  Every pool in a frame's chain is
    // reset after that frame's fence signals.
    std::vector<VkDescriptorPool> descriptor_pools[MAX_FRAMES_IN_FLIGHT];
    uint32_t descriptor_pool_indices[MAX_FRAMES_IN_FLIGHT];

    // Per-frame deferred-deletion queues for resources released during
    // recording (framebuffers from end_render_pass, buffers/textures from
    // Python destroy calls). Drained at begin_frame after the fence wait,
    // so the GPU is guaranteed done before any vkDestroy* runs.
    PendingDeletes pending_deletes[MAX_FRAMES_IN_FLIGHT];

    // Pipeline cache for faster pipeline creation
    VkPipelineCache pipeline_cache;

    // Native wrappers handed to Python.  Python may keep them alive beyond
    // renderer teardown, so the context retains a registry and destroys any
    // stragglers before the allocator/device and shared pipeline layout.
    std::unordered_set<BufferWithAllocator*> live_buffers;
    std::unordered_set<TextureWithDevice*>   live_textures;
    std::unordered_set<VulkanPipeline*>      live_pipelines;
    std::unordered_set<OffscreenFramebuffer*> live_offscreens;

    VkRtaoPipelineState       rtao_pipeline;
    VkPathTracerPipelineState pathtracer_pipeline;
    VkBlendPipelineState      blend_2d_pipeline;
    VkBlendPipelineState      blend_3d_pipeline;
    std::unordered_set<void*> live_accel_structs;

    // Currently bound state (for deferred binding)
    VulkanBuffer*   bound_vertex_buffers[16];  // indexed by binding
    VulkanBuffer*   bound_ubo_buffers[MAX_UBO_BINDINGS];
    VkDeviceSize    bound_ubo_offsets[MAX_UBO_BINDINGS];
    VkDeviceSize    bound_ubo_ranges[MAX_UBO_BINDINGS];
    VulkanTexture*  bound_textures[MAX_TEXTURE_BINDINGS];
    bool            descriptor_dirty;

    // Size
    uint32_t width;
    uint32_t height;

    // Headless context (no window/surface/swapchain; renders to headless_target)
    bool                  headless;
    OffscreenFramebuffer* headless_target;

    // Viewport depth range (defaults to [0.0, 1.0])
    float viewport_min_depth;
    float viewport_max_depth;
    // Dynamic blend constant color (for blend_add)
    float blend_constants[4];
    // Dynamic line width (clamped to device lineWidthRange)
    float line_width;

    // Device feature flags & limits enabled/queried at creation
    bool         independent_blend_supported;
    bool         wide_lines_supported;
    float        max_line_width;
    float        max_point_size;
    VkDeviceSize min_ubo_offset_alignment;
    VkDeviceSize min_ssbo_offset_alignment;

    // Lazy screen readback toggle: avoids copying full swapchain frames to
    // host memory every frame unless a caller (MotionBlur/CrossFade/read_screen)
    // opts in.
    bool screen_readback_enabled;

    // Per-frame linear UBO ring arenas (one per frame in flight).
    UniformRing uniform_rings[MAX_FRAMES_IN_FLIGHT];

#ifdef __APPLE__
    // Dedicated VMA pool with VkExportMetalObjectCreateInfoEXT chained into
    // VkMemoryAllocateInfo so VK_EXT_metal_objects buffer exports satisfy the
    // strict Vulkan spec on KosmicKrisp and validation layers.
    VkExportMetalObjectCreateInfoEXT metal_buffer_export_info;
    VmaPool                          metal_export_buffer_pool;
#endif

    // Pending viewport/scissor state. set_viewport() can be called outside a
    // frame; the commands must only be emitted while the cmd buffer is in
    // the recording state, so we cache the values and apply them in
    // begin_frame and at the start of each render pass.
    VkViewport pending_viewport;
    VkRect2D   pending_scissor;
    bool       has_viewport;

    // Device name
    std::string device_name;

    // Cached physical-device limits exposed to Python.
    uint32_t max_3d_texture_size;

    // Ray-tracing capabilities. raytracing_supported is true only when the
    // VK_KHR_acceleration_structure + VK_KHR_ray_query extensions were
    // available *and* the matching features were enabled at device creation.
    bool raytracing_supported;

    // VkPhysicalDeviceAccelerationStructurePropertiesKHR::
    // minAccelerationStructureScratchOffsetAlignment, queried at context
    // creation when ray tracing is supported (0 otherwise). AS build
    // scratch buffers must be allocated with at least this alignment.
    uint32_t min_as_scratch_alignment;

    // VK_EXT_metal_objects interop (macOS / MoltenVK only). When true, the
    // underlying MTLDevice and MTLCommandQueue can be exported for use by
    // the _metal_rt native ray tracing module.
    bool metal_objects_supported;

    // Timeline semaphore for Vulkan ↔ Metal RT GPU-GPU synchronization.
    // flush_gpu signals with rt_sync_value; the Metal RT dispatch waits on
    // that value and signals rt_sync_value+1; end_frame waits on rt_sync_value+1.
    VkSemaphore rt_timeline_semaphore;
    uint64_t    rt_sync_value;        // monotonically increasing
    bool        rt_sync_pending;      // true when Metal RT has signalled and
                                      // the next Vulkan submit must wait

    // Function pointers for KHR_acceleration_structure / KHR_ray_query.
    // Resolved once at device creation when raytracing_supported is true.
    PFN_vkGetAccelerationStructureBuildSizesKHR    pfn_get_as_build_sizes;
    PFN_vkCreateAccelerationStructureKHR           pfn_create_as;
    PFN_vkDestroyAccelerationStructureKHR          pfn_destroy_as;
    PFN_vkCmdBuildAccelerationStructuresKHR        pfn_cmd_build_as;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_get_as_device_address;

    // Debug messenger (validation layers in debug builds)
#ifndef NDEBUG
    VkDebugUtilsMessengerEXT debug_messenger;
#endif
};

// ---------------------------------------------------------------------------
//  Helper to extract context pointer from Python keyword args.
// ---------------------------------------------------------------------------
static inline VulkanContext* get_vulkan_context(PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    static const char* kwlist[] = {"context", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &ctx_ptr))
        return nullptr;
    if (!ctx_ptr) {
        // Callers return NULL on a null context; without an exception set
        // that surfaces as a confusing SystemError instead of this message.
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return nullptr;
    }
    return reinterpret_cast<VulkanContext*>(ctx_ptr);
}

// Reset the deferred descriptor-binding state. Called when starting a new
// render pass so leftover textures/buffers from the previous pass don't
// leak into the next pass's descriptor set — relevant when a texture used
// for sampling in pass A is rendered into during pass B (otherwise the
// descriptor's recorded layout would conflict with the attachment usage).
inline void reset_descriptor_bindings(VulkanContext* ctx) {
    for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i) {
        ctx->bound_ubo_buffers[i] = nullptr;
        ctx->bound_ubo_offsets[i] = 0;
        ctx->bound_ubo_ranges[i] = 0;
    }
    for (uint32_t i = 0; i < MAX_TEXTURE_BINDINGS; ++i)
        ctx->bound_textures[i] = nullptr;
    ctx->descriptor_dirty = true;
}

// Pick the per-frame deletion slot to push a soon-to-be-released
// resource onto. The rule: associate the destroy with the most recent
// submission that could reference the resource, so the next reuse of
// that slot's fence is what gates the actual vkDestroy.
//
// Inside a frame (between begin_frame and end_frame, while recording)
// the resource may be referenced by commands we just issued, which will
// be submitted with current_frame's fence at end_frame -- queue to
// current_frame.
//
// Outside a frame (between end_frame and the next begin_frame) the most
// recently submitted slot is the one we just left, current_frame - 1.
// That slot is still in flight; queue to it so the destroy waits for
// its fence to signal at the next reuse.
//
// Without this distinction, a destroy_texture called right after
// end_frame goes onto the wrong slot's queue and gets freed while a
// descriptor set from the in-flight frame still references it.
inline uint32_t deferred_delete_slot(VulkanContext* ctx) {
    if (ctx->in_frame) {
        return ctx->current_frame;
    }
    return (ctx->current_frame + MAX_FRAMES_IN_FLIGHT - 1) % MAX_FRAMES_IN_FLIGHT;
}

inline bool is_valid_texture_handle(VulkanContext* ctx, const void* ptr) {
    if (!ptr)
        return false;
    if (is_owned_texture(ptr)) {
        if (!ctx)
            return true;
        return ctx->live_textures.count(const_cast<TextureWithDevice*>(
                   reinterpret_cast<const TextureWithDevice*>(ptr))) != 0;
    }
    if (!ctx)
        return false;
    if (ptr == ctx->depth_texture_wrapper ||
        ptr == &ctx->oit_accum_texture ||
        ptr == &ctx->oit_reveal_texture)
        return true;
    for (OffscreenFramebuffer* fb : ctx->live_offscreens) {
        if (ptr == &fb->color_texture)
            return true;
    }
    return false;
}

// Drain a per-frame pending-deletes queue. Caller must guarantee the
// corresponding frame's command buffer has finished executing on the GPU
// (e.g. via fence wait at begin_frame, or vkDeviceWaitIdle at teardown).
inline void flush_pending_deletes(VulkanContext* ctx, PendingDeletes& pd) {
    for (VkFramebuffer fb : pd.framebuffers)
        vkDestroyFramebuffer(ctx->device, fb, nullptr);
    pd.framebuffers.clear();

    for (VkRenderPass rp : pd.render_passes)
        vkDestroyRenderPass(ctx->device, rp, nullptr);
    pd.render_passes.clear();

    for (VkImageView iv : pd.image_views)
        vkDestroyImageView(ctx->device, iv, nullptr);
    pd.image_views.clear();

    for (VkSampler s : pd.samplers)
        vkDestroySampler(ctx->device, s, nullptr);
    pd.samplers.clear();

    for (auto& img : pd.images)
        vmaDestroyImage(ctx->allocator, img.first, img.second);
    pd.images.clear();

    for (BufferWithAllocator* bwa : pd.buffers) {
        vmaDestroyBuffer(bwa->allocator, bwa->base.buffer, bwa->base.allocation);
        delete bwa;
    }
    pd.buffers.clear();

    for (TextureWithDevice* tex : pd.textures) {
        vkDestroySampler(tex->device, tex->sampler, nullptr);
        vkDestroyImageView(tex->device, tex->image_view, nullptr);
        vmaDestroyImage(tex->allocator, tex->image, tex->allocation);
        delete tex;
    }
    pd.textures.clear();
    for (OffscreenFramebuffer* fb : pd.offscreens)
        destroy_offscreen_resource_internal(ctx, fb);
    pd.offscreens.clear();
    for (void* as : pd.accel_structs)
        destroy_accel_struct_deferred(ctx, as);
    pd.accel_structs.clear();
}

// Drain EVERY per-frame deletion queue. Only valid right after
// vkDeviceWaitIdle. This MUST be called before destroying long-lived
// objects that queued items may reference — queued per-pass framebuffers
// hold the swapchain / scene-depth / OIT image views as attachments, and
// letting their deferred vkDestroyFramebuffer run one or two frames
// after those views were destroyed is a use-after-free inside the driver
// (observed as a SIGBUS in MoltenVK on window resize).
inline void flush_all_pending_deletes(VulkanContext* ctx) {
    // Teardown can encounter older temporary framebuffers in a different
    // slot than their retired camera attachments. Drop all those references
    // before draining any slot's images and views.
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        auto& pd = ctx->pending_deletes[i];
        for (VkFramebuffer fb : pd.framebuffers)
            vkDestroyFramebuffer(ctx->device, fb, nullptr);
        pd.framebuffers.clear();
    }
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        flush_pending_deletes(ctx, ctx->pending_deletes[i]);
}

// ---------------------------------------------------------------------------
//  Forward declarations for internal helpers (defined in vulkan_context.cpp).
// ---------------------------------------------------------------------------
bool create_swapchain(VulkanContext* ctx, uint32_t width, uint32_t height,
                      std::string* error_message = nullptr);
void cleanup_swapchain(VulkanContext* ctx);
// End the active render pass (if any) and queue every owned per-pass
// VkRenderPass/VkFramebuffer left on render_pass_stack for deferred
// destruction. All implicit pass terminations must go through this —
// ending a pass without queueing its owned objects leaks them.
void end_active_render_pass(VulkanContext* ctx);
bool flush_frame_commands_internal(VulkanContext* ctx);
void create_depth_resources(VulkanContext* ctx);
void create_main_render_pass(VulkanContext* ctx);
bool ensure_depth_only_render_pass(VulkanContext* ctx);
void create_swapchain_framebuffers(VulkanContext* ctx);
void create_descriptor_infrastructure(VulkanContext* ctx);
VkDescriptorPool create_frame_descriptor_pool(VulkanContext* ctx);
VkShaderModule create_shader_module(VulkanContext* ctx, const uint32_t* code, size_t size);
void transition_image_layout(VkCommandBuffer cmd, VkImage image,
                             VkImageLayout old_layout, VkImageLayout new_layout,
                             VkImageAspectFlags aspect,
                             uint32_t layer_count = 1);
bool format_supports_linear_filter(VulkanContext* ctx, VkFormat format);
bool compile_compute_glsl(const char* source, const char* source_name,
                          std::vector<uint32_t>& spirv, std::string& error);
void destroy_blend_resources(VulkanContext* ctx);
void reset_uniform_ring(VulkanContext* ctx, uint32_t frame_index);
void destroy_uniform_rings(VulkanContext* ctx);
void reset_rt_descriptor_pools(VulkanContext* ctx, uint32_t frame_index);
void create_dummy_resources(VulkanContext* ctx);
void destroy_dummy_resources(VulkanContext* ctx);
void destroy_oit_resources_internal(VulkanContext* ctx);
void destroy_raytracing_resources(VulkanContext* ctx);
void destroy_offscreen_resource_internal(VulkanContext* ctx,
                                         OffscreenFramebuffer* framebuffer);
OffscreenFramebuffer* create_offscreen_framebuffer_internal(
    VulkanContext* ctx, uint32_t width, uint32_t height, bool alpha, int color_bits);
bool read_offscreen_framebuffer_internal(
    VulkanContext* ctx, OffscreenFramebuffer* fb, void* dst, Py_ssize_t dst_len);
// Fill `info` with the dummy view+sampler appropriate for set-1 binding `i`.
void dummy_image_info_for_binding(VulkanContext* ctx, uint32_t binding,
                                  VkDescriptorImageInfo& info);

#endif // CHIMERAX_VULKAN_INTERNAL_H
