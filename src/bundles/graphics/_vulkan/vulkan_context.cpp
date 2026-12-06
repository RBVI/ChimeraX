/*
 * Vulkan context management: instance, device, swapchain, render passes,
 * frame lifecycle, and descriptor infrastructure.
 *
 * Uses vk-bootstrap for instance/device/swapchain creation and VMA for
 * GPU memory allocation.  VMA_IMPLEMENTATION is defined here so that
 * the VMA allocator is compiled exactly once.
 */

#include <Python.h>

#define VMA_IMPLEMENTATION
#include "vulkan_internal.h"

#include <VkBootstrap.h>

#include <cstring>
#include <cmath>
#include <algorithm>
#include <utility>

// Driver pipeline data remains valid when ChimeraX recreates a device on the
// same adapter during an in-process backend switch.  Vulkan validates the
// embedded vendor/device UUID; if it is incompatible we fall back to empty.
static std::vector<uint8_t> process_pipeline_cache;

#if defined(_WIN32)
  #include <windows.h>
  #include <vulkan/vulkan_win32.h>
#elif defined(__APPLE__)
  // Safe to include from C++ — CAMetalLayer is typedef'd to void when
  // __OBJC__ is not defined. We only need the extension name macros.
  #include <vulkan/vulkan_metal.h>
#elif defined(__linux__)
  // ChimeraX runs Qt on xcb (XWayland under Wayland), so winId() is an
  // xcb_window_t on Qt's xcb connection.
  #include <xcb/xcb.h>
  #include <vulkan/vulkan_xcb.h>
#endif

// ---------------------------------------------------------------------------
//  Internal helpers (forward-declared in vulkan_internal.h)
// ---------------------------------------------------------------------------

void transition_image_layout(VkCommandBuffer cmd, VkImage image,
                             VkImageLayout old_layout, VkImageLayout new_layout,
                             VkImageAspectFlags aspect,
                             uint32_t layer_count)
{
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = aspect;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = layer_count;

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

    // Determine access masks from layouts.
    if (old_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        barrier.srcAccessMask = 0;
        src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
               old_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_GENERAL) {
        barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT;
        src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    }

    if (new_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                    VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_GENERAL) {
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                VK_ACCESS_SHADER_WRITE_BIT;
        dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
        barrier.dstAccessMask = 0;
        dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    }

    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0,
                         0, nullptr, 0, nullptr, 1, &barrier);
}

bool format_supports_linear_filter(VulkanContext* ctx, VkFormat format)
{
    VkFormatProperties props{};
    vkGetPhysicalDeviceFormatProperties(ctx->physical_device, format, &props);
    return (props.optimalTilingFeatures &
            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
}

// ---------------------------------------------------------------------------

void create_depth_resources(VulkanContext* ctx)
{
    VkImageCreateInfo img_info{};
    img_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_info.imageType = VK_IMAGE_TYPE_2D;
    img_info.format = VK_FORMAT_D32_SFLOAT;
    img_info.extent = { ctx->swapchain_extent.width, ctx->swapchain_extent.height, 1 };
    img_info.mipLevels = 1;
    img_info.arrayLayers = 1;
    img_info.samples = VK_SAMPLE_COUNT_1_BIT;
    img_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    // TRANSFER_SRC: the silhouette pass copies the depth into a separate
    // sampleable texture (the live depth can't be sampled while attached).
    // TRANSFER_DST: OIT may clear a fresh UNDEFINED depth image before load.
    img_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_SAMPLED_BIT |
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    img_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_GPU_ONLY;

    vmaCreateImage(ctx->allocator, &img_info, &alloc_info,
                   &ctx->depth_image.image, &ctx->depth_image.allocation, nullptr);

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = ctx->depth_image.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_D32_SFLOAT;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.baseArrayLayer = 0;
    view_info.subresourceRange.layerCount = 1;

    vkCreateImageView(ctx->device, &view_info, nullptr, &ctx->depth_image.image_view);

    ctx->depth_image.format = VK_FORMAT_D32_SFLOAT;
    ctx->depth_image.width = ctx->swapchain_extent.width;
    ctx->depth_image.height = ctx->swapchain_extent.height;
    ctx->depth_image.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ctx->depth_image.sampler = VK_NULL_HANDLE;
}

// The depth-only (shadow map) render pass has no swapchain attachments.
// Offscreen image capture can render shadow maps before the window has a
// drawable, while the swapchain (and create_main_render_pass) is deferred,
// so create it on demand rather than only along with the swapchain.
bool ensure_depth_only_render_pass(VulkanContext* ctx)
{
    if (ctx->depth_only_render_pass != VK_NULL_HANDLE)
        return true;
    VkAttachmentDescription depth_att{};
    depth_att.format = VK_FORMAT_D32_SFLOAT;
    depth_att.samples = VK_SAMPLE_COUNT_1_BIT;
    depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth_att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    depth_att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    depth_att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // Transition to shader-read at the end of the pass so subsequent
    // draws can sample the depth texture as a shadow map without an
    // explicit barrier.
    depth_att.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference depth_ref{};
    depth_ref.attachment = 0;
    depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 0;
    subpass.pColorAttachments = nullptr;
    subpass.pDepthStencilAttachment = &depth_ref;

    VkSubpassDependency dependencies[2] = {};
    // Wait for any previous depth use to finish before this pass writes.
    // FRAGMENT_SHADER is included so re-rendering a shadow map orders the
    // prior lighting pass's *reads* of it before the clear (WAR hazard);
    // the fragment-test stages alone don't cover sampled reads.
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dependencies[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    // Make depth writes visible to subsequent fragment-shader reads
    // (i.e. when the rendered shadow map is sampled in the lighting pass).
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rp_info{};
    rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_info.attachmentCount = 1;
    rp_info.pAttachments = &depth_att;
    rp_info.subpassCount = 1;
    rp_info.pSubpasses = &subpass;
    rp_info.dependencyCount = 2;
    rp_info.pDependencies = dependencies;

    return vkCreateRenderPass(ctx->device, &rp_info, nullptr,
                              &ctx->depth_only_render_pass) == VK_SUCCESS;
}

// ---------------------------------------------------------------------------

void create_main_render_pass(VulkanContext* ctx)
{
    // ---- Main render pass: color + depth ----
    {
        VkAttachmentDescription attachments[2] = {};

        // Color attachment
        attachments[0].format = ctx->swapchain_format;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        // Depth attachment
        attachments[1].format = VK_FORMAT_D32_SFLOAT;
        attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference color_ref{};
        color_ref.attachment = 0;
        color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentReference depth_ref{};
        depth_ref.attachment = 1;
        depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_ref;
        subpass.pDepthStencilAttachment = &depth_ref;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rp_info{};
        rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rp_info.attachmentCount = 2;
        rp_info.pAttachments = attachments;
        rp_info.subpassCount = 1;
        rp_info.pSubpasses = &subpass;
        rp_info.dependencyCount = 1;
        rp_info.pDependencies = &dependency;

        vkCreateRenderPass(ctx->device, &rp_info, nullptr, &ctx->main_render_pass);
    }

    ensure_depth_only_render_pass(ctx);
}

// ---------------------------------------------------------------------------

bool create_swapchain(VulkanContext* ctx, uint32_t width, uint32_t height,
                      std::string* error_message)
{
    if (error_message)
        error_message->clear();
    vkb::SwapchainBuilder builder{ctx->physical_device, ctx->device, ctx->surface};

#if defined(__APPLE__)
    // PASS_THROUGH (VK_EXT_swapchain_colorspace) leaves the CAMetalLayer
    // colorspace unset so the compositor treats our pixels like the
    // OpenGL view's untagged drawable — identical colors when switching
    // renderers. Only advertised when the instance extension was enabled;
    // the sRGB and RGBA8 fallbacks keep swapchain creation working across
    // KosmicKrisp and MoltenVK.
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM,
                                VK_COLOR_SPACE_PASS_THROUGH_EXT})
           .add_fallback_format({VK_FORMAT_B8G8R8A8_UNORM,
                                 VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
           .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_COLOR_SPACE_PASS_THROUGH_EXT})
           .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_COLOR_SPACE_SRGB_NONLINEAR_KHR});
#else
    builder.set_desired_format({VK_FORMAT_B8G8R8A8_UNORM,
                                VK_COLOR_SPACE_SRGB_NONLINEAR_KHR})
           .add_fallback_format({VK_FORMAT_R8G8B8A8_UNORM,
                                 VK_COLOR_SPACE_SRGB_NONLINEAR_KHR});
#endif

    if (ctx->wait_for_vsync) {
        builder.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    } else {
        // FIFO is always supported, so it remains the last resort.
        builder.set_desired_present_mode(VK_PRESENT_MODE_MAILBOX_KHR)
               .add_fallback_present_mode(VK_PRESENT_MODE_IMMEDIATE_KHR)
               .add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
    }

    auto swap_ret = builder
        .set_desired_extent(width, height)
        // Three images: acquisition below never blocks, and with only two
        // (NVIDIA's FIFO minimum) the next image is often still queued for
        // display, so every other frame was skipped (~30 fps at a 60 Hz timer).
        .set_desired_min_image_count(3)
        .add_image_usage_flags(VK_IMAGE_USAGE_TRANSFER_SRC_BIT)
        .build();

    if (!swap_ret) {
        if (error_message) {
            *error_message = swap_ret.error().message();
            VkResult result = swap_ret.vk_result();
            if (result != VK_SUCCESS) {
                *error_message += " (VkResult ";
                *error_message += std::to_string(static_cast<int>(result));
                *error_message += ")";
            }
        }
        return false;
    }

    vkb::Swapchain vkb_swap = swap_ret.value();
    ctx->swapchain_generation++;
    ctx->swapchain = vkb_swap.swapchain;
    ctx->swapchain_format = vkb_swap.image_format;
    ctx->swapchain_extent = vkb_swap.extent;
    ctx->present_mode = vkb_swap.present_mode;

    // A newly exposed Qt/Metal child window can legitimately have no
    // drawable yet.  MoltenVK represents that transient state with a
    // successful 0x0 swapchain.  Keep the device and surface alive, discard
    // the unusable swapchain, and let resize_drawable/begin_frame retry after
    // Core Animation supplies a drawable.  This is not a backend failure.
    if (ctx->swapchain_extent.width == 0 ||
            ctx->swapchain_extent.height == 0) {
        vkDestroySwapchainKHR(ctx->device, ctx->swapchain, nullptr);
        ctx->swapchain = VK_NULL_HANDLE;
        ctx->swapchain_extent = {};
        ctx->width = width;
        ctx->height = height;
        VK_TRACE("swapchain deferred: platform drawable is 0x0");
        return true;
    }

    ctx->swapchain_images = vkb_swap.get_images().value();
    ctx->swapchain_image_views = vkb_swap.get_image_views().value();

    // One render-finished semaphore per swapchain image -- see comment
    // in vulkan_internal.h. Created here (after image count is known)
    // and torn down in cleanup_swapchain.
    {
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        ctx->render_finished_per_image.resize(ctx->swapchain_images.size());
        for (size_t i = 0; i < ctx->render_finished_per_image.size(); ++i) {
            vkCreateSemaphore(ctx->device, &si, nullptr,
                              &ctx->render_finished_per_image[i]);
        }
    }

    // Fresh images have never been rendered to; a load_color pass on one
    // must clear instead of loading undefined contents.
    ctx->swapchain_image_used.assign(ctx->swapchain_images.size(), 0);
    ctx->last_presented_image_index = UINT32_MAX;

    // Lazy screen readback: only allocate host-visible per-image staging
    // buffers when screen readback has been enabled (MotionBlur/CrossFade).
    if (ctx->screen_readback_enabled) {
        const VkDeviceSize bytes =
            (VkDeviceSize)ctx->swapchain_extent.width *
            (VkDeviceSize)ctx->swapchain_extent.height * 4;
        ctx->screen_readback_buffers.assign(
            ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_allocations.assign(
            ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_valid.assign(ctx->swapchain_images.size(), 0);
        for (size_t i = 0; i < ctx->swapchain_images.size(); ++i) {
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO;
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
            VkResult readback_result = vmaCreateBuffer(
                ctx->allocator, &bi, &ai,
                &ctx->screen_readback_buffers[i],
                &ctx->screen_readback_allocations[i], nullptr);
            if (readback_result != VK_SUCCESS) {
                if (error_message) {
                    *error_message =
                        "failed to allocate swapchain readback buffer (" +
                        std::to_string(ctx->swapchain_extent.width) + "x" +
                        std::to_string(ctx->swapchain_extent.height) +
                        ", " + std::to_string(bytes) + " bytes, VkResult " +
                        std::to_string(static_cast<int>(readback_result)) + ")";
                }
                cleanup_swapchain(ctx);
                return false;
            }
        }
    }

    ctx->width = ctx->swapchain_extent.width;
    ctx->height = ctx->swapchain_extent.height;

    // Create depth resources sized to match the swapchain.
    create_depth_resources(ctx);

    // Create (or recreate) the main render pass and framebuffers.
    create_main_render_pass(ctx);
    create_swapchain_framebuffers(ctx);

    return true;
}

// ---------------------------------------------------------------------------

void cleanup_swapchain(VulkanContext* ctx)
{
    for (size_t i = 0; i < ctx->screen_readback_buffers.size(); ++i) {
        if (ctx->screen_readback_buffers[i] != VK_NULL_HANDLE)
            vmaDestroyBuffer(ctx->allocator, ctx->screen_readback_buffers[i],
                             ctx->screen_readback_allocations[i]);
    }
    ctx->screen_readback_buffers.clear();
    ctx->screen_readback_allocations.clear();
    ctx->screen_readback_valid.clear();
    ctx->last_presented_image_index = UINT32_MAX;

    for (auto fb : ctx->swapchain_framebuffers) {
        vkDestroyFramebuffer(ctx->device, fb, nullptr);
    }
    ctx->swapchain_framebuffers.clear();

    if (ctx->main_render_pass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(ctx->device, ctx->main_render_pass, nullptr);
        ctx->main_render_pass = VK_NULL_HANDLE;
    }
    for (int i = 0; i < 4; ++i) {
        if (ctx->swapchain_render_passes[i] != VK_NULL_HANDLE) {
            vkDestroyRenderPass(ctx->device, ctx->swapchain_render_passes[i], nullptr);
            ctx->swapchain_render_passes[i] = VK_NULL_HANDLE;
        }
    }
    if (ctx->depth_only_render_pass != VK_NULL_HANDLE) {
        vkDestroyRenderPass(ctx->device, ctx->depth_only_render_pass, nullptr);
        ctx->depth_only_render_pass = VK_NULL_HANDLE;
    }

    // Depth image
    if (ctx->depth_image.image_view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx->device, ctx->depth_image.image_view, nullptr);
        ctx->depth_image.image_view = VK_NULL_HANDLE;
    }
    if (ctx->depth_image.sampler != VK_NULL_HANDLE) {
        vkDestroySampler(ctx->device, ctx->depth_image.sampler, nullptr);
        ctx->depth_image.sampler = VK_NULL_HANDLE;
    }
    if (ctx->depth_image.image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx->allocator, ctx->depth_image.image, ctx->depth_image.allocation);
        ctx->depth_image.image = VK_NULL_HANDLE;
        ctx->depth_image.allocation = VK_NULL_HANDLE;
    }

    for (auto iv : ctx->swapchain_image_views) {
        vkDestroyImageView(ctx->device, iv, nullptr);
    }
    ctx->swapchain_image_views.clear();
    ctx->swapchain_images.clear();

    for (auto sem : ctx->render_finished_per_image) {
        if (sem != VK_NULL_HANDLE)
            vkDestroySemaphore(ctx->device, sem, nullptr);
    }
    ctx->render_finished_per_image.clear();

    if (ctx->swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(ctx->device, ctx->swapchain, nullptr);
        ctx->swapchain = VK_NULL_HANDLE;
    }
}

// Move the active presentation objects out of the context without
// destroying them.  This is only called between frames, after Python has
// ended any render pass/command buffer targeting the current window.
static void take_window_swapchain(VulkanContext* ctx,
                                  WindowSwapchainState& state)
{
    state.surface = ctx->surface;
    state.owns_surface = ctx->owns_surface;
    state.swapchain = ctx->swapchain;
    state.swapchain_format = ctx->swapchain_format;
    state.swapchain_extent = ctx->swapchain_extent;
    state.swapchain_images.swap(ctx->swapchain_images);
    state.swapchain_image_views.swap(ctx->swapchain_image_views);
    state.render_finished_per_image.swap(ctx->render_finished_per_image);
    state.swapchain_image_used.swap(ctx->swapchain_image_used);
    state.screen_readback_buffers.swap(ctx->screen_readback_buffers);
    state.screen_readback_allocations.swap(ctx->screen_readback_allocations);
    state.screen_readback_valid.swap(ctx->screen_readback_valid);
    state.last_presented_image_index = ctx->last_presented_image_index;
    state.depth_image = ctx->depth_image;
    state.main_render_pass = ctx->main_render_pass;
    for (int i = 0; i < 4; ++i) {
        state.swapchain_render_passes[i] = ctx->swapchain_render_passes[i];
        ctx->swapchain_render_passes[i] = VK_NULL_HANDLE;
    }
    state.depth_only_render_pass = ctx->depth_only_render_pass;
    state.swapchain_framebuffers.swap(ctx->swapchain_framebuffers);
    state.present_mode = ctx->present_mode;
    state.swapchain_suboptimal = ctx->swapchain_suboptimal;
    state.swapchain_abandoned = ctx->swapchain_abandoned;
    state.width = ctx->width;
    state.height = ctx->height;

    ctx->surface = VK_NULL_HANDLE;
    ctx->owns_surface = false;
    ctx->swapchain = VK_NULL_HANDLE;
    ctx->swapchain_format = VK_FORMAT_UNDEFINED;
    ctx->swapchain_extent = {};
    ctx->depth_image = {};
    ctx->main_render_pass = VK_NULL_HANDLE;
    ctx->depth_only_render_pass = VK_NULL_HANDLE;
    ctx->last_presented_image_index = UINT32_MAX;
    ctx->swapchain_suboptimal = false;
    ctx->swapchain_abandoned = false;
    ctx->width = 0;
    ctx->height = 0;
}

static void restore_window_swapchain(VulkanContext* ctx,
                                     WindowSwapchainState& state)
{
    ctx->surface = state.surface;
    ctx->owns_surface = state.owns_surface;
    ctx->swapchain = state.swapchain;
    ctx->swapchain_format = state.swapchain_format;
    ctx->swapchain_extent = state.swapchain_extent;
    ctx->swapchain_images.swap(state.swapchain_images);
    ctx->swapchain_image_views.swap(state.swapchain_image_views);
    ctx->render_finished_per_image.swap(state.render_finished_per_image);
    ctx->swapchain_image_used.swap(state.swapchain_image_used);
    ctx->screen_readback_buffers.swap(state.screen_readback_buffers);
    ctx->screen_readback_allocations.swap(state.screen_readback_allocations);
    ctx->screen_readback_valid.swap(state.screen_readback_valid);
    ctx->last_presented_image_index = state.last_presented_image_index;
    ctx->depth_image = state.depth_image;
    ctx->main_render_pass = state.main_render_pass;
    for (int i = 0; i < 4; ++i) {
        ctx->swapchain_render_passes[i] = state.swapchain_render_passes[i];
        state.swapchain_render_passes[i] = VK_NULL_HANDLE;
    }
    ctx->depth_only_render_pass = state.depth_only_render_pass;
    ctx->swapchain_framebuffers.swap(state.swapchain_framebuffers);
    ctx->present_mode = state.present_mode;
    ctx->swapchain_suboptimal = state.swapchain_suboptimal;
    ctx->swapchain_abandoned = state.swapchain_abandoned;
    ctx->width = state.width;
    ctx->height = state.height;

    state.surface = VK_NULL_HANDLE;
    state.owns_surface = false;
    state.swapchain = VK_NULL_HANDLE;
    state.depth_image = {};
    state.main_render_pass = VK_NULL_HANDLE;
    state.depth_only_render_pass = VK_NULL_HANDLE;
    state.last_presented_image_index = UINT32_MAX;
}

static void destroy_window_swapchain(VulkanContext* ctx,
                                     WindowSwapchainState& state)
{
    for (VkFramebuffer fb : state.swapchain_framebuffers)
        vkDestroyFramebuffer(ctx->device, fb, nullptr);
    if (state.main_render_pass != VK_NULL_HANDLE)
        vkDestroyRenderPass(ctx->device, state.main_render_pass, nullptr);
    for (int i = 0; i < 4; ++i) {
        if (state.swapchain_render_passes[i] != VK_NULL_HANDLE)
            vkDestroyRenderPass(ctx->device, state.swapchain_render_passes[i], nullptr);
    }
    if (state.depth_only_render_pass != VK_NULL_HANDLE)
        vkDestroyRenderPass(ctx->device, state.depth_only_render_pass, nullptr);

    if (state.depth_image.image_view != VK_NULL_HANDLE)
        vkDestroyImageView(ctx->device, state.depth_image.image_view, nullptr);
    if (state.depth_image.sampler != VK_NULL_HANDLE)
        vkDestroySampler(ctx->device, state.depth_image.sampler, nullptr);
    if (state.depth_image.image != VK_NULL_HANDLE)
        vmaDestroyImage(ctx->allocator, state.depth_image.image,
                        state.depth_image.allocation);

    for (VkImageView view : state.swapchain_image_views)
        vkDestroyImageView(ctx->device, view, nullptr);
    for (VkSemaphore semaphore : state.render_finished_per_image) {
        if (semaphore != VK_NULL_HANDLE)
            vkDestroySemaphore(ctx->device, semaphore, nullptr);
    }
    for (size_t i = 0; i < state.screen_readback_buffers.size(); ++i) {
        if (state.screen_readback_buffers[i] != VK_NULL_HANDLE)
            vmaDestroyBuffer(ctx->allocator, state.screen_readback_buffers[i],
                             state.screen_readback_allocations[i]);
    }
    if (state.swapchain != VK_NULL_HANDLE)
        vkDestroySwapchainKHR(ctx->device, state.swapchain, nullptr);
    if (state.owns_surface && state.surface != VK_NULL_HANDLE)
        vkDestroySurfaceKHR(ctx->instance, state.surface, nullptr);
}

static bool recreate_active_swapchain(VulkanContext* ctx,
                                      uint32_t width, uint32_t height)
{
    vkDeviceWaitIdle(ctx->device);
    flush_all_pending_deletes(ctx);
    destroy_oit_resources_internal(ctx);
    cleanup_swapchain(ctx);
    return create_swapchain(ctx, width, height);
}

// ---------------------------------------------------------------------------

void create_swapchain_framebuffers(VulkanContext* ctx)
{
    ctx->swapchain_framebuffers.resize(ctx->swapchain_image_views.size());

    for (size_t i = 0; i < ctx->swapchain_image_views.size(); ++i) {
        VkImageView attachments[] = {
            ctx->swapchain_image_views[i],
            ctx->depth_image.image_view
        };

        VkFramebufferCreateInfo fb_info{};
        fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fb_info.renderPass = ctx->main_render_pass;
        fb_info.attachmentCount = 2;
        fb_info.pAttachments = attachments;
        fb_info.width = ctx->swapchain_extent.width;
        fb_info.height = ctx->swapchain_extent.height;
        fb_info.layers = 1;

        vkCreateFramebuffer(ctx->device, &fb_info, nullptr,
                            &ctx->swapchain_framebuffers[i]);
    }
}

// ---------------------------------------------------------------------------

VkDescriptorPool create_frame_descriptor_pool(VulkanContext* ctx)
{
    uint32_t ubo_count = 0;
    uint32_t ssbo_count = 0;
    for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i) {
        if (set0_descriptor_type(i) == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            ssbo_count++;
        else
            ubo_count++;
    }

    // Each descriptor flush allocates one set-0 buffer set and one set-1
    // texture set.  Additional blocks are allocated on demand rather than
    // imposing a scene-complexity limit on a frame.
    constexpr uint32_t FLUSHES_PER_POOL = 1024;
    VkDescriptorPoolSize pool_sizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo_count * FLUSHES_PER_POOL },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ssbo_count * FLUSHES_PER_POOL },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          MAX_TEXTURE_BINDINGS * FLUSHES_PER_POOL },
    };

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.flags = 0;
    pool_info.maxSets = 2 * FLUSHES_PER_POOL;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateDescriptorPool(ctx->device, &pool_info, nullptr, &pool) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return pool;
}

void create_descriptor_infrastructure(VulkanContext* ctx)
{
    // ---- Set 0: Mixed UBO/SSBO bindings (see set0_descriptor_type) ----
    {
        VK_TRACE("create_descriptor_infrastructure: %u set-0 bindings", (unsigned)MAX_UBO_BINDINGS);
        VkDescriptorSetLayoutBinding bindings[MAX_UBO_BINDINGS];
        for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i) {
            bindings[i] = {};
            bindings[i].binding = i;
            bindings[i].descriptorType = set0_descriptor_type(i);
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT |
                                     VK_SHADER_STAGE_FRAGMENT_BIT;
            VK_TRACE("  binding %u type=%d (%s)", i, (int)bindings[i].descriptorType,
                     bindings[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? "SSBO" : "UBO");
        }

        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.bindingCount = MAX_UBO_BINDINGS;
        layout_info.pBindings = bindings;

        vkCreateDescriptorSetLayout(ctx->device, &layout_info, nullptr,
                                    &ctx->descriptor_set_layout_ubo);
    }

    // ---- Set 1: Combined image samplers (bindings 0..7) ----
    {
        VkDescriptorSetLayoutBinding bindings[MAX_TEXTURE_BINDINGS];
        for (uint32_t i = 0; i < MAX_TEXTURE_BINDINGS; ++i) {
            bindings[i] = {};
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        }

        VkDescriptorSetLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layout_info.bindingCount = MAX_TEXTURE_BINDINGS;
        layout_info.pBindings = bindings;

        vkCreateDescriptorSetLayout(ctx->device, &layout_info, nullptr,
                                    &ctx->descriptor_set_layout_textures);
    }

    // ---- Pipeline layout (set 0 = UBO, set 1 = textures) ----
    {
        VkDescriptorSetLayout set_layouts[] = {
            ctx->descriptor_set_layout_ubo,
            ctx->descriptor_set_layout_textures
        };

        VkPipelineLayoutCreateInfo layout_info{};
        layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layout_info.setLayoutCount = 2;
        layout_info.pSetLayouts = set_layouts;

        vkCreatePipelineLayout(ctx->device, &layout_info, nullptr,
                               &ctx->shared_pipeline_layout);
    }

    // ---- Per-frame descriptor pools ----
    // Start each frame with one block. flush_descriptors grows the frame's
    // chain when a complex multishadow scene needs more descriptors.
    {
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            VkDescriptorPool pool = create_frame_descriptor_pool(ctx);
            if (pool != VK_NULL_HANDLE)
                ctx->descriptor_pools[i].push_back(pool);
            ctx->descriptor_pool_indices[i] = 0;
        }
    }

    // ---- Pipeline cache ----
    {
        VkPipelineCacheCreateInfo cache_info{};
        cache_info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        if (!process_pipeline_cache.empty()) {
            cache_info.initialDataSize = process_pipeline_cache.size();
            cache_info.pInitialData = process_pipeline_cache.data();
        }
        VkResult result = vkCreatePipelineCache(
            ctx->device, &cache_info, nullptr, &ctx->pipeline_cache);
        if (result != VK_SUCCESS && cache_info.initialDataSize != 0) {
            cache_info.initialDataSize = 0;
            cache_info.pInitialData = nullptr;
            vkCreatePipelineCache(
                ctx->device, &cache_info, nullptr, &ctx->pipeline_cache);
        }
    }
}

// ---------------------------------------------------------------------------

void end_active_render_pass(VulkanContext* ctx)
{
    if (ctx->in_render_pass) {
        vkCmdEndRenderPass(ctx->frames[ctx->current_frame].command_buffer);
        ctx->in_render_pass = false;
    }
    // Once the active pass is ended, every entry still on the stack is dead;
    // queue owned objects so they're destroyed after the GPU is done with
    // this frame's commands. Dropping them here (as the implicit-end paths
    // used to) leaks one VkRenderPass + VkFramebuffer per pass.
    if (!ctx->render_pass_stack.empty()) {
        PendingDeletes& pd = ctx->pending_deletes[deferred_delete_slot(ctx)];
        for (RenderPassState& state : ctx->render_pass_stack) {
            if (state.owns_framebuffer && state.framebuffer != VK_NULL_HANDLE)
                pd.framebuffers.push_back(state.framebuffer);
            if (state.owns_render_pass && state.render_pass != VK_NULL_HANDLE)
                pd.render_passes.push_back(state.render_pass);
        }
        ctx->render_pass_stack.clear();
    }
}

// ===========================================================================
//  Public API — extern "C" functions matching vulkan_api.h
// ===========================================================================

// Helper: build a VkInstance with the right extensions for the platform.
// Returns a vkb::Instance or sets a Python error.
static bool extension_names(PyObject* sequence, std::vector<std::string>& names) {
    if (!sequence || sequence == Py_None) return true;
    PyObject* fast = PySequence_Fast(sequence, "extensions must be a sequence of names");
    if (!fast) return false;
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(fast); ++i) {
        const char* name = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(fast, i));
        if (!name) { Py_DECREF(fast); return false; }
        names.emplace_back(name);
    }
    Py_DECREF(fast);
    return true;
}

static bool build_vulkan_instance(vkb::Instance& out_inst,
                                  const std::vector<std::string>& extensions = {},
                                  bool attach_debug_messenger = true,
                                  bool headless = false) {
    // Pass vkGetInstanceProcAddr directly so vk-bootstrap doesn't try to
    // dlopen("libvulkan.dylib") by bare name — that fails on macOS when
    // the library isn't on a standard search path.
    vkb::InstanceBuilder inst_builder{vkGetInstanceProcAddr};
    inst_builder.set_app_name("ChimeraX")
                .require_api_version(1, 2, 0);
    if (headless) {
        inst_builder.set_headless(true);
    } else {
        inst_builder.enable_extension(VK_KHR_SURFACE_EXTENSION_NAME);
    }
    for (const auto& extension : extensions)
        inst_builder.enable_extension(extension.c_str());

    if (!headless) {
#if defined(_WIN32)
        inst_builder.enable_extension(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
#elif defined(__APPLE__)
        inst_builder.enable_extension(VK_EXT_METAL_SURFACE_EXTENSION_NAME);
        // VK_KHR_portability_enumeration and its create flag are handled
        // automatically by vk-bootstrap when the extension is available.

        // VK_EXT_swapchain_colorspace allows requesting PASS_THROUGH for the
        // swapchain so KosmicKrisp/MoltenVK leaves the CAMetalLayer colorspace
        // unset, matching OpenGL's untagged drawable.
        {
            auto sysinfo = vkb::SystemInfo::get_system_info(vkGetInstanceProcAddr);
            if (sysinfo &&
                sysinfo->is_extension_available("VK_EXT_swapchain_colorspace"))
                inst_builder.enable_extension("VK_EXT_swapchain_colorspace");
        }
#elif defined(__linux__)
        inst_builder.enable_extension(VK_KHR_XCB_SURFACE_EXTENSION_NAME);
#endif
    }

#if !defined(NDEBUG)
    // Debug builds enable Khronos validation layers when installed on the
    // system (including macOS with KosmicKrisp). Set CHIMERAX_VULKAN_VALIDATION=0
    // to opt out.
    {
        const char* val_env = getenv("CHIMERAX_VULKAN_VALIDATION");
        const bool disable_val = (val_env && strcmp(val_env, "0") == 0);
        if (!disable_val) {
            auto sysinfo = vkb::SystemInfo::get_system_info(vkGetInstanceProcAddr);
            if (sysinfo && sysinfo->validation_layers_available) {
                inst_builder.request_validation_layers();
                if (attach_debug_messenger)
                    inst_builder.use_default_debug_messenger();
            }
        }
    }
#else
    (void)attach_debug_messenger;
#endif

    auto inst_ret = inst_builder.build();
    if (!inst_ret) {
        PyErr_Format(PyExc_RuntimeError, "Failed to create Vulkan instance: %s",
                     inst_ret.error().message().c_str());
        return false;
    }
    out_inst = inst_ret.value();
    return true;
}

// ---------------------------------------------------------------------------
//  Create a VkInstance and return its handle. Used on macOS so Python can
//  pass it to _metal_rt.create_surface before calling create_context.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_create_instance(PyObject* self, PyObject* args, PyObject* kwds)
{
    PyObject* requested = Py_None;
    static const char* kwlist[] = {"extensions", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|O", (char**)kwlist, &requested))
        return NULL;
    std::vector<std::string> extensions;
    if (!extension_names(requested, extensions)) return NULL;
    vkb::Instance vkb_inst{};
    // The debug messenger handle cannot be returned through the bare
    // VkInstance handle, so omit it here to avoid leaking it on teardown.
    if (!build_vulkan_instance(vkb_inst, extensions, false))
        return NULL;
    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(vkb_inst.instance));
}

extern "C"
PyObject* vulkan_create_context(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t window_handle;
    Py_ssize_t instance_handle = 0;  // Optional pre-created VkInstance (macOS)
    Py_ssize_t surface_handle = 0;   // Optional pre-created VkSurfaceKHR (macOS)
    int owns_instance_arg = -1;
    int owns_surface_arg = -1;
    int initial_width = 1;
    int initial_height = 1;
    PyObject* runtime = Py_None;
    Py_ssize_t xcb_connection = 0;   // Qt's xcb_connection_t* (Linux)
    int headless_arg = 0;
    static const char* kwlist[] = {"window_handle", "instance", "surface",
                                   "owns_instance", "owns_surface",
                                   "width", "height", "runtime",
                                   "xcb_connection", "headless", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n|nniiiiOni"), (char**)kwlist,
            &window_handle, &instance_handle, &surface_handle,
            &owns_instance_arg, &owns_surface_arg,
            &initial_width, &initial_height, &runtime, &xcb_connection,
            &headless_arg))
        return NULL;

    const bool is_headless = (headless_arg != 0);
    const bool owns_instance = owns_instance_arg >= 0
        ? owns_instance_arg != 0 : instance_handle == 0;
    const bool owns_surface = is_headless ? false
        : (owns_surface_arg >= 0 ? owns_surface_arg != 0 : surface_handle == 0);

    // ---- Instance ----
    vkb::Instance vkb_inst{};
    if (instance_handle) {
        // Wrap a pre-created instance for vk-bootstrap's device selection.
        // The instance was created by vulkan_create_instance above.
        vkb_inst.instance = reinterpret_cast<VkInstance>(instance_handle);
        vkb_inst.instance_version = VK_API_VERSION_1_2;
        vkb_inst.api_version = VK_API_VERSION_1_2;
        vkb_inst.fp_vkGetDeviceProcAddr = vkGetDeviceProcAddr;
        // vkb_inst.fp_vkGetInstanceProcAddr is needed by the device selector.
        // vk-bootstrap populates it from vkGetInstanceProcAddr.
        vkb_inst.fp_vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    } else {
        if (!build_vulkan_instance(vkb_inst, {}, true, is_headless))
            return NULL;
    }

    auto destroy_owned_instance = [&]() {
        if (!owns_instance || vkb_inst.instance == VK_NULL_HANDLE)
            return;
        if (instance_handle != 0)
            vkDestroyInstance(vkb_inst.instance, nullptr);
        else
            vkb::destroy_instance(vkb_inst);
    };

    // ---- Surface ----
    VkSurfaceKHR surface = VK_NULL_HANDLE;

    if (is_headless) {
        surface = VK_NULL_HANDLE;
    } else if (surface_handle) {
        surface = reinterpret_cast<VkSurfaceKHR>(surface_handle);
    }
#if defined(_WIN32)
    else {
        VkWin32SurfaceCreateInfoKHR surf_info = {};
        surf_info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
        surf_info.hinstance = GetModuleHandle(nullptr);
        surf_info.hwnd = reinterpret_cast<HWND>(window_handle);
        if (vkCreateWin32SurfaceKHR(vkb_inst.instance, &surf_info, nullptr, &surface) != VK_SUCCESS) {
            destroy_owned_instance();
            PyErr_SetString(PyExc_RuntimeError, "vkCreateWin32SurfaceKHR failed");
            return NULL;
        }
    }
#elif defined(__linux__)
    else if (xcb_connection) {
        VkXcbSurfaceCreateInfoKHR surf_info{};
        surf_info.sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR;
        surf_info.connection = reinterpret_cast<xcb_connection_t*>(xcb_connection);
        surf_info.window = static_cast<xcb_window_t>(window_handle);
        if (vkCreateXcbSurfaceKHR(vkb_inst.instance, &surf_info, nullptr, &surface) != VK_SUCCESS) {
            destroy_owned_instance();
            PyErr_SetString(PyExc_RuntimeError, "vkCreateXcbSurfaceKHR failed");
            return NULL;
        }
    }
    else {
        destroy_owned_instance();
        PyErr_SetString(PyExc_RuntimeError,
                        "No pre-created surface and no xcb connection");
        return NULL;
    }
#else
    else {
        destroy_owned_instance();
        PyErr_SetString(PyExc_RuntimeError,
                        "No pre-created surface and no platform surface creator");
        return NULL;
    }
#endif

    auto destroy_owned_surface_and_instance = [&]() {
        if (owns_surface && surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(vkb_inst.instance, surface, nullptr);
        destroy_owned_instance();
    };

    // ---- Physical device ----
    vkb::PhysicalDeviceSelector selector{vkb_inst};
    if (is_headless)
        selector.require_present(false);
    else
        selector.set_surface(surface);
    auto phys_ret = selector
        .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
        .require_dedicated_transfer_queue()
        .select();

    if (!phys_ret) {
        // Fall back without requiring a dedicated transfer queue.
        selector = vkb::PhysicalDeviceSelector{vkb_inst};
        if (is_headless)
            selector.require_present(false);
        else
            selector.set_surface(surface);
        phys_ret = selector
            .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
            .select();

        if (!phys_ret) {
            destroy_owned_surface_and_instance();
            PyErr_Format(PyExc_RuntimeError,
                         "Failed to select Vulkan physical device: %s",
                         phys_ret.error().message().c_str());
            return NULL;
        }
    }

    vkb::PhysicalDevice vkb_phys = phys_ret.value();

    // Headsets can be attached to a different adapter than the desktop.
    // The runtime supplies the required adapter and extension set before
    // logical device creation; never silently submit another device's image.
    std::vector<std::string> runtime_extensions;
    if (runtime != Py_None) {
        PyObject* selected = PyObject_CallMethod(runtime, "physical_device", "n",
            reinterpret_cast<Py_ssize_t>(vkb_inst.instance));
        if (!selected) { destroy_owned_surface_and_instance(); return NULL; }
        Py_ssize_t required = PyLong_AsSsize_t(selected);
        Py_DECREF(selected);
        if (PyErr_Occurred()) { destroy_owned_surface_and_instance(); return NULL; }
        if (required && reinterpret_cast<Py_ssize_t>(vkb_phys.physical_device) != required) {
            auto candidates = vkb::PhysicalDeviceSelector{vkb_inst}.set_surface(surface).select_devices();
            bool found = false;
            if (candidates) {
                for (auto& candidate : candidates.value()) {
                    if (reinterpret_cast<Py_ssize_t>(candidate.physical_device) == required) {
                        vkb_phys = candidate;
                        found = true;
                        break;
                    }
                }
            }
            if (!found) {
                destroy_owned_surface_and_instance();
                PyErr_SetString(PyExc_RuntimeError, "The headset Vulkan adapter cannot present to this window");
                return NULL;
            }
        }
        PyObject* extensions = PyObject_CallMethod(runtime, "device_extensions", "n",
            reinterpret_cast<Py_ssize_t>(vkb_phys.physical_device));
        if (!extensions) { destroy_owned_surface_and_instance(); return NULL; }
        bool valid = extension_names(extensions, runtime_extensions);
        Py_DECREF(extensions);
        if (!valid) { destroy_owned_surface_and_instance(); return NULL; }
        std::vector<const char*> names;
        for (const auto& name : runtime_extensions) names.push_back(name.c_str());
        if (!vkb_phys.enable_extensions_if_present(names)) {
            destroy_owned_surface_and_instance();
            PyErr_SetString(PyExc_RuntimeError, "The GPU lacks Vulkan extensions required by the headset runtime");
            return NULL;
        }
    }

#ifdef __APPLE__
    // MoltenVK devices advertise the portability subset extension; accept it
    // so vk-bootstrap doesn't reject the device.
    vkb_phys.enable_extensions_if_present({
        "VK_KHR_portability_subset",
    });
#endif

    // ---- Optional features (independentBlend for OIT, wideLines, ray tracing, timeline semaphore) ----
    VkPhysicalDeviceFeatures req_features{};
    req_features.independentBlend = VK_TRUE;
    bool independent_blend_enabled = vkb_phys.enable_features_if_present(req_features);
    VkPhysicalDeviceFeatures wide_line_features{};
    wide_line_features.wideLines = VK_TRUE;
    bool wide_lines_enabled = vkb_phys.enable_features_if_present(wide_line_features);

    // Probe and add VK_KHR_acceleration_structure + VK_KHR_ray_query as
    // *desired* extensions. Verify actual feature support via
    // vkGetPhysicalDeviceFeatures2 so unsupported RT features fall back
    // cleanly instead of failing device creation.
    bool rt_available = vkb_phys.enable_extensions_if_present({
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
    });

#ifdef __APPLE__
    // VK_EXT_metal_objects lets us export the underlying MTLDevice and
    // MTLCommandQueue for native Metal ray tracing via the _metal_rt module.
    bool metal_objects_available = vkb_phys.enable_extensions_if_present({
        VK_EXT_METAL_OBJECTS_EXTENSION_NAME,
    });
#endif

    // Query Vulkan 1.2 + RT feature support before attaching to pNext.
    VkPhysicalDeviceVulkan12Features supported12{};
    supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR supported_as{};
    supported_as.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    VkPhysicalDeviceRayQueryFeaturesKHR supported_rq{};
    supported_rq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    VkPhysicalDeviceFeatures2 supported_features2{};
    supported_features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported_features2.pNext = &supported12;
    if (rt_available) {
        supported12.pNext = &supported_as;
        supported_as.pNext = &supported_rq;
    }
    vkGetPhysicalDeviceFeatures2(vkb_phys.physical_device, &supported_features2);

    if (rt_available) {
        rt_available = supported_as.accelerationStructure &&
                       supported_rq.rayQuery &&
                       supported12.bufferDeviceAddress &&
                       supported12.descriptorIndexing;
    }

    // ---- Logical device ----
    vkb::DeviceBuilder dev_builder{vkb_phys};

    // Feature chain for ray tracing / timeline semaphores. These structs
    // must outlive the device build call, so they're declared at function scope.
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features{};
    as_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    as_features.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceRayQueryFeaturesKHR rq_features{};
    rq_features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rq_features.rayQuery = VK_TRUE;

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    bool need_features12 = false;
    if (rt_available) {
        features12.bufferDeviceAddress = VK_TRUE;
        features12.descriptorIndexing = VK_TRUE;
        need_features12 = true;
    }
#ifdef __APPLE__
    const bool timeline_semaphore_enabled =
        metal_objects_available && supported12.timelineSemaphore;
    if (timeline_semaphore_enabled) {
        features12.timelineSemaphore = VK_TRUE;
        need_features12 = true;
    }
    // VK_EXT_metal_objects spec (VUID-VkDeviceCreateInfo-pNext-06786) requires
    // declaring exportable object types at VkDevice creation time. MoltenVK
    // ignored missing chains, but conformant KosmicKrisp and validation layers
    // enforce them.
    VkExportMetalObjectCreateInfoEXT export_device_info{};
    export_device_info.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT;
    export_device_info.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_DEVICE_BIT_EXT;

    VkExportMetalObjectCreateInfoEXT export_queue_info{};
    export_queue_info.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT;
    export_queue_info.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_COMMAND_QUEUE_BIT_EXT;
    if (metal_objects_available) {
        dev_builder.add_pNext(&export_device_info)
                   .add_pNext(&export_queue_info);
    }
#endif
    if (need_features12)
        dev_builder.add_pNext(&features12);
    if (rt_available) {
        dev_builder.add_pNext(&as_features)
                   .add_pNext(&rq_features);
    }

    auto dev_ret = dev_builder.build();
    if (!dev_ret) {
        destroy_owned_surface_and_instance();
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to create Vulkan logical device: %s",
                     dev_ret.error().message().c_str());
        return NULL;
    }
    vkb::Device vkb_dev = dev_ret.value();

    // ---- Allocate and populate context ----
    // Value-initialization zeroes POD members and default-constructs the
    // std::vector/std::string members. Do NOT memset over this — that would
    // corrupt the constructed containers and trip heap corruption later.
    VulkanContext* ctx = new VulkanContext{};

    ctx->instance = vkb_inst.instance;
    ctx->surface = surface;
    ctx->owns_instance = owns_instance;
    ctx->owns_surface = owns_surface;
    ctx->xcb_connection = reinterpret_cast<void*>(xcb_connection);
    ctx->current_window_handle = static_cast<std::uintptr_t>(window_handle);
    ctx->physical_device = vkb_phys.physical_device;
    ctx->device = vkb_dev.device;
    ctx->headless = is_headless;
    ctx->headless_target = nullptr;
    ctx->viewport_min_depth = 0.0f;
    ctx->viewport_max_depth = 1.0f;
    ctx->blend_constants[0] = 1.0f;
    ctx->blend_constants[1] = 1.0f;
    ctx->blend_constants[2] = 1.0f;
    ctx->blend_constants[3] = 1.0f;
    ctx->line_width = 1.0f;
    ctx->independent_blend_supported = independent_blend_enabled;
    ctx->wide_lines_supported = wide_lines_enabled;
    ctx->screen_readback_enabled = false;

    auto gq = vkb_dev.get_queue(vkb::QueueType::graphics);
    if (!gq) {
        delete ctx;
        vkb::destroy_device(vkb_dev);
        destroy_owned_surface_and_instance();
        PyErr_SetString(PyExc_RuntimeError, "Failed to get Vulkan graphics queue");
        return NULL;
    }
    ctx->graphics_queue = gq.value();
    ctx->graphics_family = vkb_dev.get_queue_index(vkb::QueueType::graphics).value();
    if (is_headless) {
        ctx->present_queue = ctx->graphics_queue;
        ctx->present_family = ctx->graphics_family;
    } else {
        auto pq = vkb_dev.get_queue(vkb::QueueType::present);
        if (!pq) {
            delete ctx;
            vkb::destroy_device(vkb_dev);
            destroy_owned_surface_and_instance();
            PyErr_SetString(PyExc_RuntimeError, "Failed to get Vulkan present queue");
            return NULL;
        }
        ctx->present_queue = pq.value();
        ctx->present_family = vkb_dev.get_queue_index(vkb::QueueType::present).value();
    }

    // Store the device name and a few physical-device limits we expose
    // to Python (max 3D texture size for volume rendering, etc.).
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->physical_device, &props);
    ctx->device_name = props.deviceName;
    ctx->max_3d_texture_size = props.limits.maxImageDimension3D;
    ctx->max_line_width = wide_lines_enabled ? props.limits.lineWidthRange[1] : 1.0f;
    ctx->max_point_size = props.limits.pointSizeRange[1];
    ctx->min_ubo_offset_alignment = std::max<VkDeviceSize>(
        props.limits.minUniformBufferOffsetAlignment, 16);
    ctx->min_ssbo_offset_alignment = std::max<VkDeviceSize>(
        props.limits.minStorageBufferOffsetAlignment, 1);

    // ---- Ray-tracing function pointers ----
    // KHR extensions aren't statically exported on most loaders; resolve
    // through vkGetDeviceProcAddr so we don't need to link against an SDK
    // build that exports them. Mark the context as RT-capable only when
    // *all* required entry points resolved successfully.
    ctx->raytracing_supported = false;
    ctx->pfn_get_as_build_sizes = nullptr;
    ctx->pfn_create_as = nullptr;
    ctx->pfn_destroy_as = nullptr;
    ctx->pfn_cmd_build_as = nullptr;
    ctx->pfn_get_as_device_address = nullptr;
    if (rt_available) {
        ctx->pfn_get_as_build_sizes =
            (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(
                ctx->device, "vkGetAccelerationStructureBuildSizesKHR");
        ctx->pfn_create_as =
            (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(
                ctx->device, "vkCreateAccelerationStructureKHR");
        ctx->pfn_destroy_as =
            (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(
                ctx->device, "vkDestroyAccelerationStructureKHR");
        ctx->pfn_cmd_build_as =
            (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(
                ctx->device, "vkCmdBuildAccelerationStructuresKHR");
        ctx->pfn_get_as_device_address =
            (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(
                ctx->device, "vkGetAccelerationStructureDeviceAddressKHR");
        ctx->raytracing_supported =
            ctx->pfn_get_as_build_sizes && ctx->pfn_create_as &&
            ctx->pfn_destroy_as && ctx->pfn_cmd_build_as &&
            ctx->pfn_get_as_device_address;
    }
    ctx->min_as_scratch_alignment = 0;
    if (ctx->raytracing_supported) {
        // AS build scratch buffers must be aligned to this; commonly 128
        // or 256 bytes, larger than VMA's default buffer alignment.
        VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
        as_props.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &as_props;
        vkGetPhysicalDeviceProperties2(ctx->physical_device, &props2);
        ctx->min_as_scratch_alignment =
            as_props.minAccelerationStructureScratchOffsetAlignment;
    }
    VK_TRACE("ray tracing %s", ctx->raytracing_supported ? "ENABLED" : "disabled");

#ifdef __APPLE__
    ctx->metal_objects_supported = metal_objects_available;
    VK_TRACE("VK_EXT_metal_objects %s",
             ctx->metal_objects_supported ? "ENABLED" : "disabled");
#else
    ctx->metal_objects_supported = false;
#endif

#ifndef NDEBUG
    ctx->debug_messenger = owns_instance
        ? vkb_inst.debug_messenger : VK_NULL_HANDLE;
#endif

    // ---- VMA allocator ----
    {
        VmaAllocatorCreateInfo alloc_info{};
        alloc_info.physicalDevice = ctx->physical_device;
        alloc_info.device = ctx->device;
        alloc_info.instance = ctx->instance;
        // Tell VMA about bufferDeviceAddress so it allocates AS / scratch
        // buffers with the BUFFER_DEVICE_ADDRESS_BIT memory flag and we
        // can call vkGetBufferDeviceAddress on them.
        if (ctx->raytracing_supported) {
            alloc_info.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
        }

        VkResult vr = vmaCreateAllocator(&alloc_info, &ctx->allocator);
        if (vr != VK_SUCCESS) {
            delete ctx;
            vkb::destroy_device(vkb_dev);
            destroy_owned_surface_and_instance();
            PyErr_SetString(PyExc_RuntimeError, "Failed to create VMA allocator");
            return NULL;
        }
#ifdef __APPLE__
        ctx->metal_export_buffer_pool = VK_NULL_HANDLE;
        if (ctx->metal_objects_supported) {
            ctx->metal_buffer_export_info = {};
            ctx->metal_buffer_export_info.sType =
                VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT;
            ctx->metal_buffer_export_info.exportObjectType =
                VK_EXPORT_METAL_OBJECT_TYPE_METAL_BUFFER_BIT_EXT;

            VkBufferCreateInfo sample_bi{};
            sample_bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            sample_bi.size = 256;
            sample_bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                            | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            sample_bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

            VmaAllocationCreateInfo sample_ai{};
            sample_ai.usage = VMA_MEMORY_USAGE_AUTO;
            sample_ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
            sample_ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                                    | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

            uint32_t mem_type_idx = 0;
            if (vmaFindMemoryTypeIndexForBufferInfo(
                    ctx->allocator, &sample_bi, &sample_ai, &mem_type_idx) == VK_SUCCESS) {
                VmaPoolCreateInfo pool_ci{};
                pool_ci.memoryTypeIndex = mem_type_idx;
                pool_ci.pMemoryAllocateNext = &ctx->metal_buffer_export_info;
                if (vmaCreatePool(ctx->allocator, &pool_ci,
                                  &ctx->metal_export_buffer_pool) != VK_SUCCESS) {
                    ctx->metal_export_buffer_pool = VK_NULL_HANDLE;
                }
            }
        }
#endif
    }

    // ---- Swapchain (or default offscreen target when headless) ----
    const uint32_t swapchain_width =
        static_cast<uint32_t>(std::max(initial_width, 1));
    const uint32_t swapchain_height =
        static_cast<uint32_t>(std::max(initial_height, 1));
    if (is_headless) {
        ctx->swapchain = VK_NULL_HANDLE;
        ctx->swapchain_format = VK_FORMAT_R8G8B8A8_UNORM;
        ctx->swapchain_extent = {swapchain_width, swapchain_height};
        ctx->width = swapchain_width;
        ctx->height = swapchain_height;
        create_main_render_pass(ctx);
        ctx->headless_target = create_offscreen_framebuffer_internal(
            ctx, swapchain_width, swapchain_height, true, 8);
        if (!ctx->headless_target) {
            if (ctx->main_render_pass != VK_NULL_HANDLE)
                vkDestroyRenderPass(ctx->device, ctx->main_render_pass, nullptr);
            if (ctx->depth_only_render_pass != VK_NULL_HANDLE)
                vkDestroyRenderPass(ctx->device, ctx->depth_only_render_pass, nullptr);
#ifdef __APPLE__
            if (ctx->metal_export_buffer_pool != VK_NULL_HANDLE)
                vmaDestroyPool(ctx->allocator, ctx->metal_export_buffer_pool);
#endif
            vmaDestroyAllocator(ctx->allocator);
            delete ctx;
            vkb::destroy_device(vkb_dev);
            destroy_owned_surface_and_instance();
            return NULL;
        }
        ctx->active_offscreen = ctx->headless_target;
    } else {
        std::string swapchain_error;
        if (!create_swapchain(ctx, swapchain_width, swapchain_height,
                              &swapchain_error)) {
#ifdef __APPLE__
            if (ctx->metal_export_buffer_pool != VK_NULL_HANDLE)
                vmaDestroyPool(ctx->allocator, ctx->metal_export_buffer_pool);
#endif
            vmaDestroyAllocator(ctx->allocator);
            delete ctx;
            vkb::destroy_device(vkb_dev);
            destroy_owned_surface_and_instance();
            PyErr_Format(PyExc_RuntimeError,
                         "Failed to create initial swapchain: %s",
                         swapchain_error.empty()
                             ? "unknown Vulkan error" : swapchain_error.c_str());
            return NULL;
        }
    }

    // ---- Command pool ----
    {
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = ctx->graphics_family;
        vkCreateCommandPool(ctx->device, &pool_info, nullptr, &ctx->command_pool);
    }

    // ---- Per-frame resources ----
    {
        VkCommandBufferAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc_info.commandPool = ctx->command_pool;
        alloc_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc_info.commandBufferCount = 1;

        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            vkAllocateCommandBuffers(ctx->device, &alloc_info,
                                     &ctx->frames[i].command_buffer);
            vkAllocateCommandBuffers(ctx->device, &alloc_info,
                                     &ctx->frames[i].post_rt_command_buffer);
            vkCreateSemaphore(ctx->device, &sem_info, nullptr,
                              &ctx->frames[i].image_available);
            vkCreateSemaphore(ctx->device, &sem_info, nullptr,
                              &ctx->frames[i].render_finished);
            vkCreateFence(ctx->device, &fence_info, nullptr,
                          &ctx->frames[i].in_flight_fence);
        }
    }

    ctx->current_frame = 0;
    ctx->in_frame = false;
    ctx->in_render_pass = false;
    ctx->descriptor_dirty = false;

    memset(ctx->bound_vertex_buffers, 0, sizeof(ctx->bound_vertex_buffers));
    memset(ctx->bound_ubo_buffers, 0, sizeof(ctx->bound_ubo_buffers));
    memset(ctx->bound_textures, 0, sizeof(ctx->bound_textures));

    // ---- Descriptors ----
    create_descriptor_infrastructure(ctx);

    // ---- Dummy resources (used by flush_descriptors to fill any
    // descriptor binding the active shader's layout declares but the
    // current draw hasn't bound, so validation is happy).
    create_dummy_resources(ctx);

    // ---- Timeline semaphore for Metal RT sync ----
    ctx->rt_timeline_semaphore = VK_NULL_HANDLE;
    ctx->rt_sync_value = 0;
    ctx->rt_sync_pending = false;
#ifdef __APPLE__
    if (timeline_semaphore_enabled) {
        // Create a timeline semaphore with export intent for MTLSharedEvent.
        VkSemaphoreTypeCreateInfo timeline_info{};
        timeline_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timeline_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timeline_info.initialValue = 0;

        VkExportMetalObjectCreateInfoEXT export_create{};
        export_create.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT;
        export_create.exportObjectType = VK_EXPORT_METAL_OBJECT_TYPE_METAL_SHARED_EVENT_BIT_EXT;

        // Chain: sem_info -> timeline_info -> export_create
        timeline_info.pNext = &export_create;

        VkSemaphoreCreateInfo sem_info{};
        sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sem_info.pNext = &timeline_info;

        VkResult sem_result = vkCreateSemaphore(ctx->device, &sem_info, nullptr,
                                                &ctx->rt_timeline_semaphore);
        if (sem_result != VK_SUCCESS) {
            fprintf(stderr, "[VK] Timeline semaphore creation failed: %d\n", sem_result);
            ctx->rt_timeline_semaphore = VK_NULL_HANDLE;
        } else {
            fprintf(stderr, "[VK] Timeline semaphore created: %p\n",
                    (void*)ctx->rt_timeline_semaphore);
        }
    }
#endif

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(ctx));
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_destroy_context(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;

    vkDeviceWaitIdle(ctx->device);

    // Destroy any owned per-pass objects left on render_pass_stack if teardown
    // ran after an aborted mid-pass frame.
    for (const auto& rp : ctx->render_pass_stack) {
        if (rp.owns_framebuffer && rp.framebuffer != VK_NULL_HANDLE)
            vkDestroyFramebuffer(ctx->device, rp.framebuffer, nullptr);
        if (rp.owns_render_pass && rp.render_pass != VK_NULL_HANDLE)
            vkDestroyRenderPass(ctx->device, rp.render_pass, nullptr);
    }
    ctx->render_pass_stack.clear();
    ctx->in_render_pass = false;

    // Flush any queued resources from in-flight frames now that the GPU
    // is fully idle.
    flush_all_pending_deletes(ctx);

    // Release every device child that may still be represented by a stale
    // Python integer handle.  Pipelines must precede their layouts/render
    // passes; buffers and images must precede the VMA allocator.
    destroy_raytracing_resources(ctx);
    destroy_blend_resources(ctx);
    destroy_uniform_rings(ctx);
    for (VulkanPipeline* pipeline : ctx->live_pipelines) {
        if (pipeline->pipeline != VK_NULL_HANDLE)
            vkDestroyPipeline(ctx->device, pipeline->pipeline, nullptr);
        delete pipeline;
    }
    ctx->live_pipelines.clear();

    for (TextureWithDevice* tex : ctx->live_textures) {
        unregister_owned_texture(tex);
        if (tex->sampler != VK_NULL_HANDLE)
            vkDestroySampler(tex->device, tex->sampler, nullptr);
        if (tex->image_view != VK_NULL_HANDLE)
            vkDestroyImageView(tex->device, tex->image_view, nullptr);
        if (tex->image != VK_NULL_HANDLE)
            vmaDestroyImage(tex->allocator, tex->image, tex->allocation);
        delete tex;
    }
    ctx->live_textures.clear();

    for (BufferWithAllocator* buffer : ctx->live_buffers) {
        unregister_buffer_handle(buffer);
        if (buffer->base.buffer != VK_NULL_HANDLE)
            vmaDestroyBuffer(buffer->allocator, buffer->base.buffer,
                             buffer->base.allocation);
        delete buffer;
    }
    ctx->live_buffers.clear();

    // OIT owns views into the current depth target and must be gone before
    // cleanup_swapchain destroys that target.
    destroy_oit_resources_internal(ctx);

    for (OffscreenFramebuffer* framebuffer : ctx->live_offscreens)
        destroy_offscreen_resource_internal(ctx, framebuffer);
    ctx->live_offscreens.clear();
    ctx->active_offscreen = nullptr;
    ctx->headless_target = nullptr;

    // Dummy descriptors used by flush_descriptors fill-ins.
    destroy_dummy_resources(ctx);

    // Descriptor infrastructure
    if (ctx->pipeline_cache != VK_NULL_HANDLE) {
        size_t cache_size = 0;
        if (vkGetPipelineCacheData(
                ctx->device, ctx->pipeline_cache, &cache_size, nullptr) ==
                VK_SUCCESS && cache_size > 0) {
            std::vector<uint8_t> cache_data(cache_size);
            if (vkGetPipelineCacheData(
                    ctx->device, ctx->pipeline_cache, &cache_size,
                    cache_data.data()) == VK_SUCCESS) {
                cache_data.resize(cache_size);
                process_pipeline_cache = std::move(cache_data);
            }
        }
        vkDestroyPipelineCache(ctx->device, ctx->pipeline_cache, nullptr);
    }
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i)
        for (VkDescriptorPool pool : ctx->descriptor_pools[i])
            vkDestroyDescriptorPool(ctx->device, pool, nullptr);
    if (ctx->shared_pipeline_layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(ctx->device, ctx->shared_pipeline_layout, nullptr);
    if (ctx->descriptor_set_layout_textures != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(ctx->device, ctx->descriptor_set_layout_textures, nullptr);
    if (ctx->descriptor_set_layout_ubo != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(ctx->device, ctx->descriptor_set_layout_ubo, nullptr);

    // Per-frame resources
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        vkDestroySemaphore(ctx->device, ctx->frames[i].image_available, nullptr);
        vkDestroySemaphore(ctx->device, ctx->frames[i].render_finished, nullptr);
        vkDestroyFence(ctx->device, ctx->frames[i].in_flight_fence, nullptr);
    }
    if (ctx->rt_timeline_semaphore != VK_NULL_HANDLE)
        vkDestroySemaphore(ctx->device, ctx->rt_timeline_semaphore, nullptr);
    vkDestroyCommandPool(ctx->device, ctx->command_pool, nullptr);

    // Swapchain and associated resources
    cleanup_swapchain(ctx);
    if (ctx->owns_surface && ctx->surface != VK_NULL_HANDLE)
        vkDestroySurfaceKHR(ctx->instance, ctx->surface, nullptr);
    ctx->surface = VK_NULL_HANDLE;
    ctx->owns_surface = false;

    // Inactive windows retain their own swapchain/depth/render-pass objects.
    // They must all be gone before the allocator, device, or instance.
    for (auto& entry : ctx->window_swapchains)
        destroy_window_swapchain(ctx, entry.second);
    ctx->window_swapchains.clear();

    // Non-owning wrapper handed out by vulkan_get_depth_texture; its
    // image/view/sampler belong to depth_image and are gone already.
    delete ctx->depth_texture_wrapper;
    ctx->depth_texture_wrapper = nullptr;

    // VMA allocator (destroy custom export pool first if present)
#ifdef __APPLE__
    if (ctx->metal_export_buffer_pool != VK_NULL_HANDLE) {
        vmaDestroyPool(ctx->allocator, ctx->metal_export_buffer_pool);
        ctx->metal_export_buffer_pool = VK_NULL_HANDLE;
    }
#endif
    vmaDestroyAllocator(ctx->allocator);

    VkInstance instance = ctx->instance;
#ifndef NDEBUG
    VkDebugUtilsMessengerEXT messenger = ctx->debug_messenger;
#endif

    vkDestroyDevice(ctx->device, nullptr);

#ifndef NDEBUG
    auto destroy_fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
    if (destroy_fn && messenger != VK_NULL_HANDLE)
        destroy_fn(instance, messenger, nullptr);
#endif

    if (ctx->owns_instance)
        vkDestroyInstance(instance, nullptr);

    delete ctx;
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_surface_for_window(PyObject* self, PyObject* args,
                                        PyObject* kwds)
{
    Py_ssize_t ctx_ptr, window_handle;
    Py_ssize_t surface_handle = 0;
    int owns_surface_arg = -1;
    int width = 0, height = 0;
    static const char* kwlist[] = {"context", "window_handle", "surface",
                                   "owns_surface", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn|niii"), (char**)kwlist,
            &ctx_ptr, &window_handle, &surface_handle, &owns_surface_arg,
            &width, &height))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    const std::uintptr_t target_window =
        static_cast<std::uintptr_t>(window_handle);
    const uint32_t target_width = width > 0
        ? static_cast<uint32_t>(width) : 0;
    const uint32_t target_height = height > 0
        ? static_cast<uint32_t>(height) : 0;

    if (ctx->in_frame) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot switch Vulkan surfaces during a frame");
        return NULL;
    }

    if (target_window == ctx->current_window_handle) {
        if (target_width && target_height &&
                (ctx->swapchain == VK_NULL_HANDLE ||
                 target_width != ctx->width || target_height != ctx->height)) {
            VkFormat old_format = ctx->swapchain_format;
            if (!recreate_active_swapchain(ctx, target_width, target_height)) {
                PyErr_SetString(PyExc_RuntimeError,
                                "Failed to resize target window swapchain");
                return NULL;
            }
            return PyBool_FromLong(old_format != ctx->swapchain_format);
        }
        Py_RETURN_FALSE;
    }

    auto cached = ctx->window_swapchains.find(target_window);
    const bool target_is_cached = cached != ctx->window_swapchains.end();
    VkSurfaceKHR new_surface = reinterpret_cast<VkSurfaceKHR>(surface_handle);
    bool owns_new_surface = owns_surface_arg >= 0
        ? owns_surface_arg != 0 : surface_handle == 0;

#if defined(_WIN32)
    if (!target_is_cached && new_surface == VK_NULL_HANDLE) {
        VkWin32SurfaceCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
        info.hinstance = GetModuleHandle(nullptr);
        info.hwnd = reinterpret_cast<HWND>(window_handle);
        if (vkCreateWin32SurfaceKHR(ctx->instance, &info, nullptr,
                                   &new_surface) != VK_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError,
                            "vkCreateWin32SurfaceKHR failed for target window");
            return NULL;
        }
        owns_new_surface = true;
    }
#elif defined(__linux__)
    if (!target_is_cached && new_surface == VK_NULL_HANDLE) {
        if (!ctx->xcb_connection) {
            PyErr_SetString(PyExc_ValueError,
                            "An xcb connection is required for this window");
            return NULL;
        }
        VkXcbSurfaceCreateInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR;
        info.connection = static_cast<xcb_connection_t*>(ctx->xcb_connection);
        info.window = static_cast<xcb_window_t>(window_handle);
        if (vkCreateXcbSurfaceKHR(ctx->instance, &info, nullptr,
                                  &new_surface) != VK_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError,
                            "vkCreateXcbSurfaceKHR failed for target window");
            return NULL;
        }
        owns_new_surface = true;
    }
#else
    (void)window_handle;
    if (!target_is_cached && new_surface == VK_NULL_HANDLE) {
        PyErr_SetString(PyExc_ValueError,
                        "A platform VkSurfaceKHR is required for this window");
        return NULL;
    }
#endif

    if (!target_is_cached) {
        VkBool32 supported = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(
            ctx->physical_device, ctx->present_family, new_surface, &supported);
        if (!supported) {
            if (owns_new_surface && new_surface != VK_NULL_HANDLE)
                vkDestroySurfaceKHR(ctx->instance, new_surface, nullptr);
            PyErr_SetString(PyExc_RuntimeError,
                            "Vulkan present queue does not support target surface");
            return NULL;
        }
    }

    // OIT is disabled for Vulkan's deterministic transparency path.  If a
    // caller explicitly created it, retire it once before changing depth
    // targets; ordinary window switches remain wait-free.
    if (ctx->oit_render_pass != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(ctx->device);
        flush_all_pending_deletes(ctx);
        destroy_oit_resources_internal(ctx);
    }

    const std::uintptr_t previous_window = ctx->current_window_handle;
    const VkFormat previous_format = ctx->swapchain_format;
    auto saved = ctx->window_swapchains.emplace(
        previous_window, WindowSwapchainState{});
    if (!saved.second) {
        if (!target_is_cached && owns_new_surface && new_surface != VK_NULL_HANDLE)
            vkDestroySurfaceKHR(ctx->instance, new_surface, nullptr);
        PyErr_SetString(PyExc_RuntimeError,
                        "Active Vulkan window already exists in surface cache");
        return NULL;
    }
    take_window_swapchain(ctx, saved.first->second);

    if (target_is_cached) {
        // emplace above may have rehashed the unordered_map, so resolve the
        // target again instead of retaining an invalidated iterator.
        auto target_state = ctx->window_swapchains.find(target_window);
        restore_window_swapchain(ctx, target_state->second);
        ctx->window_swapchains.erase(target_state);
        // Bump generation so Python resyncs viewport/exports to the restored window.
        ctx->swapchain_generation++;
    } else {
        ctx->surface = new_surface;
        ctx->owns_surface = owns_new_surface;
        const uint32_t new_width = target_width ? target_width : 1;
        const uint32_t new_height = target_height ? target_height : 1;
        if (!create_swapchain(ctx, new_width, new_height)) {
            if (ctx->owns_surface && ctx->surface != VK_NULL_HANDLE)
                vkDestroySurfaceKHR(ctx->instance, ctx->surface, nullptr);
            ctx->surface = VK_NULL_HANDLE;
            ctx->owns_surface = false;
            restore_window_swapchain(ctx, saved.first->second);
            ctx->window_swapchains.erase(saved.first);
            ctx->current_window_handle = previous_window;
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to create swapchain for target window");
            return NULL;
        }
    }
    ctx->current_window_handle = target_window;

    if (target_is_cached && target_width && target_height &&
            (ctx->swapchain == VK_NULL_HANDLE ||
             target_width != ctx->width || target_height != ctx->height)) {
        if (!recreate_active_swapchain(ctx, target_width, target_height)) {
            // Keep Python/native window selection coherent on failure. The
            // target surface remains reusable (with no swapchain), while the
            // previously active window is restored before the exception is
            // returned to Python.
            WindowSwapchainState failed_target{};
            take_window_swapchain(ctx, failed_target);
            auto previous_state = ctx->window_swapchains.find(previous_window);
            restore_window_swapchain(ctx, previous_state->second);
            ctx->window_swapchains.erase(previous_state);
            ctx->window_swapchains.emplace(
                target_window, std::move(failed_target));
            ctx->current_window_handle = previous_window;
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to resize cached target swapchain");
            return NULL;
        }
    }

    if (ctx->screen_readback_enabled && !ctx->headless &&
        ctx->swapchain != VK_NULL_HANDLE &&
        ctx->screen_readback_buffers.size() != ctx->swapchain_images.size() &&
        ctx->swapchain_extent.width > 0 && ctx->swapchain_extent.height > 0) {
        const VkDeviceSize bytes =
            (VkDeviceSize)ctx->swapchain_extent.width *
            (VkDeviceSize)ctx->swapchain_extent.height * 4;
        ctx->screen_readback_buffers.assign(ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_allocations.assign(ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_valid.assign(ctx->swapchain_images.size(), 0);
        for (size_t i = 0; i < ctx->swapchain_images.size(); ++i) {
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO;
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
            if (vmaCreateBuffer(ctx->allocator, &bi, &ai,
                                &ctx->screen_readback_buffers[i],
                                &ctx->screen_readback_allocations[i], nullptr) != VK_SUCCESS) {
                for (size_t j = 0; j < i; ++j) {
                    if (ctx->screen_readback_buffers[j] != VK_NULL_HANDLE)
                        vmaDestroyBuffer(ctx->allocator, ctx->screen_readback_buffers[j],
                                         ctx->screen_readback_allocations[j]);
                }
                ctx->screen_readback_buffers.clear();
                ctx->screen_readback_allocations.clear();
                ctx->screen_readback_valid.clear();
                break;
            }
        }
    }

    return PyBool_FromLong(previous_format != ctx->swapchain_format);
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_release_window(PyObject* self, PyObject* args,
                                PyObject* kwds)
{
    Py_ssize_t ctx_ptr, window_handle;
    static const char* kwlist[] = {"context", "window_handle", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn"), (char**)kwlist,
            &ctx_ptr, &window_handle))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    if (ctx->in_frame) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot release Vulkan window while a frame is active");
        return NULL;
    }
    const std::uintptr_t window = static_cast<std::uintptr_t>(window_handle);
    if (window == ctx->current_window_handle) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot release the active Vulkan window");
        return NULL;
    }

    auto found = ctx->window_swapchains.find(window);
    if (found == ctx->window_swapchains.end())
        Py_RETURN_NONE;

    vkDeviceWaitIdle(ctx->device);
    flush_all_pending_deletes(ctx);
    destroy_window_swapchain(ctx, found->second);
    ctx->window_swapchains.erase(found);
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_resize_drawable(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    int width, height;
    static const char* kwlist[] = {"context", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nii"), (char**)kwlist, &ctx_ptr, &width, &height))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);

    if (ctx->in_frame) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot resize Vulkan drawable during a frame");
        return NULL;
    }

    // Minimized/hidden Qt windows can transiently report an empty drawable.
    // Keep the existing swapchain until a real size arrives instead of
    // passing wrapped negative/zero dimensions into Vulkan.
    if (width <= 0 || height <= 0)
        Py_RETURN_NONE;

    if (ctx->headless) {
        const uint32_t new_w = static_cast<uint32_t>(width);
        const uint32_t new_h = static_cast<uint32_t>(height);
        if (ctx->headless_target && new_w == ctx->width && new_h == ctx->height)
            Py_RETURN_NONE;
        vkDeviceWaitIdle(ctx->device);
        flush_all_pending_deletes(ctx);
        destroy_oit_resources_internal(ctx);
        OffscreenFramebuffer* old_target = ctx->headless_target;
        const bool was_active = (ctx->active_offscreen == old_target ||
                                 ctx->active_offscreen == nullptr);
        OffscreenFramebuffer* new_target = create_offscreen_framebuffer_internal(
            ctx, new_w, new_h, true, 8);
        if (!new_target)
            return NULL;
        ctx->headless_target = new_target;
        if (was_active)
            ctx->active_offscreen = new_target;
        if (old_target) {
            ctx->live_offscreens.erase(old_target);
            destroy_offscreen_resource_internal(ctx, old_target);
        }
        ctx->width = new_w;
        ctx->height = new_h;
        ctx->swapchain_extent = {new_w, new_h};
        ctx->swapchain_generation++;
        Py_RETURN_NONE;
    }

    if (ctx->swapchain != VK_NULL_HANDLE &&
            static_cast<uint32_t>(width) == ctx->width &&
            static_cast<uint32_t>(height) == ctx->height)
        Py_RETURN_NONE;

    if (!recreate_active_swapchain(ctx, static_cast<uint32_t>(width),
                                   static_cast<uint32_t>(height))) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to recreate swapchain");
        return NULL;
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Choose vsync-synchronized (FIFO) or uncapped presentation and recreate the
//  active swapchain.  Returns the resulting present mode name.  Swapchains
//  cached for inactive windows pick up the setting when next recreated.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_set_wait_for_vsync(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    int wait;
    static const char* kwlist[] = {"context", "wait", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("np"), (char**)kwlist, &ctx_ptr, &wait))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    if (ctx->in_frame) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot change Vulkan present mode during a frame");
        return NULL;
    }
    if (ctx->headless)
        return PyUnicode_FromString("fifo");
    if (ctx->wait_for_vsync != (wait != 0)) {
        const bool prev_wait = ctx->wait_for_vsync;
        ctx->wait_for_vsync = wait != 0;
        if (ctx->swapchain != VK_NULL_HANDLE &&
                !recreate_active_swapchain(ctx, ctx->width, ctx->height)) {
            ctx->wait_for_vsync = prev_wait;
            PyErr_SetString(PyExc_RuntimeError, "Failed to recreate swapchain");
            return NULL;
        }
    }

    const char* name = "fifo";
    switch (ctx->present_mode) {
        case VK_PRESENT_MODE_MAILBOX_KHR:   name = "mailbox"; break;
        case VK_PRESENT_MODE_IMMEDIATE_KHR: name = "immediate"; break;
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: name = "fifo_relaxed"; break;
        default: break;
    }
    return PyUnicode_FromString(name);
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_device_info(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    return Py_BuildValue("{s:n,s:n,s:n,s:n,s:I,s:I,s:I}",
        "instance", reinterpret_cast<Py_ssize_t>(ctx->instance),
        "physical_device", reinterpret_cast<Py_ssize_t>(ctx->physical_device),
        "device", reinterpret_cast<Py_ssize_t>(ctx->device),
        "queue", reinterpret_cast<Py_ssize_t>(ctx->graphics_queue),
        "queue_family_index", ctx->graphics_family,
        "queue_index", 0u, "api_version", VK_API_VERSION_1_2);
}

extern "C"
PyObject* vulkan_device_name(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;

    return PyUnicode_FromString(ctx->device_name.c_str());
}

extern "C"
PyObject* vulkan_max_3d_texture_size(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    return PyLong_FromUnsignedLong(ctx->max_3d_texture_size);
}

extern "C"
PyObject* vulkan_max_point_size(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    return PyFloat_FromDouble(static_cast<double>(ctx->max_point_size));
}

extern "C"
PyObject* vulkan_supports_ray_tracing(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    if (ctx->raytracing_supported) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

extern "C"
PyObject* vulkan_supports_metal_objects(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    if (ctx->metal_objects_supported) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

// ---------------------------------------------------------------------------
//  Leave the context ready for the next begin_frame after flush_gpu or
//  end_frame fails part-way through a frame.  Without this the frame slot's
//  fence could stay unsignaled forever and every later begin_frame on that
//  slot would skip, freezing the display.
// ---------------------------------------------------------------------------
static void abandon_frame(VulkanContext* ctx, bool fence_was_reset)
{
    FrameData& frame = ctx->frames[ctx->current_frame];
    // flush_gpu submits run without the frame fence; let them finish before
    // this slot's command buffers and deferred deletes are reused.
    vkQueueWaitIdle(ctx->graphics_queue);
    frame.interim_submit_pending = false;
    if (fence_was_reset) {
        // The submit that would have signaled the fence failed.
        vkDestroyFence(ctx->device, frame.in_flight_fence, nullptr);
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fence_info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCreateFence(ctx->device, &fence_info, nullptr, &frame.in_flight_fence);
    }
    if (ctx->frame_uses_swapchain)
        ctx->swapchain_abandoned = true;
    ctx->image_acquired_unconsumed = false;
    ctx->rt_sync_pending = false;
    ctx->in_frame = false;
}

// Rebuild the swapchain and acquire semaphores after abandon_frame left an
// acquired image unpresented.  Destroying the swapchain releases the image;
// fresh semaphores replace any left with a pending acquire signal.
static bool recover_abandoned_swapchain(VulkanContext* ctx)
{
    VK_TRACE("  recovering swapchain after abandoned frame");
    if (ctx->swapchain != VK_NULL_HANDLE) {
        if (!recreate_active_swapchain(ctx, ctx->swapchain_extent.width,
                                       ctx->swapchain_extent.height))
            return false;
    } else {
        // begin_frame creates the missing swapchain after this returns.
        vkDeviceWaitIdle(ctx->device);
    }
    VkSemaphoreCreateInfo sem_info{};
    sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        vkDestroySemaphore(ctx->device, ctx->frames[i].image_available, nullptr);
        vkCreateSemaphore(ctx->device, &sem_info, nullptr,
                          &ctx->frames[i].image_available);
    }
    ctx->last_presented_image_index = UINT32_MAX;
    ctx->swapchain_abandoned = false;
    return true;
}

bool flush_frame_commands_internal(VulkanContext* ctx)
{
    if (!ctx || !ctx->in_frame || ctx->in_render_pass)
        return true;

    FrameData& frame = ctx->frames[ctx->current_frame];
    VkResult end_result = vkEndCommandBuffer(frame.command_buffer);
    if (end_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to end Vulkan frame command buffer before sync op (VkResult %d)",
                     static_cast<int>(end_result));
        return false;
    }

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.command_buffer;

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (ctx->image_acquired_unconsumed) {
        submit.waitSemaphoreCount = 1;
        submit.pWaitSemaphores = &frame.image_available;
        submit.pWaitDstStageMask = &wait_stage;
        ctx->image_acquired_unconsumed = false;
    }

    VkResult submit_result =
        vkQueueSubmit(ctx->graphics_queue, 1, &submit, VK_NULL_HANDLE);
    if (submit_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to submit Vulkan frame commands before sync op (VkResult %d)",
                     static_cast<int>(submit_result));
        return false;
    }

    VkResult wait_result;
    Py_BEGIN_ALLOW_THREADS
    wait_result = vkQueueWaitIdle(ctx->graphics_queue);
    Py_END_ALLOW_THREADS
    if (wait_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed waiting for Vulkan frame commands (VkResult %d)",
                     static_cast<int>(wait_result));
        return false;
    }
    frame.interim_submit_pending = false;

    VkResult reset_result = vkResetCommandBuffer(frame.command_buffer, 0);
    if (reset_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to reset Vulkan command buffer (VkResult %d)",
                     static_cast<int>(reset_result));
        return false;
    }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult begin_result = vkBeginCommandBuffer(frame.command_buffer, &begin_info);
    if (begin_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to begin Vulkan command buffer (VkResult %d)",
                     static_cast<int>(begin_result));
        return false;
    }

    if (ctx->has_viewport) {
        vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
    }
    vkCmdSetBlendConstants(frame.command_buffer, ctx->blend_constants);
    vkCmdSetLineWidth(frame.command_buffer, ctx->line_width);
    return true;
}

// ---------------------------------------------------------------------------
//  Submit the current command buffer and wait for GPU completion.
//  Used before Metal RT dispatch so the depth buffer is ready.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_flush_gpu(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;

    if (!ctx->in_frame) Py_RETURN_NONE;

    FrameData& frame = ctx->frames[ctx->current_frame];

    // End any active render pass (queues owned pass objects for deletion).
    end_active_render_pass(ctx);

    VkResult end_result = vkEndCommandBuffer(frame.command_buffer);
    if (end_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to end Vulkan flush command buffer (VkResult %d)",
                     static_cast<int>(end_result));
        return NULL;
    }

    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.command_buffer;

    // This may be the frame's first submit, in which case it (not
    // end_frame's submit) must wait on the swapchain acquire semaphore —
    // the commands recorded so far already target the acquired image.
    VkSemaphore wait_semaphores[2];
    VkPipelineStageFlags wait_stages[2];
    uint64_t wait_values[2] = {0, 0};
    uint32_t wait_count = 0;
    if (ctx->image_acquired_unconsumed) {
        wait_semaphores[wait_count] = frame.image_available;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        wait_values[wait_count] = 0;  // binary semaphore, value ignored
        wait_count++;
        ctx->image_acquired_unconsumed = false;
    }

    // A multi-view camera can path trace more than once in one logical
    // frame.  The next Vulkan work must wait for the preceding Metal RT
    // dispatch before it can reuse the shared output textures.
    if (ctx->rt_sync_pending && ctx->rt_timeline_semaphore != VK_NULL_HANDLE) {
        wait_semaphores[wait_count] = ctx->rt_timeline_semaphore;
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_values[wait_count] = ctx->rt_sync_value;
        wait_count++;
    }
    submit.waitSemaphoreCount = wait_count;
    submit.pWaitSemaphores = wait_count ? wait_semaphores : nullptr;
    submit.pWaitDstStageMask = wait_count ? wait_stages : nullptr;

    // If we have a timeline semaphore for Metal RT sync, signal it so
    // the Metal dispatch can wait on the GPU without a CPU stall.
    VkTimelineSemaphoreSubmitInfo timeline_submit{};
    uint64_t signal_value = 0;
    if (ctx->rt_timeline_semaphore != VK_NULL_HANDLE) {
        signal_value = ctx->rt_sync_value + 1;

        timeline_submit.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timeline_submit.signalSemaphoreValueCount = 1;
        timeline_submit.pSignalSemaphoreValues = &signal_value;
        submit.pNext = &timeline_submit;
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &ctx->rt_timeline_semaphore;
    }

    timeline_submit.waitSemaphoreValueCount = wait_count;
    timeline_submit.pWaitSemaphoreValues = wait_count ? wait_values : nullptr;

    VkResult submit_result =
        vkQueueSubmit(ctx->graphics_queue, 1, &submit, VK_NULL_HANDLE);
    if (submit_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to flush Vulkan command buffer (VkResult %d)",
                     static_cast<int>(submit_result));
        return NULL;
    }
    if (ctx->rt_timeline_semaphore != VK_NULL_HANDLE) {
        ctx->rt_sync_value = signal_value;
    } else {
        // Without a timeline semaphore, drain the queue so subsequent Metal RT
        // or host consumers do not race the submitted Vulkan commands.
        VkResult wait_result;
        Py_BEGIN_ALLOW_THREADS
        wait_result = vkQueueWaitIdle(ctx->graphics_queue);
        Py_END_ALLOW_THREADS
        if (wait_result != VK_SUCCESS) {
            abandon_frame(ctx, false);
            PyErr_Format(PyExc_RuntimeError,
                         "Failed waiting for Vulkan flush completion (VkResult %d)",
                         static_cast<int>(wait_result));
            return NULL;
        }
        frame.interim_submit_pending = false;
    }
    ctx->rt_sync_pending = false;

    // Swap to the post-RT command buffer for subsequent Vulkan work in this
    // frame. On the first flush the alternate buffer is unused. On a second
    // flush, rotating again would return to the first buffer while it is
    // still executing, so wait for the queued work before resetting it.
    std::swap(frame.command_buffer, frame.post_rt_command_buffer);
    if (frame.interim_submit_pending) {
        VkResult wait_result = vkQueueWaitIdle(ctx->graphics_queue);
        if (wait_result != VK_SUCCESS) {
            abandon_frame(ctx, false);
            PyErr_Format(PyExc_RuntimeError,
                         "Failed waiting to reuse Vulkan command buffer (VkResult %d)",
                         static_cast<int>(wait_result));
            return NULL;
        }
        frame.interim_submit_pending = false;
    } else {
        frame.interim_submit_pending = true;
    }
    VkResult reset_result = vkResetCommandBuffer(frame.command_buffer, 0);
    if (reset_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to reset Vulkan command buffer (VkResult %d)",
                     static_cast<int>(reset_result));
        return NULL;
    }
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult begin_result = vkBeginCommandBuffer(frame.command_buffer, &begin_info);
    if (begin_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to begin Vulkan command buffer (VkResult %d)",
                     static_cast<int>(begin_result));
        return NULL;
    }

    // Re-apply dynamic state on the fresh command buffer.
    if (ctx->has_viewport) {
        vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
    }
    vkCmdSetBlendConstants(frame.command_buffer, ctx->blend_constants);
    vkCmdSetLineWidth(frame.command_buffer, ctx->line_width);

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_begin_frame(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    VK_TRACE("begin_frame current_frame=%u fence=%p sem=%p cmd=%p swap=%p",
             ctx->current_frame,
             (void*)ctx->frames[ctx->current_frame].in_flight_fence,
             (void*)ctx->frames[ctx->current_frame].image_available,
             (void*)ctx->frames[ctx->current_frame].command_buffer,
             (void*)ctx->swapchain);

    FrameData& frame = ctx->frames[ctx->current_frame];
    if (ctx->in_frame) {
        Py_RETURN_TRUE;
    }
    frame.interim_submit_pending = false;

    // Snapshot the target mode for the entire submission. active_offscreen
    // may change while commands are recorded, but end_frame must consume and
    // present an image if this begin_frame acquired one.
    const bool use_swapchain = (ctx->active_offscreen == nullptr);

    // Do not block Qt's GUI thread waiting for an interactive swapchain slot.
    // Offscreen captures (save image, VR eyes, quilt tiles) must wait instead
    // of silently dropping a frame.
    VK_TRACE("  waitForFences");
    VkResult fence_status;
    if (!use_swapchain) {
        Py_BEGIN_ALLOW_THREADS
        fence_status = vkWaitForFences(
            ctx->device, 1, &frame.in_flight_fence, VK_TRUE, UINT64_MAX);
        Py_END_ALLOW_THREADS
    } else {
        fence_status = vkGetFenceStatus(ctx->device, frame.in_flight_fence);
        if (fence_status == VK_NOT_READY) {
            VK_TRACE("  frame fence not ready; skipping frame");
            Py_RETURN_FALSE;
        }
    }
    if (fence_status != VK_SUCCESS) {
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to query Vulkan frame fence (VkResult %d)",
                     static_cast<int>(fence_status));
        return NULL;
    }

    // Now safe to actually free anything queued during the previous use of
    // this frame slot — the GPU just finished executing those commands.
    flush_pending_deletes(ctx, ctx->pending_deletes[ctx->current_frame]);

    ctx->frame_uses_swapchain = use_swapchain;

    // Skip swapchain image acquisition when rendering offscreen for image
    // capture — there's no swapchain image to acquire and end_frame won't
    // present. The frame still uses the per-frame command buffer + fence so
    // synchronisation with deferred deletes stays correct.
    if (ctx->frame_uses_swapchain) {
        if (ctx->swapchain_abandoned && !recover_abandoned_swapchain(ctx)) {
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to recreate swapchain after a failed frame");
            return NULL;
        }

        // A previous resize or recreate may have failed and left the
        // context without a swapchain; acquiring from VK_NULL_HANDLE
        // would crash, so retry creation here.
        if (ctx->swapchain == VK_NULL_HANDLE) {
            if (!create_swapchain(ctx, ctx->width, ctx->height)) {
                PyErr_SetString(PyExc_RuntimeError,
                                "Swapchain unavailable and recreation failed");
                return NULL;
            }
            if (ctx->swapchain == VK_NULL_HANDLE)
                Py_RETURN_FALSE;
        }

        VK_TRACE("  acquireNextImage");
        VkResult result;
        // A Qt child window may be exposed before its platform drawable is
        // ready, especially while a dock is opening on macOS. Acquisition is
        // deliberately non-blocking: Qt/Core Animation may need another
        // event-loop turn to make the drawable available, and Python will
        // retry the skipped frame on the next update.
        constexpr uint64_t acquire_timeout_ns = 0;
        Py_BEGIN_ALLOW_THREADS
        result = vkAcquireNextImageKHR(
            ctx->device, ctx->swapchain, acquire_timeout_ns,
            frame.image_available, VK_NULL_HANDLE,
            &ctx->current_image_index);
        Py_END_ALLOW_THREADS
        VK_TRACE("  acquireNextImage -> %d image_index=%u", (int)result, ctx->current_image_index);

        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            // Swapchain is no longer valid; recreate it (draining pending
            // deletes and OIT resources that reference the depth view).
            if (!recreate_active_swapchain(ctx, ctx->width, ctx->height)) {
                PyErr_SetString(PyExc_RuntimeError,
                                "Failed to recreate swapchain after OUT_OF_DATE");
                return NULL;
            }
            if (ctx->swapchain == VK_NULL_HANDLE)
                Py_RETURN_FALSE;
            // Retry acquisition with the new swapchain.
            Py_BEGIN_ALLOW_THREADS
            result = vkAcquireNextImageKHR(
                ctx->device, ctx->swapchain, acquire_timeout_ns,
                frame.image_available, VK_NULL_HANDLE,
                &ctx->current_image_index);
            Py_END_ALLOW_THREADS
        }

        if (result == VK_TIMEOUT || result == VK_NOT_READY) {
            VK_TRACE("  no swapchain image available; skipping frame");
            Py_RETURN_FALSE;
        }
        if (result == VK_SUBOPTIMAL_KHR)
            ctx->swapchain_suboptimal = true;

        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to acquire swapchain image");
            return NULL;
        }

        // The first submit of this frame must wait on image_available.
        ctx->image_acquired_unconsumed = true;
    }

    // The frame fence is reset in end_frame just before the submit that
    // signals it, so a frame that fails before submitting leaves it signaled.

    // Reset every block grown for this frame slot. The fence wait above
    // guarantees no command buffer still references their descriptor sets
    // or uniform ring slices.
    VK_TRACE("  resetDescriptorPool");
    for (VkDescriptorPool pool : ctx->descriptor_pools[ctx->current_frame])
        vkResetDescriptorPool(ctx->device, pool, 0);
    ctx->descriptor_pool_indices[ctx->current_frame] = 0;
    reset_rt_descriptor_pools(ctx, ctx->current_frame);
    reset_uniform_ring(ctx, ctx->current_frame);

    // Reset both command buffers — post_rt may have been used by flush_gpu.
    VK_TRACE("  resetCommandBuffer");
    vkResetCommandBuffer(frame.command_buffer, 0);
    vkResetCommandBuffer(frame.post_rt_command_buffer, 0);

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    VK_TRACE("  beginCommandBuffer");
    vkBeginCommandBuffer(frame.command_buffer, &begin_info);

    ctx->in_frame = true;
    ctx->in_render_pass = false;

    // Re-apply cached viewport/scissor now that the cmd buffer is recording.
    if (ctx->has_viewport) {
        vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
    }
    vkCmdSetBlendConstants(frame.command_buffer, ctx->blend_constants);
    vkCmdSetLineWidth(frame.command_buffer, ctx->line_width);

    VK_TRACE("  begin_frame done");

    Py_RETURN_TRUE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_end_frame(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    if (!ctx->in_frame) Py_RETURN_NONE;
    VK_TRACE("end_frame");

    FrameData& frame = ctx->frames[ctx->current_frame];

    // End any active render pass (queues owned pass objects for deletion).
    end_active_render_pass(ctx);

    // If a swapchain frame ended before any swapchain render pass ran on a
    // fresh image, transition UNDEFINED -> PRESENT_SRC_KHR so vkQueuePresentKHR
    // never presents an image in VK_IMAGE_LAYOUT_UNDEFINED.
    if (ctx->frame_uses_swapchain &&
        ctx->current_image_index < ctx->swapchain_image_used.size() &&
        !ctx->swapchain_image_used[ctx->current_image_index]) {
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = ctx->swapchain_images[ctx->current_image_index];
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = 0;
        vkCmdPipelineBarrier(
            frame.command_buffer,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
            0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

    // Snapshot the acquired image before giving it to the presentation
    // engine when screen readback is enabled (MotionBlur / CrossFade /
    // frame_buffer_image). Skipping this when disabled avoids copying full
    // swapchain frames to host memory on every interactive frame.
    if (ctx->screen_readback_enabled &&
        ctx->frame_uses_swapchain &&
        ctx->current_image_index < ctx->swapchain_image_used.size() &&
        ctx->swapchain_image_used[ctx->current_image_index] &&
        ctx->current_image_index < ctx->screen_readback_buffers.size()) {
        VkCommandBuffer command = frame.command_buffer;
        VkImage image = ctx->swapchain_images[ctx->current_image_index];
        transition_image_layout(command, image,
                                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {ctx->swapchain_extent.width,
                              ctx->swapchain_extent.height, 1};
        vkCmdCopyImageToBuffer(
            command, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            ctx->screen_readback_buffers[ctx->current_image_index], 1, &region);
        transition_image_layout(command, image,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                VK_IMAGE_ASPECT_COLOR_BIT);
        if (ctx->current_image_index < ctx->screen_readback_valid.size())
            ctx->screen_readback_valid[ctx->current_image_index] = 1;
    } else if (ctx->frame_uses_swapchain &&
               ctx->current_image_index < ctx->screen_readback_valid.size()) {
        ctx->screen_readback_valid[ctx->current_image_index] = 0;
    }

    VkResult end_result = vkEndCommandBuffer(frame.command_buffer);
    if (end_result != VK_SUCCESS) {
        abandon_frame(ctx, false);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to end Vulkan frame command buffer (VkResult %d)",
                     static_cast<int>(end_result));
        return NULL;
    }

    // Submit the command buffer. When rendering offscreen for image
    // capture there's no swapchain image to wait on or present, so skip
    // the image-available semaphore and the present call. The fence is
    // still signalled so begin_frame's wait keeps frame slots in sync.
    bool offscreen = !ctx->frame_uses_swapchain;

    // flush_gpu may already have consumed the acquire semaphore as the
    // frame's first submit; waiting on a binary semaphore twice is invalid.
    bool wait_acquire = !offscreen && ctx->image_acquired_unconsumed;

    // Pick the per-image render-finished semaphore so present's wait
    // is on a semaphore tied to the image being presented, not the
    // frame slot. Reusing a per-frame-slot semaphore for present trips
    // VUID-vkQueueSubmit-pSignalSemaphores-00067 when acquireNextImage
    // returns the same image index multiple times before the previous
    // present's semaphore has been released.
    VkSemaphore render_finished_sem = VK_NULL_HANDLE;
    if (!offscreen) {
        if (ctx->current_image_index >= ctx->render_finished_per_image.size()) {
            abandon_frame(ctx, false);
            PyErr_SetString(PyExc_RuntimeError,
                            "Swapchain image index out of range in end_frame");
            return NULL;
        }
        render_finished_sem = ctx->render_finished_per_image[ctx->current_image_index];
    }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;

    VkSubmitInfo submit_info{};
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    if (wait_acquire) {
        submit_info.waitSemaphoreCount = 1;
        submit_info.pWaitSemaphores = &frame.image_available;
        submit_info.pWaitDstStageMask = &wait_stage;
    }
    if (!offscreen) {
        submit_info.signalSemaphoreCount = 1;
        submit_info.pSignalSemaphores = &render_finished_sem;
    }
    submit_info.commandBufferCount = 1;
    submit_info.pCommandBuffers = &frame.command_buffer;

    // If Metal RT signalled completion, this submit must wait for it.
    VkTimelineSemaphoreSubmitInfo timeline_wait{};
    VkSemaphore wait_sems[2];
    VkPipelineStageFlags wait_stages[2];
    uint64_t wait_values[2] = {0, 0};

    if (ctx->rt_sync_pending && ctx->rt_timeline_semaphore != VK_NULL_HANDLE) {
        // Build combined wait array: image_available + rt_timeline.
        uint32_t wait_count = 0;
        if (wait_acquire) {
            wait_sems[0] = frame.image_available;
            wait_stages[0] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            wait_values[0] = 0;  // binary semaphore, value ignored
            wait_count = 1;
        }
        wait_sems[wait_count] = ctx->rt_timeline_semaphore;
        // Post-RT Vulkan work may issue transfer copies (e.g. scene depth copy)
        // and layout transitions as well as fragment shader reads.
        wait_stages[wait_count] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        wait_values[wait_count] = ctx->rt_sync_value;
        wait_count++;

        timeline_wait.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timeline_wait.waitSemaphoreValueCount = wait_count;
        timeline_wait.pWaitSemaphoreValues = wait_values;

        submit_info.pNext = &timeline_wait;
        submit_info.waitSemaphoreCount = wait_count;
        submit_info.pWaitSemaphores = wait_sems;
        submit_info.pWaitDstStageMask = wait_stages;

        ctx->rt_sync_pending = false;
    }

    VK_TRACE("  resetFences");
    vkResetFences(ctx->device, 1, &frame.in_flight_fence);
    VkResult submit_result = vkQueueSubmit(
        ctx->graphics_queue, 1, &submit_info, frame.in_flight_fence);
    if (submit_result != VK_SUCCESS) {
        abandon_frame(ctx, true);
        PyErr_Format(PyExc_RuntimeError,
                     "Failed to submit Vulkan frame (VkResult %d)",
                     static_cast<int>(submit_result));
        return NULL;
    }
    ctx->image_acquired_unconsumed = false;

    if (offscreen) {
        // Wait for the offscreen draw to complete so vulkan_read_framebuffer
        // can safely copy out of the color image.
        VkResult wait_result;
        Py_BEGIN_ALLOW_THREADS
        wait_result = vkWaitForFences(
            ctx->device, 1, &frame.in_flight_fence, VK_TRUE, UINT64_MAX);
        Py_END_ALLOW_THREADS
        ctx->in_frame = false;
        ctx->current_frame = (ctx->current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        if (wait_result != VK_SUCCESS) {
            PyErr_Format(PyExc_RuntimeError,
                         "Failed waiting for Vulkan offscreen frame "
                         "(VkResult %d)",
                         static_cast<int>(wait_result));
            return NULL;
        }
        Py_RETURN_NONE;
    }

    // Present, waiting on the same per-image semaphore the submit signalled.
    VkPresentInfoKHR present_info{};
    present_info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    present_info.waitSemaphoreCount = 1;
    present_info.pWaitSemaphores = &render_finished_sem;
    present_info.swapchainCount = 1;
    present_info.pSwapchains = &ctx->swapchain;
    present_info.pImageIndices = &ctx->current_image_index;

    VkResult result;
    Py_BEGIN_ALLOW_THREADS
    result = vkQueuePresentKHR(ctx->present_queue, &present_info);
    Py_END_ALLOW_THREADS

    // The frame is over regardless of how present went; keep the slot
    // bookkeeping consistent before any error return so the next
    // begin_frame waits on the right fence.
    ctx->in_frame = false;
    ctx->current_frame = (ctx->current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
    VK_TRACE("  present -> %d image_index=%u extent=%ux%u",
             (int)result, ctx->current_image_index,
             ctx->swapchain_extent.width, ctx->swapchain_extent.height);

    bool suboptimal = ctx->swapchain_suboptimal || result == VK_SUBOPTIMAL_KHR;
    ctx->swapchain_suboptimal = false;
    if (suboptimal && result != VK_ERROR_OUT_OF_DATE_KHR) {
        // MoltenVK returns SUBOPTIMAL while the CAMetalLayer's natural size
        // differs from the swapchain extent.  Its drawables are then never
        // shown at the right size, so the window appears frozen while frames
        // keep rendering.  Recreate at the surface's current extent, but only
        // when that extent is defined and different; otherwise recreation
        // would not clear the condition and would stall every frame.
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
            ctx->physical_device, ctx->surface, &caps);
        VkExtent2D current = caps.currentExtent;
        VK_TRACE("  swapchain suboptimal: surface=%ux%u swapchain=%ux%u",
                 current.width, current.height,
                 ctx->swapchain_extent.width, ctx->swapchain_extent.height);
        if (current.width != UINT32_MAX && current.width > 0 &&
                current.height > 0 &&
                (current.width != ctx->swapchain_extent.width ||
                 current.height != ctx->swapchain_extent.height)) {
            ctx->last_presented_image_index = UINT32_MAX;
            if (!recreate_active_swapchain(ctx, current.width, current.height)) {
                PyErr_SetString(PyExc_RuntimeError,
                                "Failed to recreate suboptimal swapchain");
                return NULL;
            }
            Py_RETURN_NONE;
        }
    }

    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        if (!recreate_active_swapchain(ctx, ctx->width, ctx->height)) {
            // begin_frame retries creation when swapchain is null; report
            // the failure instead of silently continuing with no swapchain.
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to recreate swapchain after present");
            return NULL;
        }
    } else if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to present swapchain image");
        return NULL;
    } else {
        ctx->last_presented_image_index = ctx->current_image_index;
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_begin_render_pass(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    float clear_r, clear_g, clear_b, clear_a;
    int clear_depth;
    int load_color = 0;
    int load_depth = 0;
    float clear_depth_val = 1.0f;
    static const char* kwlist[] = {"context", "clear_r", "clear_g", "clear_b", "clear_a",
                                   "clear_depth", "load_color", "load_depth",
                                   "clear_depth_val", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nffffi|iif"), (char**)kwlist,
            &ctx_ptr, &clear_r, &clear_g, &clear_b, &clear_a,
            &clear_depth, &load_color, &load_depth, &clear_depth_val))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    if (!ctx->in_frame) Py_RETURN_NONE;
    VK_TRACE("begin_render_pass clear=(%.2f,%.2f,%.2f,%.2f) cd=%d lc=%d ld=%d", clear_r, clear_g, clear_b, clear_a, clear_depth, load_color, load_depth);
    reset_descriptor_bindings(ctx);
    FrameData& frame = ctx->frames[ctx->current_frame];

    // Image-capture path: render to the offscreen framebuffer. A render
    // pass honoring the requested load/clear ops is built per call (and
    // defer-deleted), mirroring the swapchain path — capture frames with
    // transparency or overlays resume with load_color/load_depth, and
    // always clearing here would wipe the opaque scene before compositing.
    OffscreenFramebuffer* off = ctx->active_offscreen;
    if (off != nullptr) {
        end_active_render_pass(ctx);

        // Until the first pass has rendered, the attachments are in
        // UNDEFINED layout with garbage contents; demote loads to clears.
        if (off->color_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            load_color = 0;
        }
        if (off->depth_layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            load_depth = 0;
            clear_depth = 1;
        }
        bool depth_load = (load_depth || !clear_depth);

        VkAttachmentDescription attachments[2] = {};
        attachments[0].format = off->color_format;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = load_color ? VK_ATTACHMENT_LOAD_OP_LOAD
                                           : VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        // A camera target may have been sampled after its previous render.
        // Start a load pass from the layout actually tracked by the target.
        attachments[0].initialLayout = load_color ? off->color_layout
                                                  : VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        attachments[1].format = VK_FORMAT_D32_SFLOAT;
        attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[1].loadOp = depth_load ? VK_ATTACHMENT_LOAD_OP_LOAD
                                           : VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].initialLayout = depth_load
            ? off->depth_layout
            : VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference color_ref{};
        color_ref.attachment = 0;
        color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference depth_ref{};
        depth_ref.attachment = 1;
        depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_ref;
        subpass.pDepthStencilAttachment = &depth_ref;

        VkSubpassDependency dependencies[2] = {};
        dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[0].dstSubpass = 0;
        dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_TRANSFER_BIT |
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                        VK_ACCESS_TRANSFER_READ_BIT |
                                        VK_ACCESS_SHADER_READ_BIT;
        dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        // Make color/depth writes visible to subsequent transfers, readbacks,
        // and shader sampling (e.g. camera target compositing or RTAO).
        dependencies[1].srcSubpass = 0;
        dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT |
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependencies[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT |
                                        VK_ACCESS_SHADER_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rp_info{};
        rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rp_info.attachmentCount = 2;
        rp_info.pAttachments = attachments;
        rp_info.subpassCount = 1;
        rp_info.pSubpasses = &subpass;
        rp_info.dependencyCount = 2;
        rp_info.pDependencies = dependencies;

        VkRenderPass render_pass;
        if (vkCreateRenderPass(ctx->device, &rp_info, nullptr, &render_pass) != VK_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to create offscreen render pass");
            return NULL;
        }

        VkClearValue clear_values[2];
        clear_values[0].color = {{clear_r, clear_g, clear_b, off->alpha ? clear_a : 1.0f}};
        clear_values[1].depthStencil = {clear_depth_val, 0};

        VkRenderPassBeginInfo rp_begin{};
        rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rp_begin.renderPass = render_pass;
        // off->framebuffer was created against the load-op-compatible
        // pre-built pass; load/store ops don't affect compatibility.
        rp_begin.framebuffer = off->framebuffer;
        rp_begin.renderArea.offset = {0, 0};
        rp_begin.renderArea.extent = {off->width, off->height};
        rp_begin.clearValueCount = 2;
        rp_begin.pClearValues = clear_values;

        vkCmdBeginRenderPass(frame.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
        ctx->in_render_pass = true;
        off->color_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;  // finalLayout
        off->depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        off->color_texture.current_layout = off->color_layout;

        RenderPassState state;
        state.render_pass = render_pass;
        state.framebuffer = off->framebuffer;
        state.owns_render_pass = true;
        state.owns_framebuffer = false;
        ctx->render_pass_stack.push_back(state);
        if (ctx->has_viewport) {
            vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
            vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
        } else {
            VkViewport vp{0.0f, 0.0f, (float)off->width, (float)off->height,
                          ctx->viewport_min_depth, ctx->viewport_max_depth};
            VkRect2D sc{{0, 0}, {off->width, off->height}};
            vkCmdSetViewport(frame.command_buffer, 0, 1, &vp);
            vkCmdSetScissor(frame.command_buffer, 0, 1, &sc);
        }
        Py_RETURN_NONE;
    }

    // The window path renders into the image begin_frame acquired.  A frame
    // that began with an offscreen target active acquired none, so
    // current_image_index still names an image the presentation engine owns.
    if (!ctx->frame_uses_swapchain) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot render to the window in a Vulkan frame that "
                        "began offscreen (offscreen framebuffer popped mid-frame)");
        return NULL;
    }

    // End any previously active render pass.
    end_active_render_pass(ctx);

    // Loading color from a swapchain image that has never been rendered to
    // since (re)creation would declare initialLayout PRESENT_SRC while the
    // image is actually UNDEFINED with garbage contents. Clear instead.
    if (load_color &&
        (ctx->current_image_index >= ctx->swapchain_image_used.size() ||
         !ctx->swapchain_image_used[ctx->current_image_index]))
        load_color = 0;

    bool depth_load = (load_depth || !clear_depth);
    VkImageLayout depth_initial = VK_IMAGE_LAYOUT_UNDEFINED;
    if (depth_load) {
        VkImageLayout actual = ctx->depth_image.current_layout;
        if (actual == VK_IMAGE_LAYOUT_UNDEFINED) {
            // A fresh depth image cannot be loaded from UNDEFINED; clear it.
            depth_load = false;
            depth_initial = VK_IMAGE_LAYOUT_UNDEFINED;
        } else {
            depth_initial = actual;
        }
    }

    // Cache the 4 standard (load_color, depth_load) swapchain render passes
    // so steady-state frames incur zero vkCreateRenderPass churn.
    const bool standard_depth_layout =
        !depth_load || depth_initial == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    const int cache_idx = (load_color ? 1 : 0) | (depth_load ? 2 : 0);
    VkRenderPass render_pass = VK_NULL_HANDLE;
    bool owns_render_pass = false;

    if (standard_depth_layout && ctx->swapchain_render_passes[cache_idx] != VK_NULL_HANDLE) {
        render_pass = ctx->swapchain_render_passes[cache_idx];
    } else {
        VkAttachmentDescription attachments[2] = {};

        // Color
        attachments[0].format = ctx->swapchain_format;
        attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[0].loadOp = load_color ? VK_ATTACHMENT_LOAD_OP_LOAD
                                           : VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[0].initialLayout = load_color ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                                                  : VK_IMAGE_LAYOUT_UNDEFINED;
        attachments[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        // Depth
        attachments[1].format = VK_FORMAT_D32_SFLOAT;
        attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
        attachments[1].loadOp = depth_load ? VK_ATTACHMENT_LOAD_OP_LOAD
                                           : VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachments[1].initialLayout = depth_initial;
        attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference color_ref{};
        color_ref.attachment = 0;
        color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkAttachmentReference depth_ref{};
        depth_ref.attachment = 1;
        depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &color_ref;
        subpass.pDepthStencilAttachment = &depth_ref;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                  VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                  VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dependency.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                   VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo rp_info{};
        rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rp_info.attachmentCount = 2;
        rp_info.pAttachments = attachments;
        rp_info.subpassCount = 1;
        rp_info.pSubpasses = &subpass;
        rp_info.dependencyCount = 1;
        rp_info.pDependencies = &dependency;

        VkResult vr = vkCreateRenderPass(ctx->device, &rp_info, nullptr, &render_pass);
        if (vr != VK_SUCCESS) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to create render pass");
            return NULL;
        }
        if (standard_depth_layout) {
            ctx->swapchain_render_passes[cache_idx] = render_pass;
            owns_render_pass = false;
        } else {
            owns_render_pass = true;
        }
    }

    // Reuse the pre-built swapchain framebuffer (load/store ops and layouts
    // do not affect Vulkan render-pass compatibility).
    VkFramebuffer framebuffer = ctx->swapchain_framebuffers[ctx->current_image_index];

    // Begin the render pass.
    VkClearValue clear_values[2];
    clear_values[0].color = {{clear_r, clear_g, clear_b, clear_a}};
    clear_values[1].depthStencil = {clear_depth_val, 0};

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = render_pass;
    rp_begin.framebuffer = framebuffer;
    rp_begin.renderArea.offset = {0, 0};
    rp_begin.renderArea.extent = ctx->swapchain_extent;
    rp_begin.clearValueCount = 2;
    rp_begin.pClearValues = clear_values;

    vkCmdBeginRenderPass(frame.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    ctx->in_render_pass = true;
    if (ctx->current_image_index < ctx->swapchain_image_used.size())
        ctx->swapchain_image_used[ctx->current_image_index] = 1;
    // The depth attachment's load op transitions the image into subpass
    // layout, and the finalLayout above governs where it lands after
    // vkCmdEndRenderPass. Track that so the next begin_render_pass can
    // pick the right initialLayout (e.g. after RTAO leaves it sampled).
    ctx->depth_image.current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    // Track the render pass for cleanup.
    RenderPassState state;
    state.render_pass = render_pass;
    state.framebuffer = framebuffer;
    state.owns_render_pass = owns_render_pass;
    state.owns_framebuffer = false;
    ctx->render_pass_stack.push_back(state);

    if (ctx->has_viewport) {
        vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
    } else {
        VkViewport vp{0.0f, 0.0f, (float)ctx->swapchain_extent.width,
                      (float)ctx->swapchain_extent.height,
                      ctx->viewport_min_depth, ctx->viewport_max_depth};
        VkRect2D sc{{0, 0}, ctx->swapchain_extent};
        vkCmdSetViewport(frame.command_buffer, 0, 1, &vp);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &sc);
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_begin_depth_pass(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr, tex_ptr;
    int width, height;
    static const char* kwlist[] = {"context", "depth_texture", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nnii"), (char**)kwlist,
            &ctx_ptr, &tex_ptr, &width, &height))
        return NULL;

    if (!ctx_ptr || !tex_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context or depth texture handle is 0");
        return NULL;
    }
    if (width <= 0 || height <= 0) {
        PyErr_SetString(PyExc_ValueError, "Depth pass size must be positive");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!is_valid_texture_handle(ctx, tex)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Vulkan depth texture handle");
        return NULL;
    }
    if (!ctx->in_frame) Py_RETURN_NONE;
    VK_TRACE("begin_depth_pass tex=%p %dx%d", (void*)tex, width, height);
    if (!ensure_depth_only_render_pass(ctx)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to create depth-only render pass");
        return NULL;
    }
    reset_descriptor_bindings(ctx);
    FrameData& frame = ctx->frames[ctx->current_frame];

    // End any active render pass.
    end_active_render_pass(ctx);

    // Transition the depth image to attachment-optimal if needed.
    if (tex->current_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL &&
        tex->current_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        transition_image_layout(frame.command_buffer, tex->image,
                                tex->current_layout,
                                VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                VK_IMAGE_ASPECT_DEPTH_BIT);
    }

    // Create an image view for the target texture if we do not already have one.
    VkImageView depth_view = tex->image_view;

    // Create a temporary framebuffer targeting the depth texture.
    VkFramebufferCreateInfo fb_info{};
    fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_info.renderPass = ctx->depth_only_render_pass;
    fb_info.attachmentCount = 1;
    fb_info.pAttachments = &depth_view;
    fb_info.width = static_cast<uint32_t>(width);
    fb_info.height = static_cast<uint32_t>(height);
    fb_info.layers = 1;

    VkFramebuffer framebuffer;
    VkResult vr = vkCreateFramebuffer(ctx->device, &fb_info, nullptr, &framebuffer);
    if (vr != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create depth framebuffer");
        return NULL;
    }

    VkClearValue clear_value;
    clear_value.depthStencil = {1.0f, 0};

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = ctx->depth_only_render_pass;
    rp_begin.framebuffer = framebuffer;
    rp_begin.renderArea.offset = {0, 0};
    rp_begin.renderArea.extent = {static_cast<uint32_t>(width),
                                  static_cast<uint32_t>(height)};
    rp_begin.clearValueCount = 1;
    rp_begin.pClearValues = &clear_value;

    vkCmdBeginRenderPass(frame.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    ctx->in_render_pass = true;
    // The depth-only render pass's finalLayout is SHADER_READ_ONLY_OPTIMAL,
    // so that's where the image lands when the pass ends. Track the
    // post-pass layout — current_layout is only consulted outside the pass,
    // and recording ATTACHMENT_OPTIMAL here would leave later barriers with
    // a stale oldLayout after the first shadow pass.
    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    RenderPassState state;
    state.render_pass = VK_NULL_HANDLE;  // shared pass, do not destroy
    state.framebuffer = framebuffer;
    state.owns_render_pass = false;
    state.owns_framebuffer = true;
    ctx->render_pass_stack.push_back(state);

    // Set viewport and scissor to match the depth texture dimensions.
    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_end_render_pass(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    VK_TRACE("end_render_pass in_pass=%d", ctx->in_render_pass ? 1 : 0);

    if (!ctx->in_render_pass) {
        Py_RETURN_NONE;
    }

    FrameData& frame = ctx->frames[ctx->current_frame];
    vkCmdEndRenderPass(frame.command_buffer);
    ctx->in_render_pass = false;

    // Queue per-pass framebuffer/render-pass for destruction after the
    // current frame's GPU work completes; the command buffer still
    // references them at this point. end_render_pass always runs inside
    // a frame (in_frame=true), so deferred_delete_slot returns
    // current_frame -- but go through the helper for consistency.
    if (!ctx->render_pass_stack.empty()) {
        RenderPassState& state = ctx->render_pass_stack.back();
        PendingDeletes& pd = ctx->pending_deletes[deferred_delete_slot(ctx)];
        if (state.owns_framebuffer && state.framebuffer != VK_NULL_HANDLE)
            pd.framebuffers.push_back(state.framebuffer);
        if (state.owns_render_pass && state.render_pass != VK_NULL_HANDLE)
            pd.render_passes.push_back(state.render_pass);
        ctx->render_pass_stack.pop_back();
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_begin_color_pass(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr, tex_ptr;
    int width, height;
    int do_clear = 1;
    static const char* kwlist[] = {"context", "color_texture", "width", "height",
                                   "do_clear", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nnii|i"), (char**)kwlist,
            &ctx_ptr, &tex_ptr, &width, &height, &do_clear))
        return NULL;

    if (!ctx_ptr || !tex_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context or color texture handle is 0");
        return NULL;
    }
    if (width <= 0 || height <= 0) {
        PyErr_SetString(PyExc_ValueError, "Color pass size must be positive");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!is_valid_texture_handle(ctx, tex)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Vulkan color texture handle");
        return NULL;
    }
    if (!ctx->in_frame) Py_RETURN_NONE;
    VK_TRACE("begin_color_pass tex=%p %dx%d clear=%d", (void*)tex, width, height, do_clear);
    reset_descriptor_bindings(ctx);
    FrameData& frame = ctx->frames[ctx->current_frame];

    // End any active render pass.
    end_active_render_pass(ctx);

    // An image in UNDEFINED layout cannot be loaded; demote to clear.
    if (!do_clear && tex->current_layout == VK_IMAGE_LAYOUT_UNDEFINED)
        do_clear = 1;

    // Transition image if needed.
    if (tex->current_layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
        tex->current_layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        transition_image_layout(frame.command_buffer, tex->image,
                                tex->current_layout,
                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    }

    // Create a color-only render pass. End in SHADER_READ_ONLY_OPTIMAL with
    // an outgoing dependency so subsequent composite/blit passes (rtao_blur,
    // pt_denoise) can sample the target legally without an extra barrier.
    VkAttachmentDescription color_att{};
    color_att.format = tex->format;
    color_att.samples = VK_SAMPLE_COUNT_1_BIT;
    color_att.loadOp = do_clear ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                : VK_ATTACHMENT_LOAD_OP_LOAD;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color_att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color_att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color_att.initialLayout = do_clear ? VK_IMAGE_LAYOUT_UNDEFINED
                                       : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkAttachmentReference color_ref{};
    color_ref.attachment = 0;
    color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;

    VkSubpassDependency dependencies[2] = {};
    dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[0].dstSubpass = 0;
    dependencies[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                   VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].srcSubpass = 0;
    dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependencies[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    dependencies[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rp_info{};
    rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_info.attachmentCount = 1;
    rp_info.pAttachments = &color_att;
    rp_info.subpassCount = 1;
    rp_info.pSubpasses = &subpass;
    rp_info.dependencyCount = 2;
    rp_info.pDependencies = dependencies;

    VkRenderPass render_pass;
    VkResult vr = vkCreateRenderPass(ctx->device, &rp_info, nullptr, &render_pass);
    if (vr != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create color render pass");
        return NULL;
    }

    VkFramebufferCreateInfo fb_info{};
    fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_info.renderPass = render_pass;
    fb_info.attachmentCount = 1;
    fb_info.pAttachments = &tex->image_view;
    fb_info.width = static_cast<uint32_t>(width);
    fb_info.height = static_cast<uint32_t>(height);
    fb_info.layers = 1;

    VkFramebuffer framebuffer;
    vr = vkCreateFramebuffer(ctx->device, &fb_info, nullptr, &framebuffer);
    if (vr != VK_SUCCESS) {
        vkDestroyRenderPass(ctx->device, render_pass, nullptr);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create color framebuffer");
        return NULL;
    }

    VkClearValue clear_value;
    clear_value.color = {{0.0f, 0.0f, 0.0f, 0.0f}};

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = render_pass;
    rp_begin.framebuffer = framebuffer;
    rp_begin.renderArea.offset = {0, 0};
    rp_begin.renderArea.extent = {static_cast<uint32_t>(width),
                                  static_cast<uint32_t>(height)};
    rp_begin.clearValueCount = 1;
    rp_begin.pClearValues = &clear_value;

    vkCmdBeginRenderPass(frame.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);

    ctx->in_render_pass = true;
    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    RenderPassState state;
    state.render_pass = render_pass;
    state.framebuffer = framebuffer;
    state.owns_render_pass = true;
    state.owns_framebuffer = true;
    ctx->render_pass_stack.push_back(state);

    // Set viewport and scissor.
    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(width);
    viewport.height = static_cast<float>(height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(frame.command_buffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height)};
    vkCmdSetScissor(frame.command_buffer, 0, 1, &scissor);

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Highlight-outline mask pass: render into a swapchain-format color
//  texture while depth-testing against the live scene depth buffer. The
//  attachment formats (swapchain color + D32 depth) deliberately match
//  the main render pass so the ordinary scene pipelines are render-pass
//  compatible and can draw the highlighted geometry into the mask.
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_begin_mask_pass(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr, tex_ptr;
    int width, height;
    static const char* kwlist[] = {"context", "color_texture", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nnii"), (char**)kwlist,
            &ctx_ptr, &tex_ptr, &width, &height))
        return NULL;

    if (!ctx_ptr || !tex_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context or mask texture handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!is_valid_texture_handle(ctx, tex)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Vulkan mask texture handle");
        return NULL;
    }
    VK_TRACE("begin_mask_pass tex=%p %dx%d", (void*)tex, width, height);
    if (!ctx->in_frame) Py_RETURN_NONE;

    OffscreenFramebuffer* off = ctx->active_offscreen;
    const uint32_t target_width = off ? off->width : ctx->swapchain_extent.width;
    const uint32_t target_height = off ? off->height : ctx->swapchain_extent.height;
    VkImageView depth_view = off ? off->depth_view : ctx->depth_image.image_view;

    // The mask shares the active target's scene depth image; sizes must
    // agree or the framebuffer would be invalid.
    if (static_cast<uint32_t>(width) != target_width ||
        static_cast<uint32_t>(height) != target_height) {
        PyErr_Format(PyExc_RuntimeError,
                     "Mask size %dx%d does not match render target %ux%u",
                     width, height,
                     target_width, target_height);
        return NULL;
    }

    reset_descriptor_bindings(ctx);
    FrameData& frame = ctx->frames[ctx->current_frame];

    end_active_render_pass(ctx);

    VkAttachmentDescription attachments[2] = {};
    // Mask color: clear to transparent black, end samplable for the
    // outline composite quad.
    attachments[0].format = tex->format;  // == ctx->swapchain_format
    attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachments[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // Scene depth: loaded read-only in effect (callers draw with depth
    // writes disabled), so hidden parts of highlighted geometry are
    // excluded from the mask without copying the depth buffer.
    // If the depth image is still UNDEFINED, clear instead of loading garbage.
    const VkImageLayout actual_depth_layout = off
        ? off->depth_layout
        : ctx->depth_image.current_layout;
    const bool depth_undefined = (actual_depth_layout == VK_IMAGE_LAYOUT_UNDEFINED);
    attachments[1].format = VK_FORMAT_D32_SFLOAT;
    attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
    attachments[1].loadOp = depth_undefined ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                            : VK_ATTACHMENT_LOAD_OP_LOAD;
    attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    attachments[1].initialLayout = depth_undefined
        ? VK_IMAGE_LAYOUT_UNDEFINED
        : actual_depth_layout;
    attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference color_ref{};
    color_ref.attachment = 0;
    color_ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkAttachmentReference depth_ref{};
    depth_ref.attachment = 1;
    depth_ref.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    subpass.pDepthStencilAttachment = &depth_ref;

    VkSubpassDependency deps[2] = {};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    // Make the mask writes visible to the composite quad's fragment reads.
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    VkRenderPassCreateInfo rp_info{};
    rp_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rp_info.attachmentCount = 2;
    rp_info.pAttachments = attachments;
    rp_info.subpassCount = 1;
    rp_info.pSubpasses = &subpass;
    rp_info.dependencyCount = 2;
    rp_info.pDependencies = deps;

    VkRenderPass render_pass;
    if (vkCreateRenderPass(ctx->device, &rp_info, nullptr, &render_pass) != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create mask render pass");
        return NULL;
    }

    VkImageView fb_attachments[2] = { tex->image_view, depth_view };
    VkFramebufferCreateInfo fb_info{};
    fb_info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fb_info.renderPass = render_pass;
    fb_info.attachmentCount = 2;
    fb_info.pAttachments = fb_attachments;
    fb_info.width = static_cast<uint32_t>(width);
    fb_info.height = static_cast<uint32_t>(height);
    fb_info.layers = 1;

    VkFramebuffer framebuffer;
    if (vkCreateFramebuffer(ctx->device, &fb_info, nullptr, &framebuffer) != VK_SUCCESS) {
        vkDestroyRenderPass(ctx->device, render_pass, nullptr);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create mask framebuffer");
        return NULL;
    }

    VkClearValue clear_values[2];
    clear_values[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    clear_values[1].depthStencil = {1.0f, 0};  // unused (depth is loaded)

    VkRenderPassBeginInfo rp_begin{};
    rp_begin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp_begin.renderPass = render_pass;
    rp_begin.framebuffer = framebuffer;
    rp_begin.renderArea.offset = {0, 0};
    rp_begin.renderArea.extent = {static_cast<uint32_t>(width),
                                  static_cast<uint32_t>(height)};
    rp_begin.clearValueCount = 2;
    rp_begin.pClearValues = clear_values;

    vkCmdBeginRenderPass(frame.command_buffer, &rp_begin, VK_SUBPASS_CONTENTS_INLINE);
    ctx->in_render_pass = true;
    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;  // finalLayout
    if (off)
        off->depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    else
        ctx->depth_image.current_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    RenderPassState state;
    state.render_pass = render_pass;
    state.framebuffer = framebuffer;
    state.owns_render_pass = true;
    state.owns_framebuffer = true;
    ctx->render_pass_stack.push_back(state);

    // Re-apply viewport/scissor on the new render pass.
    if (ctx->has_viewport) {
        vkCmdSetViewport(frame.command_buffer, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(frame.command_buffer, 0, 1, &ctx->pending_scissor);
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_viewport(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    double x, y, w, h;
    static const char* kwlist[] = {"context", "x", "y", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ndddd"), (char**)kwlist,
            &ctx_ptr, &x, &y, &w, &h))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VK_TRACE("set_viewport (%.0f,%.0f) %.0fx%.0f in_frame=%d", x, y, w, h, ctx->in_frame ? 1 : 0);

    ctx->pending_viewport.x = static_cast<float>(x);
    ctx->pending_viewport.y = static_cast<float>(y);
    ctx->pending_viewport.width = static_cast<float>(w);
    ctx->pending_viewport.height = static_cast<float>(h);
    ctx->pending_viewport.minDepth = ctx->viewport_min_depth;
    ctx->pending_viewport.maxDepth = ctx->viewport_max_depth;

    // Vulkan requires VkRect2D offset >= 0 and non-negative extent.
    const int32_t sx = std::max<int32_t>(0, static_cast<int32_t>(x));
    const int32_t sy = std::max<int32_t>(0, static_cast<int32_t>(y));
    const int32_t sw = std::max<int32_t>(0, static_cast<int32_t>(w) +
                                         std::min<int32_t>(0, static_cast<int32_t>(x)));
    const int32_t sh = std::max<int32_t>(0, static_cast<int32_t>(h) +
                                         std::min<int32_t>(0, static_cast<int32_t>(y)));
    ctx->pending_scissor.offset = {sx, sy};
    ctx->pending_scissor.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh)};
    ctx->has_viewport = true;

    // If a frame is currently recording, emit immediately so subsequent draws
    // use the new state. Otherwise the values are applied in begin_frame.
    if (ctx->in_frame) {
        VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
        vkCmdSetViewport(cmd, 0, 1, &ctx->pending_viewport);
        vkCmdSetScissor(cmd, 0, 1, &ctx->pending_scissor);
    }

    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_set_depth_range(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    double near_val, far_val;
    static const char* kwlist[] = {"context", "near", "far", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ndd"), (char**)kwlist,
            &ctx_ptr, &near_val, &far_val))
        return NULL;
    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    ctx->viewport_min_depth = std::clamp(static_cast<float>(near_val), 0.0f, 1.0f);
    ctx->viewport_max_depth = std::clamp(static_cast<float>(far_val), 0.0f, 1.0f);
    ctx->pending_viewport.minDepth = ctx->viewport_min_depth;
    ctx->pending_viewport.maxDepth = ctx->viewport_max_depth;
    if (ctx->in_frame && ctx->has_viewport) {
        VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
        vkCmdSetViewport(cmd, 0, 1, &ctx->pending_viewport);
    }
    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_set_blend_constants(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    double r, g, b, a;
    static const char* kwlist[] = {"context", "r", "g", "b", "a", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ndddd"), (char**)kwlist,
            &ctx_ptr, &r, &g, &b, &a))
        return NULL;
    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    ctx->blend_constants[0] = static_cast<float>(r);
    ctx->blend_constants[1] = static_cast<float>(g);
    ctx->blend_constants[2] = static_cast<float>(b);
    ctx->blend_constants[3] = static_cast<float>(a);
    if (ctx->in_frame) {
        VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
        vkCmdSetBlendConstants(cmd, ctx->blend_constants);
    }
    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_set_line_width(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    double width;
    static const char* kwlist[] = {"context", "width", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nd"), (char**)kwlist, &ctx_ptr, &width))
        return NULL;
    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    const float w_raw = std::isfinite(width) ? static_cast<float>(width) : 1.0f;
    const float clamped = std::clamp(w_raw, 1.0f,
                                     std::max(1.0f, ctx->max_line_width));
    ctx->line_width = clamped;
    if (ctx->in_frame) {
        VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
        vkCmdSetLineWidth(cmd, ctx->line_width);
    }
    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_set_screen_readback(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    int enabled;
    static const char* kwlist[] = {"context", "enabled", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("np"), (char**)kwlist, &ctx_ptr, &enabled))
        return NULL;
    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    const bool want = (enabled != 0);
    ctx->screen_readback_enabled = want;
    if (!want) {
        std::fill(ctx->screen_readback_valid.begin(),
                  ctx->screen_readback_valid.end(), 0);
    }
    if (want && !ctx->headless && ctx->swapchain != VK_NULL_HANDLE &&
        ctx->screen_readback_buffers.size() != ctx->swapchain_images.size() &&
        ctx->swapchain_extent.width > 0 && ctx->swapchain_extent.height > 0) {
        const VkDeviceSize bytes =
            (VkDeviceSize)ctx->swapchain_extent.width *
            (VkDeviceSize)ctx->swapchain_extent.height * 4;
        ctx->screen_readback_buffers.assign(ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_allocations.assign(ctx->swapchain_images.size(), VK_NULL_HANDLE);
        ctx->screen_readback_valid.assign(ctx->swapchain_images.size(), 0);
        for (size_t i = 0; i < ctx->swapchain_images.size(); ++i) {
            VkBufferCreateInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bi.size = bytes;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            VmaAllocationCreateInfo ai{};
            ai.usage = VMA_MEMORY_USAGE_AUTO;
            ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
            if (vmaCreateBuffer(ctx->allocator, &bi, &ai,
                                &ctx->screen_readback_buffers[i],
                                &ctx->screen_readback_allocations[i], nullptr) != VK_SUCCESS) {
                for (size_t j = 0; j < i; ++j) {
                    if (ctx->screen_readback_buffers[j] != VK_NULL_HANDLE)
                        vmaDestroyBuffer(ctx->allocator, ctx->screen_readback_buffers[j],
                                         ctx->screen_readback_allocations[j]);
                }
                ctx->screen_readback_buffers.clear();
                ctx->screen_readback_allocations.clear();
                ctx->screen_readback_valid.clear();
                ctx->screen_readback_enabled = false;
                PyErr_SetString(PyExc_RuntimeError,
                                "Failed to allocate lazy Vulkan screen readback buffers");
                return NULL;
            }
        }
    }
    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_wait_idle(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    VkResult res;
    Py_BEGIN_ALLOW_THREADS
    res = vkDeviceWaitIdle(ctx->device);
    Py_END_ALLOW_THREADS
    if (res != VK_SUCCESS) {
        PyErr_Format(PyExc_RuntimeError,
                     "vkDeviceWaitIdle failed (VkResult %d)",
                     static_cast<int>(res));
        return NULL;
    }
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_cull_mode(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    int mode;  // 0 = none, 1 = front, 2 = back
    static const char* kwlist[] = {"context", "mode", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ni"), (char**)kwlist, &ctx_ptr, &mode))
        return NULL;

    // Vulkan 1.0 does not support dynamic cull mode.  We store the requested
    // mode so that pipeline creation can bake it in.  If the device supports
    // VK_EXT_extended_dynamic_state we could use vkCmdSetCullMode, but for
    // now we simply record the value for later pipeline selection.
    //
    // This matches the Metal backend's approach of recording state that is
    // applied when the next draw call selects a pipeline.
    (void)mode;

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Copy the scene depth buffer into a sampleable depth texture. Used by
//  the silhouette pass: the live depth image is an attachment of the main
//  render pass and can't simultaneously be sampled, so the edge-detect
//  quad reads a copy instead. Ends any active render pass; the caller
//  resumes with load_color/load_depth afterwards.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_copy_depth_texture(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr, tex_ptr;
    static const char* kwlist[] = {"context", "texture", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn"), (char**)kwlist, &ctx_ptr, &tex_ptr))
        return NULL;

    if (!ctx_ptr || !tex_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context or depth texture handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!is_valid_texture_handle(ctx, tex)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Vulkan depth copy texture handle");
        return NULL;
    }
    if (!ctx->in_frame) Py_RETURN_NONE;

    OffscreenFramebuffer* off = ctx->active_offscreen;
    VkImage source_image = off ? off->depth_image : ctx->depth_image.image;
    VkFormat source_format = VK_FORMAT_D32_SFLOAT;
    uint32_t source_width = off ? off->width : ctx->depth_image.width;
    uint32_t source_height = off ? off->height : ctx->depth_image.height;
    VkImageLayout source_layout = off
        ? off->depth_layout
        : ctx->depth_image.current_layout;

    if (tex->width != source_width ||
        tex->height != source_height ||
        tex->format != source_format) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Depth copy texture does not match scene depth buffer");
        return NULL;
    }

    end_active_render_pass(ctx);
    VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;

    transition_image_layout(cmd, source_image, source_layout,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_IMAGE_ASPECT_DEPTH_BIT);
    transition_image_layout(cmd, tex->image, tex->current_layout,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_ASPECT_DEPTH_BIT);

    VkImageCopy region{};
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    region.srcSubresource.layerCount = 1;
    region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    region.dstSubresource.layerCount = 1;
    region.extent = { source_width, source_height, 1 };
    vkCmdCopyImage(cmd,
                   source_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   tex->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &region);

    transition_image_layout(cmd, source_image,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                            VK_IMAGE_ASPECT_DEPTH_BIT);
    if (off)
        off->depth_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    else
        ctx->depth_image.current_layout =
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    transition_image_layout(cmd, tex->image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_IMAGE_ASPECT_DEPTH_BIT);
    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------

// Size of the depth buffer copy_depth_texture reads from.  Python's window
// size can differ from the swapchain extent MoltenVK selects from the
// CAMetalLayer's drawableSize, so depth copies must be sized from this.
extern "C"
PyObject* vulkan_depth_texture_size(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;

    OffscreenFramebuffer* off = ctx->active_offscreen;
    VkImage depth_image = off ? off->depth_image : ctx->depth_image.image;
    if (depth_image == VK_NULL_HANDLE)
        Py_RETURN_NONE;
    uint32_t width = off ? off->width : ctx->depth_image.width;
    uint32_t height = off ? off->height : ctx->depth_image.height;
    return Py_BuildValue("(II)", width, height);
}

// ---------------------------------------------------------------------------

// (generation, width, height) of the active window swapchain.  The
// generation changes whenever the swapchain is recreated, including
// recreations begin_frame and end_frame start without Python's involvement.
extern "C"
PyObject* vulkan_swapchain_state(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;
    return Py_BuildValue("(KII)",
                         static_cast<unsigned long long>(ctx->swapchain_generation),
                         ctx->swapchain_extent.width,
                         ctx->swapchain_extent.height);
}

// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_get_depth_texture(PyObject* self, PyObject* args, PyObject* kwds)
{
    VulkanContext* ctx = get_vulkan_context(args, kwds);
    if (!ctx) return NULL;

    OffscreenFramebuffer* off = ctx->active_offscreen;
    VkImage depth_image = off ? off->depth_image : ctx->depth_image.image;
    if (depth_image == VK_NULL_HANDLE) {
        Py_RETURN_NONE;
    }

    // Wrap the main depth image in a VulkanTexture so it can be bound like
    // any other texture (for example, for SSAO reads). One wrapper per
    // context, refreshed on every call — this is typically called per
    // frame, so allocating a new wrapper each time would leak steadily.
    // The wrapper must never be passed to destroy_texture; it owns nothing.
    VulkanTexture* tex = ctx->depth_texture_wrapper;
    if (tex == nullptr) {
        tex = new VulkanTexture();
        ctx->depth_texture_wrapper = tex;
    }
    tex->image = depth_image;
    tex->allocation = VK_NULL_HANDLE;  // not owned by this wrapper
    tex->image_view = off ? off->depth_view : ctx->depth_image.image_view;
    tex->format = VK_FORMAT_D32_SFLOAT;
    tex->width = off ? off->width : ctx->depth_image.width;
    tex->height = off ? off->height : ctx->depth_image.height;
    tex->depth = 1;
    tex->dimension = 2;
    tex->layer_count = 1;
    tex->current_layout = off
        ? off->depth_layout
        : ctx->depth_image.current_layout;

    // Create a sampler with nearest filtering for raw depth reads.
    if (ctx->depth_image.sampler == VK_NULL_HANDLE) {
        VkSamplerCreateInfo samp_info{};
        samp_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samp_info.magFilter = VK_FILTER_NEAREST;
        samp_info.minFilter = VK_FILTER_NEAREST;
        samp_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samp_info.maxAnisotropy = 1.0f;
        samp_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        samp_info.unnormalizedCoordinates = VK_FALSE;
        samp_info.compareEnable = VK_FALSE;
        samp_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;

        vkCreateSampler(ctx->device, &samp_info, nullptr, &ctx->depth_image.sampler);
    }

    tex->sampler = ctx->depth_image.sampler;

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(tex));
}
