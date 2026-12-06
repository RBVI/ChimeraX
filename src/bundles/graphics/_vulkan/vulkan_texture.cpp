/*
 * Vulkan texture management: create, destroy, and bind GPU textures.
 */

#include <Python.h>
#include <cstring>
#include <unordered_set>
#include "vulkan_internal.h"

// Registry of live TextureWithDevice* handles created by vulkan_create_texture.
// Prevents update/read/destroy from dereferencing stale pointers or reading past
// the end of non-owning VulkanTexture* wrappers (offscreen, scene depth, OIT).
static std::unordered_set<const void*> owned_textures;

void register_owned_texture(TextureWithDevice* tex) {
    if (tex) owned_textures.insert(tex);
}

bool is_owned_texture(const void* ptr) {
    return ptr != nullptr && owned_textures.count(ptr) != 0;
}

void unregister_owned_texture(TextureWithDevice* tex) {
    if (tex) owned_textures.erase(tex);
}

// ---------------------------------------------------------------------------
//  One-shot command buffer helpers for layout transitions.
// ---------------------------------------------------------------------------

static VkCommandBuffer begin_one_shot(VulkanContext* ctx) {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = ctx->command_pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx->device, &ai, &cmd) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS) {
        vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
        return VK_NULL_HANDLE;
    }
    return cmd;
}

static bool end_one_shot(VulkanContext* ctx, VkCommandBuffer cmd) {
    VkResult result = vkEndCommandBuffer(cmd);
    if (result == VK_SUCCESS) {
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        result = vkQueueSubmit(ctx->graphics_queue, 1, &si, VK_NULL_HANDLE);
    }
    if (result == VK_SUCCESS) {
        Py_BEGIN_ALLOW_THREADS
        result = vkQueueWaitIdle(ctx->graphics_queue);
        Py_END_ALLOW_THREADS
    }
    vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
    return result == VK_SUCCESS;
}

// ---------------------------------------------------------------------------
//  Create texture
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_create_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    int width, height;
    // format codes:
    //   0=RGBA8 1=R8 2=Depth32Float 3=Depth32+Stencil 4=R32Float
    //   5=R16_UNORM 6=R16_SFLOAT
    int format;
    int linear_filter;
    int depth_compare;
    int dimension = 2;     // 1, 2, or 3
    int depth = 1;         // for 3D textures
    int storage = 0;       // 1 = also usable as a compute-shader storage image
    int clamp_to_edge = 1; // 1 = CLAMP_TO_EDGE, 0 = REPEAT
    int cube_map = 0;      // 1 = 6-layer cubemap (VK_IMAGE_VIEW_TYPE_CUBE)

    static const char* kwlist[] = {"context", "width", "height", "format",
                                   "linear_filter", "depth_compare",
                                   "dimension", "depth", "storage",
                                   "clamp_to_edge", "cube_map", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("niiiii|iiiii"), (char**)kwlist,
            &ctx_ptr, &width, &height, &format, &linear_filter, &depth_compare,
            &dimension, &depth, &storage, &clamp_to_edge, &cube_map))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    if (width <= 0 || height <= 0 || depth <= 0) {
        PyErr_SetString(PyExc_ValueError, "Texture dimensions must be positive");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    if (cube_map) {
        if (width != height) {
            PyErr_SetString(PyExc_ValueError,
                            "Cubemap textures must have equal width and height");
            return NULL;
        }
        dimension = 2;
        depth = 1;
    } else if (dimension == 1) {
        height = 1;
        depth = 1;
    } else if (dimension != 3) {
        dimension = 2;
        depth = 1;
    }
    const uint32_t layer_count = cube_map ? 6u : 1u;
    VK_TRACE("create_texture dim=%d %dx%dx%d layers=%u fmt=%d linear=%d depth_cmp=%d storage=%d clamp=%d",
             dimension, width, height, depth, layer_count, format, linear_filter, depth_compare, storage, clamp_to_edge);

    // Map format enum to Vulkan format.
    VkFormat vk_format;
    switch (format) {
        case 0: vk_format = VK_FORMAT_R8G8B8A8_UNORM; break;
        case 1: vk_format = VK_FORMAT_R8_UNORM; break;
        case 2: vk_format = VK_FORMAT_D32_SFLOAT; break;
        case 3: vk_format = VK_FORMAT_D32_SFLOAT_S8_UINT; break;
        case 4: vk_format = VK_FORMAT_R32_SFLOAT; break;
        case 5: vk_format = VK_FORMAT_R16_UNORM; break;
        case 6: vk_format = VK_FORMAT_R16_SFLOAT; break;
        case 7: vk_format = VK_FORMAT_R16_SNORM; break;
        case 8: vk_format = VK_FORMAT_R8_SNORM;  break;
        // RGBA16F: path-tracer output/accumulation. An 8-bit accumulation
        // target quantizes away per-frame deltas once the running average
        // passes a few dozen samples, freezing convergence with banding.
        // R16G16B16A16_SFLOAT (unlike RGBA32F) has mandatory support for
        // both STORAGE_IMAGE and SAMPLED_IMAGE_FILTER_LINEAR, which the
        // denoise/blit passes rely on.
        case 9: vk_format = VK_FORMAT_R16G16B16A16_SFLOAT; break;
        // Swapchain format: used for render targets that scene pipelines
        // draw into outside the main pass (e.g. the highlight-outline
        // mask). Those pipelines are baked against the main render pass,
        // and render-pass compatibility requires matching attachment
        // formats — so the target must use the swapchain's own format.
        case 10:
            vk_format = ctx->swapchain_format;
            if (vk_format == VK_FORMAT_UNDEFINED) {
                PyErr_SetString(PyExc_RuntimeError,
                                "Cannot create swapchain-format texture without an active swapchain");
                return NULL;
            }
            break;
        default: vk_format = VK_FORMAT_R8G8B8A8_UNORM; break;
    }

    bool is_depth = (format == 2 || format == 3);
    bool has_stencil = (format == 3);

    // Image type/view depend on dimension (or cubemap).
    VkImageType image_type;
    VkImageViewType view_type;
    if (cube_map) {
        image_type = VK_IMAGE_TYPE_2D;
        view_type  = VK_IMAGE_VIEW_TYPE_CUBE;
    } else {
        switch (dimension) {
            case 1: image_type = VK_IMAGE_TYPE_1D;
                    view_type  = VK_IMAGE_VIEW_TYPE_1D; break;
            case 3: image_type = VK_IMAGE_TYPE_3D;
                    view_type  = VK_IMAGE_VIEW_TYPE_3D; break;
            default: image_type = VK_IMAGE_TYPE_2D;
                     view_type  = VK_IMAGE_VIEW_TYPE_2D; break;
        }
    }

    // Determine image usage flags.
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT
                            | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (is_depth) {
        usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    } else if (dimension == 2 && !cube_map && (format == 0 || format == 9 || format == 10)) {
        usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    // RGBA8 2D/3D textures (non-cubemap) also support STORAGE_IMAGE as a core
    // Vulkan requirement; enabling it lets GPU volume blending write directly
    // into BlendedImage target textures without extra copies.
    if (storage && !is_depth) {
        VkFormatProperties fmt_props{};
        vkGetPhysicalDeviceFormatProperties(ctx->physical_device, vk_format, &fmt_props);
        if ((fmt_props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
            PyErr_Format(PyExc_ValueError,
                         "Vulkan format %d does not support STORAGE_IMAGE usage",
                         static_cast<int>(vk_format));
            return NULL;
        }
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    } else if (!cube_map && format == 0 && (dimension == 2 || dimension == 3) && !is_depth) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }

    // Create VkImage via VMA.
    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
#ifdef __APPLE__
    // Declare Metal texture export intent at image creation time so
    // VK_EXT_metal_objects exports satisfy strict Vulkan validation / KosmicKrisp.
    VkExportMetalObjectCreateInfoEXT metal_tex_export{};
    if (ctx->metal_objects_supported) {
        metal_tex_export.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECT_CREATE_INFO_EXT;
        metal_tex_export.exportObjectType =
            VK_EXPORT_METAL_OBJECT_TYPE_METAL_TEXTURE_BIT_EXT;
        image_info.pNext = &metal_tex_export;
    }
#endif
    image_info.flags = cube_map ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    image_info.imageType = image_type;
    image_info.format = vk_format;
    image_info.extent = {static_cast<uint32_t>(width),
                         static_cast<uint32_t>(height),
                         static_cast<uint32_t>(depth)};
    image_info.mipLevels = 1;
    image_info.arrayLayers = layer_count;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = usage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_info{};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;

    VkImage image;
    VmaAllocation allocation;
    VK_TRACE("  vmaCreateImage usage=0x%x", (unsigned)usage);
    VkResult result = vmaCreateImage(ctx->allocator, &image_info, &alloc_info,
                                     &image, &allocation, nullptr);
    VK_TRACE("  vmaCreateImage -> %d image=%p alloc=%p", (int)result, (void*)image, (void*)allocation);
    if (result != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create Vulkan image");
        return NULL;
    }

    // Create image view.
    VkImageAspectFlags aspect = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                                         : VK_IMAGE_ASPECT_COLOR_BIT;

    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image;
    view_info.viewType = view_type;
    view_info.format = vk_format;
    view_info.subresourceRange.aspectMask = aspect;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.baseArrayLayer = 0;
    view_info.subresourceRange.layerCount = layer_count;

    // Broadcast the R channel of single-channel (luminance) color formats
    // to G and B so a sampler reading .rgba sees (L, L, L, 1). Mirrors the
    // OpenGL backend's GL_TEXTURE_SWIZZLE_G/B = GL_RED setup that volume
    // colormap textures rely on; data textures the shader reads with .r
    // are unaffected. Depth formats are excluded.
    //
    // Storage images are also excluded: VUID-VkWriteDescriptorSet-
    // descriptorType-00336 requires that any image view bound as
    // VK_DESCRIPTOR_TYPE_STORAGE_IMAGE be created with the identity
    // swizzle. Compute kernels that bind these as `image2D` only ever
    // touch .r, so the swizzle was useless to them anyway.
    bool single_channel_color = (format == 1 || format == 4 || format == 5 ||
                                 format == 6 || format == 7 || format == 8);
    if (single_channel_color && !storage) {
        view_info.components.g = VK_COMPONENT_SWIZZLE_R;
        view_info.components.b = VK_COMPONENT_SWIZZLE_R;
    }

    VkImageView image_view;
    VK_TRACE("  vkCreateImageView");
    result = vkCreateImageView(ctx->device, &view_info, nullptr, &image_view);
    VK_TRACE("  vkCreateImageView -> %d view=%p", (int)result, (void*)image_view);
    if (result != VK_SUCCESS) {
        vmaDestroyImage(ctx->allocator, image, allocation);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create Vulkan image view");
        return NULL;
    }

    // Create sampler. Fall back to NEAREST if linear filtering is not
    // supported for this format (e.g. D32_SFLOAT / R32_SFLOAT on some GPUs).
    VkFilter filter = (linear_filter && format_supports_linear_filter(ctx, vk_format))
        ? VK_FILTER_LINEAR
        : VK_FILTER_NEAREST;

    VkSamplerAddressMode addr_mode = (clamp_to_edge || cube_map)
        ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE
        : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerCreateInfo sampler_info{};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = filter;
    sampler_info.minFilter = filter;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = addr_mode;
    sampler_info.addressModeV = addr_mode;
    sampler_info.addressModeW = addr_mode;
    sampler_info.maxLod = 0.0f;

    if (depth_compare) {
        sampler_info.compareEnable = VK_TRUE;
        sampler_info.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
        // Match the OpenGL backend's shadow-map sampling: lookups that
        // land outside the map read a white (1.0) border and compare as
        // fully lit, rather than smearing the edge texel outward.
        sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        sampler_info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    }

    VkSampler sampler;
    VK_TRACE("  vkCreateSampler");
    result = vkCreateSampler(ctx->device, &sampler_info, nullptr, &sampler);
    VK_TRACE("  vkCreateSampler -> %d sampler=%p", (int)result, (void*)sampler);
    if (result != VK_SUCCESS) {
        vkDestroyImageView(ctx->device, image_view, nullptr);
        vmaDestroyImage(ctx->allocator, image, allocation);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create Vulkan sampler");
        return NULL;
    }

    const VkImageAspectFlags barrier_aspect = has_stencil
        ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)
        : aspect;

    // Always transition the new texture immediately via a one-shot submit so
    // tex->current_layout matches GPU state even if a subsequent mid-pass
    // update_texture / blend_texture executes via one-shot or the frame aborts.
    VkCommandBuffer cmd = begin_one_shot(ctx);
    if (cmd == VK_NULL_HANDLE) {
        vkDestroySampler(ctx->device, sampler, nullptr);
        vkDestroyImageView(ctx->device, image_view, nullptr);
        vmaDestroyImage(ctx->allocator, image, allocation);
        PyErr_SetString(PyExc_RuntimeError, "Failed to allocate Vulkan texture transition command buffer");
        return NULL;
    }
    VK_TRACE("  transition UNDEFINED->SHADER_READ_ONLY aspect=0x%x", (unsigned)barrier_aspect);
    transition_image_layout(cmd, image,
                            VK_IMAGE_LAYOUT_UNDEFINED,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            barrier_aspect,
                            layer_count);
    VK_TRACE("  end_one_shot");
    if (!end_one_shot(ctx, cmd)) {
        vkDestroySampler(ctx->device, sampler, nullptr);
        vkDestroyImageView(ctx->device, image_view, nullptr);
        vmaDestroyImage(ctx->allocator, image, allocation);
        PyErr_SetString(PyExc_RuntimeError, "Failed to transition Vulkan texture layout");
        return NULL;
    }
    VK_TRACE("  create_texture done");

    // Allocate and fill the texture struct.
    TextureWithDevice* tex = new TextureWithDevice();
    tex->image = image;
    tex->allocation = allocation;
    tex->image_view = image_view;
    tex->sampler = sampler;
    tex->format = vk_format;
    tex->width = static_cast<uint32_t>(width);
    tex->height = static_cast<uint32_t>(height);
    tex->depth = static_cast<uint32_t>(depth);
    tex->dimension = static_cast<uint32_t>(dimension);
    tex->layer_count = layer_count;
    tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    tex->device = ctx->device;
    tex->allocator = ctx->allocator;
    tex->ctx = ctx;
    ctx->live_textures.insert(tex);
    register_owned_texture(tex);

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(tex));
}

// ---------------------------------------------------------------------------
//  Upload pixel data into an existing texture via a staging buffer.
//  Caller passes a Python buffer-protocol object (numpy array) sized to
//  match the texture's full extent in the texture's pixel format.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_update_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    Py_buffer py_buf;
    int layer = -1;  // -1 = all layers (1 for 2D/3D, 6 for cubemap), or 0..layer_count-1
    static const char* kwlist[] = {"texture", "data", "layer", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ny*|i"), (char**)kwlist, &tex_ptr, &py_buf, &layer))
        return NULL;

    void* raw_tex = reinterpret_cast<void*>(tex_ptr);
    if (!is_owned_texture(raw_tex)) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Vulkan texture handle is invalid or not writable");
        return NULL;
    }
    TextureWithDevice* tex = static_cast<TextureWithDevice*>(raw_tex);
    VulkanContext* ctx = tex->ctx;
    const uint32_t total_layers = tex->layer_count > 0 ? tex->layer_count : 1u;
    if (layer >= static_cast<int>(total_layers) || layer < -1) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Texture layer index out of range");
        return NULL;
    }
    const uint32_t base_layer = (layer >= 0) ? static_cast<uint32_t>(layer) : 0u;
    const uint32_t copy_layers = (layer >= 0) ? 1u : total_layers;
    Py_ssize_t data_len = py_buf.len;
    VK_TRACE("update_texture tex=%p size=%zd %ux%ux%u layers=%u..+%u",
             (void*)tex, (Py_ssize_t)data_len,
             tex->width, tex->height, tex->depth, base_layer, copy_layers);

    // The transitions and copy below use the COLOR aspect; depth formats
    // would need the DEPTH aspect and no caller uploads to one today.
    if (tex->format == VK_FORMAT_D32_SFLOAT ||
        tex->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError,
                        "Uploading data to depth textures is not supported");
        return NULL;
    }

    Py_ssize_t texel_size;
    switch (tex->format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:  texel_size = 4; break;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM:       texel_size = 1; break;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_SNORM:      texel_size = 2; break;
        case VK_FORMAT_R32_SFLOAT:     texel_size = 4; break;
        case VK_FORMAT_R16G16B16A16_SFLOAT: texel_size = 8; break;
        default:                       texel_size = 0; break;
    }
    Py_ssize_t needed = (Py_ssize_t)tex->width * tex->height * tex->depth * copy_layers * texel_size;
    if (texel_size == 0 || data_len < needed) {
        PyBuffer_Release(&py_buf);
        PyErr_Format(PyExc_ValueError,
                     "Texture data size %zd does not match %ux%ux%u texture (need %zd)",
                     data_len, tex->width, tex->height, tex->depth, needed);
        return NULL;
    }

    // Allocate a host-visible staging buffer.
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = static_cast<VkDeviceSize>(data_len);
    bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
             | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};
    if (vmaCreateBuffer(ctx->allocator, &bi, &ai,
                        &staging, &staging_alloc, &staging_info) != VK_SUCCESS) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create texture staging buffer");
        return NULL;
    }

    // Copy CPU data into the staging buffer's mapped memory.
    if (staging_info.pMappedData) {
        memcpy(staging_info.pMappedData, py_buf.buf, data_len);
        // The staging memory may be non-coherent; flush while mapped.
        vmaFlushAllocation(ctx->allocator, staging_alloc, 0, VK_WHOLE_SIZE);
    } else {
        void* mapped = nullptr;
        if (vmaMapMemory(ctx->allocator, staging_alloc, &mapped) != VK_SUCCESS) {
            vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
            PyBuffer_Release(&py_buf);
            PyErr_SetString(PyExc_RuntimeError, "Failed to map texture staging buffer");
            return NULL;
        }
        memcpy(mapped, py_buf.buf, data_len);
        vmaFlushAllocation(ctx->allocator, staging_alloc, 0, VK_WHOLE_SIZE);
        vmaUnmapMemory(ctx->allocator, staging_alloc);
    }
    PyBuffer_Release(&py_buf);

    // Record directly into a frame that has started but has not entered its
    // render pass. This is the normal interactive-volume path. Other callers
    // retain the synchronous one-shot fallback.
    const bool record_in_frame = ctx->in_frame && !ctx->in_render_pass;
    VkCommandBuffer cmd = record_in_frame
        ? ctx->frames[ctx->current_frame].command_buffer
        : begin_one_shot(ctx);
    if (cmd == VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
        PyErr_SetString(PyExc_RuntimeError, "Failed to allocate texture upload command buffer");
        return NULL;
    }

    // Always transition from tex->current_layout when defined so any prior
    // shader reads of this image finish before vkCmdCopyBufferToImage writes
    // into it (prevents WAR hazards, and preserves untouched cubemap faces).
    VkImageLayout old_layout = tex->current_layout;
    transition_image_layout(cmd, tex->image, old_layout,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_ASPECT_COLOR_BIT,
                            total_layers);

    VkBufferImageCopy copy{};
    copy.bufferOffset = 0;
    copy.bufferRowLength = 0;     // tightly packed
    copy.bufferImageHeight = 0;
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.mipLevel = 0;
    copy.imageSubresource.baseArrayLayer = base_layer;
    copy.imageSubresource.layerCount = copy_layers;
    copy.imageOffset = {0, 0, 0};
    copy.imageExtent = {tex->width, tex->height, tex->depth};
    vkCmdCopyBufferToImage(cmd, staging, tex->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           1, &copy);

    transition_image_layout(cmd, tex->image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_IMAGE_ASPECT_COLOR_BIT,
                            total_layers);

    if (record_in_frame) {
        tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        // Keep staging alive until this frame's fence signals. It is not a
        // public/live buffer, so ownership transfers directly to the frame's
        // deferred-delete queue.
        BufferWithAllocator* pending = new BufferWithAllocator();
        pending->base.buffer = staging;
        pending->base.allocation = staging_alloc;
        pending->base.size = static_cast<VkDeviceSize>(data_len);
        pending->allocator = ctx->allocator;
        pending->ctx = ctx;
        pending->persistently_mapped = false;
        ctx->pending_deletes[ctx->current_frame].buffers.push_back(pending);
    } else {
        bool ok = end_one_shot(ctx, cmd);
        // The one-shot fallback waits for completion, so staging can be
        // destroyed immediately.
        vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
        if (!ok) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to submit texture upload");
            return NULL;
        }
        tex->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Read texture pixels through a host-visible staging buffer.
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_read_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    Py_buffer py_buf;
    static const char* kwlist[] = {"texture", "data", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nw*"), (char**)kwlist, &tex_ptr, &py_buf))
        return NULL;

    void* raw_tex = reinterpret_cast<void*>(tex_ptr);
    if (!is_owned_texture(raw_tex)) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Vulkan texture handle is invalid or not readable");
        return NULL;
    }
    TextureWithDevice* tex = static_cast<TextureWithDevice*>(raw_tex);
    VulkanContext* ctx = tex->ctx;
    if (ctx->in_frame) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError,
                        "Cannot read Vulkan texture while a frame is recording");
        return NULL;
    }
    Py_ssize_t texel_size;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    switch (tex->format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:  texel_size = 4; break;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_SNORM: texel_size = 1; break;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_SNORM: texel_size = 2; break;
        case VK_FORMAT_R32_SFLOAT: texel_size = 4; break;
        case VK_FORMAT_R16G16B16A16_SFLOAT: texel_size = 8; break;
        case VK_FORMAT_D32_SFLOAT:
            texel_size = 4;
            aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
            break;
        default: texel_size = 0; break;
    }
    const uint32_t total_layers = tex->layer_count > 0 ? tex->layer_count : 1u;
    const Py_ssize_t needed =
        (Py_ssize_t)tex->width * tex->height * tex->depth * total_layers * texel_size;
    if (texel_size == 0 || py_buf.len < needed) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError,
                        "Unsupported texture format or short read buffer");
        return NULL;
    }

    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = (VkDeviceSize)needed;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
               VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VkBuffer staging = VK_NULL_HANDLE;
    VmaAllocation staging_alloc = VK_NULL_HANDLE;
    VmaAllocationInfo staging_info{};
    if (vmaCreateBuffer(ctx->allocator, &bi, &ai, &staging,
                        &staging_alloc, &staging_info) != VK_SUCCESS) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to create texture readback buffer");
        return NULL;
    }

    VkImageLayout old_layout = tex->current_layout;
    VkImageLayout restore_layout = (old_layout == VK_IMAGE_LAYOUT_UNDEFINED)
        ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        : old_layout;
    VkCommandBuffer command = begin_one_shot(ctx);
    if (command == VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to allocate texture readback command buffer");
        return NULL;
    }
    transition_image_layout(command, tex->image, old_layout,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, aspect,
                            total_layers);
    VkBufferImageCopy copy{};
    copy.imageSubresource.aspectMask = aspect;
    copy.imageSubresource.layerCount = total_layers;
    copy.imageExtent = {tex->width, tex->height, tex->depth};
    vkCmdCopyImageToBuffer(command, tex->image,
                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging, 1, &copy);
    transition_image_layout(command, tex->image,
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            restore_layout, aspect, total_layers);
    if (!end_one_shot(ctx, command)) {
        vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError, "Texture readback submission failed");
        return NULL;
    }
    tex->current_layout = restore_layout;

    void* mapped = staging_info.pMappedData;
    bool mapped_here = false;
    if (!mapped) {
        if (vmaMapMemory(ctx->allocator, staging_alloc, &mapped) != VK_SUCCESS) {
            vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
            PyBuffer_Release(&py_buf);
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to map texture readback buffer");
            return NULL;
        }
        mapped_here = true;
    }
    vmaInvalidateAllocation(ctx->allocator, staging_alloc, 0, VK_WHOLE_SIZE);
    memcpy(py_buf.buf, mapped, needed);
    if (mapped_here)
        vmaUnmapMemory(ctx->allocator, staging_alloc);
    vmaDestroyBuffer(ctx->allocator, staging, staging_alloc);
    PyBuffer_Release(&py_buf);
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Destroy texture
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_destroy_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    static const char* kwlist[] = {"texture", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &tex_ptr))
        return NULL;

    void* raw_tex = reinterpret_cast<void*>(tex_ptr);
    VK_TRACE("destroy_texture %p", raw_tex);

    if (!is_owned_texture(raw_tex))
        Py_RETURN_NONE;
    TextureWithDevice* tex = static_cast<TextureWithDevice*>(raw_tex);
    unregister_owned_texture(tex);
    if (tex->ctx->live_textures.erase(tex) == 0)
        Py_RETURN_NONE;

    for (uint32_t i = 0; i < MAX_TEXTURE_BINDINGS; ++i) {
        if (tex->ctx->bound_textures[i] == tex) {
            tex->ctx->bound_textures[i] = nullptr;
            tex->ctx->descriptor_dirty = true;
        }
    }

    // Defer destruction until any in-flight frame that could reference
    // this texture has finished. deferred_delete_slot picks the right
    // queue depending on whether we're inside or outside frame recording.
    tex->ctx->pending_deletes[deferred_delete_slot(tex->ctx)].textures.push_back(tex);

    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_texture_identity(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    static const char* kwlist[] = {"texture", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "n", (char**)kwlist, &tex_ptr))
        return NULL;
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!tex) {
        PyErr_SetString(PyExc_ValueError, "Vulkan texture handle is 0");
        return NULL;
    }
    // Non-owning wrappers (notably scene depth) can change their image
    // without changing their Python handle.
    return Py_BuildValue("KK", (unsigned long long)(uintptr_t)tex->image,
                         (unsigned long long)(uintptr_t)tex->image_view);
}

extern "C"
PyObject* vulkan_texture_format(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    static const char* kwlist[] = {"texture", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &tex_ptr))
        return NULL;
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);
    if (!tex) {
        PyErr_SetString(PyExc_ValueError, "Vulkan texture handle is 0");
        return NULL;
    }
    return PyLong_FromLong(static_cast<long>(tex->format));
}

// ---------------------------------------------------------------------------
//  GPU 2D/3D texture blending (multichannel volume blendOnGpu parity)
// ---------------------------------------------------------------------------

struct BlendPushConstants {
    float modulation_color[4];
    float colormap_range[2];
    uint32_t use_colormap;
    uint32_t clear_dst;
};

static void destroy_blend_state(VulkanContext* ctx, VkBlendPipelineState& st) {
    if (st.pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(ctx->device, st.pipeline, nullptr);
    if (st.pipeline_layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(ctx->device, st.pipeline_layout, nullptr);
    if (st.set_layout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(ctx->device, st.set_layout, nullptr);
    if (st.descriptor_pool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(ctx->device, st.descriptor_pool, nullptr);
    st = {};
}

void destroy_blend_resources(VulkanContext* ctx) {
    destroy_blend_state(ctx, ctx->blend_2d_pipeline);
    destroy_blend_state(ctx, ctx->blend_3d_pipeline);
}

static bool ensure_blend_pipeline(VulkanContext* ctx, VkBlendPipelineState& st,
                                  const char* shader_source, const char* name) {
    if (st.compiled)
        return true;

    std::vector<uint32_t> spirv;
    std::string error;
    if (!compile_compute_glsl(shader_source, name, spirv, error)) {
        PyErr_Format(PyExc_RuntimeError,
                     "Blend compute shader compilation failed: %s", error.c_str());
        return false;
    }

    VkDescriptorSetLayoutBinding bindings[3] = {};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_info.bindingCount = 3;
    dsl_info.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &dsl_info, nullptr, &st.set_layout) != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create blend descriptor set layout");
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0;
    pc_range.size = sizeof(BlendPushConstants);

    VkPipelineLayoutCreateInfo pl_info{};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &st.set_layout;
    pl_info.pushConstantRangeCount = 1;
    pl_info.pPushConstantRanges = &pc_range;
    if (vkCreatePipelineLayout(ctx->device, &pl_info, nullptr, &st.pipeline_layout) != VK_SUCCESS) {
        destroy_blend_state(ctx, st);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create blend pipeline layout");
        return false;
    }

    VkShaderModule mod = create_shader_module(
        ctx, spirv.data(), spirv.size() * sizeof(uint32_t));
    if (mod == VK_NULL_HANDLE) {
        destroy_blend_state(ctx, st);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create blend shader module");
        return false;
    }

    VkComputePipelineCreateInfo cp_info{};
    cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp_info.stage.module = mod;
    cp_info.stage.pName = "main";
    cp_info.layout = st.pipeline_layout;

    VkResult vr = vkCreateComputePipelines(
        ctx->device, ctx->pipeline_cache, 1, &cp_info, nullptr, &st.pipeline);
    vkDestroyShaderModule(ctx->device, mod, nullptr);
    if (vr != VK_SUCCESS) {
        destroy_blend_state(ctx, st);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create blend compute pipeline");
        return false;
    }

    static constexpr uint32_t kMaxBlendSets = 64;
    VkDescriptorPoolSize pool_sizes[2] = {
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * kMaxBlendSets },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kMaxBlendSets },
    };
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = kMaxBlendSets;
    pool_info.poolSizeCount = 2;
    pool_info.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(ctx->device, &pool_info, nullptr, &st.descriptor_pool) != VK_SUCCESS) {
        destroy_blend_state(ctx, st);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create blend descriptor pool");
        return false;
    }

    st.compiled = true;
    return true;
}

extern "C"
PyObject* vulkan_blend_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr = 0;
    Py_ssize_t dst_ptr = 0;
    Py_ssize_t src_ptr = 0;
    Py_ssize_t cmap_ptr = 0;
    float mr = 1.0f, mg = 1.0f, mb = 1.0f, ma = 1.0f;
    float cmap_offset = 0.0f, cmap_scale = 1.0f;
    int use_colormap = 0;
    int clear_dst = 0;
    const char* shader_source = "";

    static const char* kwlist[] = {
        "context", "dst_texture", "src_texture", "colormap_texture",
        "mr", "mg", "mb", "ma", "cmap_offset", "cmap_scale",
        "use_colormap", "clear_dst", "shader_source", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, const_cast<char*>("nn|nnffffffiis"), (char**)kwlist,
            &ctx_ptr, &dst_ptr, &src_ptr, &cmap_ptr,
            &mr, &mg, &mb, &ma, &cmap_offset, &cmap_scale,
            &use_colormap, &clear_dst, &shader_source))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    void* raw_dst = reinterpret_cast<void*>(dst_ptr);
    if (!is_owned_texture(raw_dst)) {
        PyErr_SetString(PyExc_ValueError, "Destination blend texture is invalid");
        return NULL;
    }
    TextureWithDevice* dst = static_cast<TextureWithDevice*>(raw_dst);
    if (dst->format != VK_FORMAT_R8G8B8A8_UNORM ||
        (dst->dimension != 2 && dst->dimension != 3) ||
        dst->layer_count != 1) {
        PyErr_SetString(PyExc_ValueError,
                        "GPU volume blending requires a non-cubemap 2D or 3D RGBA8 target texture");
        return NULL;
    }

    if (ctx->in_frame && !ctx->in_render_pass) {
        if (!flush_frame_commands_internal(ctx))
            return NULL;
    }

    if (clear_dst) {
        VkCommandBuffer cmd = begin_one_shot(ctx);
        if (cmd == VK_NULL_HANDLE) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to allocate blend clear command buffer");
            return NULL;
        }
        transition_image_layout(cmd, dst->image, dst->current_layout,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
        VkClearColorValue zero{};
        VkImageSubresourceRange range{};
        range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        range.levelCount = 1;
        range.layerCount = 1;
        vkCmdClearColorImage(cmd, dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             &zero, 1, &range);
        transition_image_layout(cmd, dst->image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
        if (!end_one_shot(ctx, cmd)) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to clear blend destination texture");
            return NULL;
        }
        dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        Py_RETURN_NONE;
    }

    void* raw_src = reinterpret_cast<void*>(src_ptr);
    if (!is_owned_texture(raw_src)) {
        PyErr_SetString(PyExc_ValueError, "Source blend texture is invalid");
        return NULL;
    }
    TextureWithDevice* src = static_cast<TextureWithDevice*>(raw_src);
    if (src == dst) {
        PyErr_SetString(PyExc_ValueError,
                        "Source and destination blend textures must be distinct");
        return NULL;
    }
    if (src->dimension != dst->dimension || src->layer_count != 1) {
        PyErr_SetString(PyExc_ValueError,
                        "Source and destination blend texture dimensions must match");
        return NULL;
    }

    TextureWithDevice* cmap = nullptr;
    if (use_colormap && cmap_ptr && is_owned_texture(reinterpret_cast<void*>(cmap_ptr))) {
        TextureWithDevice* cand = reinterpret_cast<TextureWithDevice*>(cmap_ptr);
        if (cand->dimension != 1) {
            PyErr_SetString(PyExc_ValueError,
                            "Blend colormap texture must be 1D");
            return NULL;
        }
        cmap = cand;
    }

    VkBlendPipelineState& st = (dst->dimension == 3)
        ? ctx->blend_3d_pipeline
        : ctx->blend_2d_pipeline;
    if (!ensure_blend_pipeline(
            ctx, st, shader_source,
            dst->dimension == 3 ? "blend_texture_3d.comp" : "blend_texture_2d.comp"))
        return NULL;

    vkResetDescriptorPool(ctx->device, st.descriptor_pool, 0);
    VkDescriptorSetAllocateInfo ds_ai{};
    ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ds_ai.descriptorPool = st.descriptor_pool;
    ds_ai.descriptorSetCount = 1;
    ds_ai.pSetLayouts = &st.set_layout;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(ctx->device, &ds_ai, &dset) != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to allocate blend descriptor set");
        return NULL;
    }

    VkDescriptorImageInfo src_info{};
    src_info.sampler = src->sampler;
    src_info.imageView = src->image_view;
    src_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo cmap_info{};
    if (cmap != nullptr) {
        cmap_info.sampler = cmap->sampler;
        cmap_info.imageView = cmap->image_view;
        cmap_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    } else {
        dummy_image_info_for_binding(ctx, 6, cmap_info);
    }

    VkDescriptorImageInfo dst_info{};
    dst_info.imageView = dst->image_view;
    dst_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet writes[3] = {};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = dset;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &src_info;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = dset;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &cmap_info;

    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = dset;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[2].pImageInfo = &dst_info;

    vkUpdateDescriptorSets(ctx->device, 3, writes, 0, nullptr);

    VkCommandBuffer cmd = begin_one_shot(ctx);
    if (cmd == VK_NULL_HANDLE) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to allocate blend command buffer");
        return NULL;
    }

    if (src->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        transition_image_layout(cmd, src->image, src->current_layout,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    }
    if (cmap != nullptr && cmap->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        transition_image_layout(cmd, cmap->image, cmap->current_layout,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);
    }
    transition_image_layout(cmd, dst->image, dst->current_layout,
                            VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_ASPECT_COLOR_BIT);

    BlendPushConstants pc{};
    pc.modulation_color[0] = mr;
    pc.modulation_color[1] = mg;
    pc.modulation_color[2] = mb;
    pc.modulation_color[3] = ma;
    pc.colormap_range[0] = cmap_offset;
    pc.colormap_range[1] = cmap_scale;
    pc.use_colormap = (use_colormap && cmap != nullptr) ? 1u : 0u;
    pc.clear_dst = 0u;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            st.pipeline_layout, 0, 1, &dset, 0, nullptr);
    vkCmdPushConstants(cmd, st.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);

    if (dst->dimension == 3) {
        vkCmdDispatch(cmd, (dst->width + 7u) / 8u, (dst->height + 7u) / 8u,
                      (dst->depth + 3u) / 4u);
    } else {
        vkCmdDispatch(cmd, (dst->width + 15u) / 16u, (dst->height + 15u) / 16u, 1u);
    }

    transition_image_layout(cmd, dst->image, VK_IMAGE_LAYOUT_GENERAL,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_IMAGE_ASPECT_COLOR_BIT);

    if (!end_one_shot(ctx, cmd)) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to submit blend compute dispatch");
        return NULL;
    }
    src->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (cmap != nullptr)
        cmap->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    Py_RETURN_NONE;
}

// Record clear + N channel blend dispatches in a single command buffer and
// single queue submission (eliminates per-channel vkQueueWaitIdle stalls).
extern "C"
PyObject* vulkan_blend_texture_batch(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr = 0;
    Py_ssize_t dst_ptr = 0;
    PyObject* ops_obj = nullptr;
    const char* shader_source = "";
    int clear_dst = 1;

    static const char* kwlist[] = {
        "context", "dst_texture", "ops", "shader_source", "clear_dst", NULL
    };
    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, const_cast<char*>("nnOs|p"), (char**)kwlist,
            &ctx_ptr, &dst_ptr, &ops_obj, &shader_source, &clear_dst))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    void* raw_dst = reinterpret_cast<void*>(dst_ptr);
    if (!is_owned_texture(raw_dst)) {
        PyErr_SetString(PyExc_ValueError, "Destination blend texture is invalid");
        return NULL;
    }
    TextureWithDevice* dst = static_cast<TextureWithDevice*>(raw_dst);
    if (dst->format != VK_FORMAT_R8G8B8A8_UNORM ||
        (dst->dimension != 2 && dst->dimension != 3) ||
        dst->layer_count != 1) {
        PyErr_SetString(PyExc_ValueError,
                        "GPU volume blending requires a non-cubemap 2D or 3D RGBA8 target texture");
        return NULL;
    }

    PyObject* fast = PySequence_Fast(ops_obj, "ops must be a sequence");
    if (!fast) return NULL;
    const Py_ssize_t n_ops = PySequence_Fast_GET_SIZE(fast);

    struct ParsedOp {
        TextureWithDevice* src;
        TextureWithDevice* cmap;
        BlendPushConstants pc;
    };
    std::vector<ParsedOp> ops;
    ops.reserve(static_cast<size_t>(n_ops));
    for (Py_ssize_t i = 0; i < n_ops; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        Py_ssize_t src_ptr = 0, cmap_ptr = 0;
        float mr = 1, mg = 1, mb = 1, ma = 1, co = 0, cs = 1;
        int use_cmap = 0;
        if (!PyArg_ParseTuple(item, "nnffffffi",
                              &src_ptr, &cmap_ptr, &mr, &mg, &mb, &ma,
                              &co, &cs, &use_cmap)) {
            Py_DECREF(fast);
            return NULL;
        }
        void* raw_src = reinterpret_cast<void*>(src_ptr);
        if (!is_owned_texture(raw_src)) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError, "Source blend texture is invalid");
            return NULL;
        }
        TextureWithDevice* src = static_cast<TextureWithDevice*>(raw_src);
        if (src == dst) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError,
                            "Source and destination blend textures must be distinct");
            return NULL;
        }
        if (src->dimension != dst->dimension || src->layer_count != 1) {
            Py_DECREF(fast);
            PyErr_SetString(PyExc_ValueError,
                            "Source and destination blend texture dimensions must match");
            return NULL;
        }
        TextureWithDevice* cmap = nullptr;
        if (use_cmap && cmap_ptr && is_owned_texture(reinterpret_cast<void*>(cmap_ptr))) {
            TextureWithDevice* cand = reinterpret_cast<TextureWithDevice*>(cmap_ptr);
            if (cand->dimension != 1) {
                Py_DECREF(fast);
                PyErr_SetString(PyExc_ValueError,
                                "Blend colormap texture must be 1D");
                return NULL;
            }
            cmap = cand;
        }
        ParsedOp op{};
        op.src = src;
        op.cmap = cmap;
        op.pc.modulation_color[0] = mr;
        op.pc.modulation_color[1] = mg;
        op.pc.modulation_color[2] = mb;
        op.pc.modulation_color[3] = ma;
        op.pc.colormap_range[0] = co;
        op.pc.colormap_range[1] = cs;
        op.pc.use_colormap = (use_cmap && cmap != nullptr) ? 1u : 0u;
        op.pc.clear_dst = 0u;
        ops.push_back(op);
    }
    Py_DECREF(fast);

    bool need_clear = (clear_dst != 0);
    if (!need_clear && ops.empty())
        Py_RETURN_NONE;

    if (ctx->in_frame && !ctx->in_render_pass) {
        if (!flush_frame_commands_internal(ctx))
            return NULL;
    }

    VkBlendPipelineState& st = (dst->dimension == 3)
        ? ctx->blend_3d_pipeline
        : ctx->blend_2d_pipeline;
    if (!ops.empty()) {
        if (!ensure_blend_pipeline(
                ctx, st, shader_source,
                dst->dimension == 3 ? "blend_texture_3d.comp" : "blend_texture_2d.comp"))
            return NULL;
    }

    // Submit in chunks of up to 64 descriptor sets (typically 1 single submit).
    constexpr size_t kChunk = 64;
    size_t idx = 0;
    do {
        const size_t end = std::min(ops.size(), idx + kChunk);
        const size_t count = end - idx;

        VkCommandBuffer cmd = begin_one_shot(ctx);
        if (cmd == VK_NULL_HANDLE) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to allocate blend batch command buffer");
            return NULL;
        }

        VkImageLayout tracked_dst_layout = dst->current_layout;
        std::unordered_set<TextureWithDevice*> transitioned_srcs;

        if (need_clear) {
            transition_image_layout(cmd, dst->image, tracked_dst_layout,
                                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                    VK_IMAGE_ASPECT_COLOR_BIT);
            VkClearColorValue zero{};
            VkImageSubresourceRange range{};
            range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            range.levelCount = 1;
            range.layerCount = 1;
            vkCmdClearColorImage(cmd, dst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 &zero, 1, &range);
            tracked_dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            need_clear = false;
        }

        if (count > 0) {
            vkResetDescriptorPool(ctx->device, st.descriptor_pool, 0);
            transition_image_layout(cmd, dst->image, tracked_dst_layout,
                                    VK_IMAGE_LAYOUT_GENERAL,
                                    VK_IMAGE_ASPECT_COLOR_BIT);
            tracked_dst_layout = VK_IMAGE_LAYOUT_GENERAL;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline);

            const uint32_t gx = (dst->dimension == 3) ? (dst->width + 7u) / 8u : (dst->width + 15u) / 16u;
            const uint32_t gy = (dst->dimension == 3) ? (dst->height + 7u) / 8u : (dst->height + 15u) / 16u;
            const uint32_t gz = (dst->dimension == 3) ? (dst->depth + 3u) / 4u : 1u;

            for (size_t j = 0; j < count; ++j) {
                ParsedOp& op = ops[idx + j];
                if (op.src->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                    transitioned_srcs.insert(op.src).second) {
                    transition_image_layout(cmd, op.src->image, op.src->current_layout,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_IMAGE_ASPECT_COLOR_BIT);
                }
                if (op.cmap != nullptr &&
                    op.cmap->current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                    transitioned_srcs.insert(op.cmap).second) {
                    transition_image_layout(cmd, op.cmap->image, op.cmap->current_layout,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_IMAGE_ASPECT_COLOR_BIT);
                }

                VkDescriptorSetAllocateInfo ds_ai{};
                ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                ds_ai.descriptorPool = st.descriptor_pool;
                ds_ai.descriptorSetCount = 1;
                ds_ai.pSetLayouts = &st.set_layout;
                VkDescriptorSet dset = VK_NULL_HANDLE;
                if (vkAllocateDescriptorSets(ctx->device, &ds_ai, &dset) != VK_SUCCESS) {
                    vkEndCommandBuffer(cmd);
                    vkFreeCommandBuffers(ctx->device, ctx->command_pool, 1, &cmd);
                    PyErr_SetString(PyExc_RuntimeError, "Failed to allocate batch blend descriptor set");
                    return NULL;
                }

                VkDescriptorImageInfo src_info{};
                src_info.sampler = op.src->sampler;
                src_info.imageView = op.src->image_view;
                src_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                VkDescriptorImageInfo cmap_info{};
                if (op.cmap != nullptr) {
                    cmap_info.sampler = op.cmap->sampler;
                    cmap_info.imageView = op.cmap->image_view;
                    cmap_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                } else {
                    dummy_image_info_for_binding(ctx, 6, cmap_info);
                }

                VkDescriptorImageInfo dst_info{};
                dst_info.imageView = dst->image_view;
                dst_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

                VkWriteDescriptorSet writes[3] = {};
                writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[0].dstSet = dset;
                writes[0].dstBinding = 0;
                writes[0].descriptorCount = 1;
                writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[0].pImageInfo = &src_info;

                writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[1].dstSet = dset;
                writes[1].dstBinding = 1;
                writes[1].descriptorCount = 1;
                writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writes[1].pImageInfo = &cmap_info;

                writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[2].dstSet = dset;
                writes[2].dstBinding = 2;
                writes[2].descriptorCount = 1;
                writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[2].pImageInfo = &dst_info;

                vkUpdateDescriptorSets(ctx->device, 3, writes, 0, nullptr);

                if (j > 0) {
                    VkMemoryBarrier mem_barrier{};
                    mem_barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    mem_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    mem_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    vkCmdPipelineBarrier(cmd,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &mem_barrier, 0, nullptr, 0, nullptr);
                }

                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                        st.pipeline_layout, 0, 1, &dset, 0, nullptr);
                vkCmdPushConstants(cmd, st.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(op.pc), &op.pc);
                vkCmdDispatch(cmd, gx, gy, gz);
            }
        }

        transition_image_layout(cmd, dst->image, tracked_dst_layout,
                                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_ASPECT_COLOR_BIT);

        if (!end_one_shot(ctx, cmd)) {
            PyErr_SetString(PyExc_RuntimeError, "Failed to submit blend batch dispatch");
            return NULL;
        }
        dst->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        for (TextureWithDevice* t : transitioned_srcs)
            t->current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        idx = end;
    } while (idx < ops.size());

    Py_RETURN_NONE;
}
