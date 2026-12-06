/*
 * Vulkan buffer management: create, update, destroy GPU buffers.
 * Draw command recording and descriptor set binding.
 */

#include <Python.h>
#include "vulkan_internal.h"

#include <cstring>
#include <unordered_map>

// BufferWithAllocator is declared in vulkan_internal.h so the
// deferred-deletion queue can free buffers without a back-reference here.

static Py_ssize_t next_buffer_handle = 1;
static std::unordered_map<Py_ssize_t, BufferWithAllocator*> buffer_handles;
static std::unordered_map<BufferWithAllocator*, Py_ssize_t> buffer_handle_ids;

Py_ssize_t register_buffer_handle(BufferWithAllocator* buffer) {
    const Py_ssize_t handle = next_buffer_handle++;
    buffer_handles.emplace(handle, buffer);
    buffer_handle_ids.emplace(buffer, handle);
    return handle;
}

BufferWithAllocator* resolve_buffer_handle(Py_ssize_t handle, bool set_error) {
    auto found = buffer_handles.find(handle);
    if (found != buffer_handles.end())
        return found->second;
    if (set_error)
        PyErr_SetString(PyExc_ValueError, "Vulkan buffer handle is no longer valid");
    return nullptr;
}

void unregister_buffer_handle(BufferWithAllocator* buffer) {
    auto found = buffer_handle_ids.find(buffer);
    if (found == buffer_handle_ids.end())
        return;
    buffer_handles.erase(found->second);
    buffer_handle_ids.erase(found);
}

// ---------------------------------------------------------------------------
//  Buffer create / update / destroy
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_create_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    Py_buffer py_buf;
    static const char* kwlist[] = {"context", "data", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ny*"), (char**)kwlist, &ctx_ptr, &py_buf))
        return NULL;

    if (!ctx_ptr) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    Py_ssize_t data_len = py_buf.len;
    VK_TRACE("create_buffer size=%zd", (Py_ssize_t)data_len);

    if (data_len <= 0) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Buffer size must be positive");
        return NULL;
    }

    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = data_len;
    buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                      | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                      | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                      | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_info = {};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
#ifdef __APPLE__
    if (ctx->metal_objects_supported && ctx->metal_export_buffer_pool != VK_NULL_HANDLE) {
        alloc_info.pool = ctx->metal_export_buffer_pool;
    }
#endif

    VkBuffer vk_buffer;
    VmaAllocation allocation;
    VkResult result = vmaCreateBuffer(ctx->allocator, &buffer_info, &alloc_info,
                                      &vk_buffer, &allocation, nullptr);
    if (result != VK_SUCCESS) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create Vulkan buffer");
        return NULL;
    }

    // Copy data into the buffer.
    void* mapped = nullptr;
    result = vmaMapMemory(ctx->allocator, allocation, &mapped);
    if (result != VK_SUCCESS) {
        vmaDestroyBuffer(ctx->allocator, vk_buffer, allocation);
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to map Vulkan buffer memory");
        return NULL;
    }
    memcpy(mapped, py_buf.buf, data_len);
    // HOST_ACCESS_SEQUENTIAL_WRITE does not guarantee a HOST_COHERENT
    // memory type; flush while still mapped (VUID-VkMappedMemoryRange-memory-00684).
    vmaFlushAllocation(ctx->allocator, allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(ctx->allocator, allocation);

    PyBuffer_Release(&py_buf);

    BufferWithAllocator* bwa = new BufferWithAllocator();
    bwa->base.buffer = vk_buffer;
    bwa->base.allocation = allocation;
    bwa->base.size = static_cast<VkDeviceSize>(data_len);
    bwa->allocator = ctx->allocator;
    bwa->ctx = ctx;
    bwa->persistently_mapped = false;
    ctx->live_buffers.insert(bwa);
    VK_TRACE("create_buffer done bwa=%p", (void*)bwa);

    return PyLong_FromSsize_t(register_buffer_handle(bwa));
}

// ---------------------------------------------------------------------------
//  Create a persistently-mapped buffer.  Returns (buffer_handle, mapped_ptr)
//  so the caller can write directly into GPU-visible memory (e.g. from a
//  C-level surface generator) without an intermediate numpy copy.
// ---------------------------------------------------------------------------
extern "C"
PyObject* vulkan_create_mapped_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    Py_ssize_t size_bytes;
    static const char* kwlist[] = {"context", "size", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn"), (char**)kwlist, &ctx_ptr, &size_bytes))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);

    if (size_bytes <= 0) {
        PyErr_SetString(PyExc_ValueError, "Buffer size must be positive");
        return NULL;
    }

    VkBufferCreateInfo buffer_info = {};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size_bytes;
    buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                      | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                      | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                      | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo alloc_info = {};
    alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
    alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                     | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    // The caller writes through the returned raw pointer for the buffer's
    // whole lifetime with no flush hook, so the memory must be coherent —
    // on a non-coherent type the GPU would read stale data.
    alloc_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                             | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
#ifdef __APPLE__
    if (ctx->metal_objects_supported && ctx->metal_export_buffer_pool != VK_NULL_HANDLE) {
        alloc_info.pool = ctx->metal_export_buffer_pool;
    }
#endif

    VkBuffer vk_buffer;
    VmaAllocation allocation;
    VmaAllocationInfo ai;
    VkResult result = vmaCreateBuffer(ctx->allocator, &buffer_info, &alloc_info,
                                      &vk_buffer, &allocation, &ai);
    if (result != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create mapped Vulkan buffer");
        return NULL;
    }

    BufferWithAllocator* bwa = new BufferWithAllocator();
    bwa->base.buffer = vk_buffer;
    bwa->base.allocation = allocation;
    bwa->base.size = static_cast<VkDeviceSize>(size_bytes);
    bwa->allocator = ctx->allocator;
    bwa->ctx = ctx;
    bwa->persistently_mapped = true;
    ctx->live_buffers.insert(bwa);

    return Py_BuildValue("nn",
        register_buffer_handle(bwa),
        reinterpret_cast<Py_ssize_t>(ai.pMappedData));
}

extern "C"
PyObject* vulkan_update_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t buf_ptr;
    Py_buffer py_buf;
    static const char* kwlist[] = {"buffer", "data", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("ny*"), (char**)kwlist, &buf_ptr, &py_buf))
        return NULL;

    BufferWithAllocator* bwa = resolve_buffer_handle(buf_ptr);
    if (!bwa) {
        PyBuffer_Release(&py_buf);
        return NULL;
    }

    if (py_buf.len <= 0) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Buffer size must be positive");
        return NULL;
    }

    // Writing in place would race the GPU: with two frames in flight, only
    // the current slot's fence has been waited on, so the previous frame's
    // commands may still be reading this exact buffer as vertex/index/UBO
    // data. Orphan instead: allocate a fresh VkBuffer inside the wrapper
    // and queue the old one on the deferred-delete queue, whose drain is
    // gated by the in-flight fences. Future binds read bwa->base.buffer at
    // record time, so they pick up the new buffer automatically.
    //
    // Persistently-mapped buffers are exempt: Python holds their raw
    // mapped pointer, so the allocation must stay put. Their writers are
    // responsible for not scribbling over in-flight data.
    if (!bwa->persistently_mapped) {
        VkBufferCreateInfo buffer_info = {};
        buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_info.size = py_buf.len;
        buffer_info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
                          | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
                          | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
                          | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VmaAllocationCreateInfo alloc_info = {};
        alloc_info.usage = VMA_MEMORY_USAGE_AUTO;
        alloc_info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
#ifdef __APPLE__
        if (bwa->ctx->metal_objects_supported &&
            bwa->ctx->metal_export_buffer_pool != VK_NULL_HANDLE) {
            alloc_info.pool = bwa->ctx->metal_export_buffer_pool;
        }
#endif

        VkBuffer new_buffer;
        VmaAllocation new_allocation;
        VkResult vr = vmaCreateBuffer(bwa->allocator, &buffer_info, &alloc_info,
                                      &new_buffer, &new_allocation, nullptr);
        if (vr != VK_SUCCESS) {
            PyBuffer_Release(&py_buf);
            PyErr_SetString(PyExc_RuntimeError,
                            "Failed to allocate Vulkan buffer for update");
            return NULL;
        }

        void* mapped = nullptr;
        VkResult map_res = vmaMapMemory(bwa->allocator, new_allocation, &mapped);
        if (map_res != VK_SUCCESS) {
            vmaDestroyBuffer(bwa->allocator, new_buffer, new_allocation);
            PyBuffer_Release(&py_buf);
            PyErr_SetString(PyExc_RuntimeError, "Failed to map Vulkan buffer for update");
            return NULL;
        }
        memcpy(mapped, py_buf.buf, py_buf.len);
        vmaFlushAllocation(bwa->allocator, new_allocation, 0, VK_WHOLE_SIZE);
        vmaUnmapMemory(bwa->allocator, new_allocation);

        // Hand the old handles to the deferred-delete queue via a
        // throwaway wrapper; the live wrapper keeps its identity for
        // Python and now points at the new buffer.
        BufferWithAllocator* old = new BufferWithAllocator();
        old->base = bwa->base;
        old->allocator = bwa->allocator;
        old->ctx = bwa->ctx;
        old->persistently_mapped = false;
        bwa->ctx->pending_deletes[deferred_delete_slot(bwa->ctx)].buffers.push_back(old);

        bwa->base.buffer = new_buffer;
        bwa->base.allocation = new_allocation;
        bwa->base.size = static_cast<VkDeviceSize>(py_buf.len);

        // If this wrapper is currently bound as a UBO/SSBO, force a fresh
        // descriptor set so subsequent draws see the orphaned new VkBuffer.
        for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i) {
            if (bwa->ctx->bound_ubo_buffers[i] == &bwa->base) {
                bwa->ctx->descriptor_dirty = true;
                break;
            }
        }

        PyBuffer_Release(&py_buf);
        Py_RETURN_NONE;
    } else if (static_cast<VkDeviceSize>(py_buf.len) > bwa->base.size) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError,
                        "Buffer too small for update; recreate instead");
        return NULL;
    }

    void* mapped = nullptr;
    VkResult result = vmaMapMemory(bwa->allocator, bwa->base.allocation, &mapped);
    if (result != VK_SUCCESS) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_RuntimeError, "Failed to map Vulkan buffer for update");
        return NULL;
    }
    memcpy(mapped, py_buf.buf, py_buf.len);
    vmaFlushAllocation(bwa->allocator, bwa->base.allocation, 0, VK_WHOLE_SIZE);
    vmaUnmapMemory(bwa->allocator, bwa->base.allocation);

    PyBuffer_Release(&py_buf);
    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_destroy_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t buf_ptr;
    static const char* kwlist[] = {"buffer", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &buf_ptr))
        return NULL;

    BufferWithAllocator* bwa = resolve_buffer_handle(buf_ptr, false);
    if (!bwa)
        Py_RETURN_NONE;
    unregister_buffer_handle(bwa);
    if (bwa->ctx->live_buffers.erase(bwa) == 0)
        Py_RETURN_NONE;

    for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i) {
        if (bwa->ctx->bound_ubo_buffers[i] == &bwa->base) {
            bwa->ctx->bound_ubo_buffers[i] = nullptr;
            bwa->ctx->bound_ubo_offsets[i] = 0;
            bwa->ctx->descriptor_dirty = true;
        }
    }

    // Queue for destruction once any in-flight frame that could reference
    // this buffer has retired. deferred_delete_slot routes to the slot
    // currently in flight (or being recorded), so the next reuse of that
    // slot's fence is what gates the actual vkDestroyBuffer.
    bwa->ctx->pending_deletes[deferred_delete_slot(bwa->ctx)].buffers.push_back(bwa);

    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_get_buffer_device_memory(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t buf_ptr;
    static const char* kwlist[] = {"buffer", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &buf_ptr))
        return NULL;

    if (!buf_ptr) {
        PyErr_SetString(PyExc_ValueError, "buffer handle is NULL");
        return NULL;
    }
    BufferWithAllocator* bwa = resolve_buffer_handle(buf_ptr);
    if (!bwa)
        return NULL;
    VmaAllocationInfo alloc_info;
    vmaGetAllocationInfo(bwa->allocator, bwa->base.allocation, &alloc_info);

    // Return (device_memory, offset) — VMA may sub-allocate from a larger
    // block, so the caller needs the offset to find the data.
    return Py_BuildValue("Kn",
        reinterpret_cast<unsigned long long>(alloc_info.deviceMemory),
        static_cast<Py_ssize_t>(alloc_info.offset));
}

// ---------------------------------------------------------------------------
//  Draw state binding
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_vertex_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr, buf_ptr;
    int index;
    // Offset is a byte offset into the buffer; parse as Py_ssize_t — a
    // 32-bit int truncates past 2GB, and large meshes get there.
    Py_ssize_t offset;
    static const char* kwlist[] = {"context", "buffer", "index", "offset", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nnin"), (char**)kwlist,
            &ctx_ptr, &buf_ptr, &index, &offset))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    BufferWithAllocator* bwa = resolve_buffer_handle(buf_ptr);
    if (!bwa)
        return NULL;
    if (bwa->ctx != ctx) {
        PyErr_SetString(PyExc_ValueError,
                        "Vertex buffer belongs to a different Vulkan context");
        return NULL;
    }
    VulkanBuffer* buf = &bwa->base;

    if (index < 0 || index >= 16) {
        PyErr_Format(PyExc_ValueError, "Vertex buffer binding %d out of range", index);
        return NULL;
    }
    if (offset < 0 || static_cast<VkDeviceSize>(offset) >= buf->size) {
        PyErr_Format(PyExc_ValueError, "Vertex buffer offset %zd out of range", offset);
        return NULL;
    }

    // Recording into the command buffer is only valid while a frame is
    // being recorded; between end_frame and begin_frame the buffer is not
    // in the recording state.
    if (!ctx->in_frame)
        Py_RETURN_NONE;

    VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
    VkDeviceSize vk_offset = static_cast<VkDeviceSize>(offset);
    vkCmdBindVertexBuffers(cmd, static_cast<uint32_t>(index), 1,
                           &buf->buffer, &vk_offset);

    Py_RETURN_NONE;
}

extern "C"
PyObject* vulkan_set_descriptor_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr, buf_ptr;
    int index;
    Py_ssize_t offset;
    static const char* kwlist[] = {"context", "buffer", "index", "offset", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nnin"), (char**)kwlist,
            &ctx_ptr, &buf_ptr, &index, &offset))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    BufferWithAllocator* bwa = resolve_buffer_handle(buf_ptr);
    if (!bwa)
        return NULL;
    if (bwa->ctx != ctx) {
        PyErr_SetString(PyExc_ValueError,
                        "Descriptor buffer belongs to a different Vulkan context");
        return NULL;
    }
    VulkanBuffer* buf = &bwa->base;

    if (index < 0 || index >= static_cast<int>(MAX_UBO_BINDINGS)) {
        PyErr_Format(PyExc_ValueError,
                     "UBO index %d out of range [0, %u)", index, MAX_UBO_BINDINGS);
        return NULL;
    }
    if (offset < 0 || static_cast<VkDeviceSize>(offset) >= buf->size) {
        PyErr_Format(PyExc_ValueError,
                     "UBO offset %zd out of range for buffer size %zu",
                     offset, static_cast<size_t>(buf->size));
        return NULL;
    }
    const VkDeviceSize req_align =
        (set0_descriptor_type(static_cast<uint32_t>(index)) == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            ? std::max<VkDeviceSize>(ctx->min_ssbo_offset_alignment, 1)
            : std::max<VkDeviceSize>(ctx->min_ubo_offset_alignment, 1);
    if ((static_cast<VkDeviceSize>(offset) % req_align) != 0) {
        PyErr_Format(PyExc_ValueError,
                     "Descriptor buffer offset %zd is not aligned to %zu bytes",
                     offset, static_cast<size_t>(req_align));
        return NULL;
    }

    ctx->bound_ubo_buffers[index] = buf;
    ctx->bound_ubo_offsets[index] = static_cast<VkDeviceSize>(offset);
    ctx->bound_ubo_ranges[index] = 0;
    ctx->descriptor_dirty = true;
    VK_TRACE("set_descriptor_buffer index=%d buf=%p size=%zd",
             index, (void*)buf, (Py_ssize_t)buf->size);

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Per-frame persistently-mapped linear UBO ring arena.
//  Sub-allocates aligned slices inside the current frame slot's ring buffer
//  so per-draw uniform uploads incur zero VMA allocations/destructions.
// ---------------------------------------------------------------------------

static constexpr VkDeviceSize kUniformRingChunkBytes = 2u * 1024u * 1024u;

void reset_uniform_ring(VulkanContext* ctx, uint32_t frame_index) {
    if (frame_index >= MAX_FRAMES_IN_FLIGHT)
        return;
    UniformRing& ring = ctx->uniform_rings[frame_index];
    for (auto& chunk : ring.chunks)
        chunk->offset = 0;
    ring.active_chunk = 0;
}

void destroy_uniform_rings(VulkanContext* ctx) {
    for (uint32_t f = 0; f < MAX_FRAMES_IN_FLIGHT; ++f) {
        UniformRing& ring = ctx->uniform_rings[f];
        for (auto& chunk : ring.chunks) {
            if (chunk && chunk->buf.buffer != VK_NULL_HANDLE) {
                vmaDestroyBuffer(ctx->allocator, chunk->buf.buffer, chunk->buf.allocation);
            }
        }
        ring.chunks.clear();
        ring.active_chunk = 0;
    }
}

static UniformRingChunk* alloc_uniform_ring_chunk(VulkanContext* ctx,
                                                  UniformRing& ring,
                                                  VkDeviceSize min_bytes) {
    VkDeviceSize cap = std::max(kUniformRingChunkBytes, min_bytes);
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = cap;
    bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo ai{};
    ai.usage = VMA_MEMORY_USAGE_AUTO;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
             | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                     | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    auto chunk = std::make_unique<UniformRingChunk>();
    VmaAllocationInfo vma_info{};
    if (vmaCreateBuffer(ctx->allocator, &bi, &ai,
                        &chunk->buf.buffer, &chunk->buf.allocation,
                        &vma_info) != VK_SUCCESS) {
        return nullptr;
    }
    chunk->buf.size = cap;
    chunk->mapped = vma_info.pMappedData;
    chunk->capacity = cap;
    chunk->offset = 0;
    UniformRingChunk* raw = chunk.get();
    ring.chunks.push_back(std::move(chunk));
    return raw;
}

extern "C"
PyObject* vulkan_upload_uniform(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    int index;
    Py_buffer py_buf;
    static const char* kwlist[] = {"context", "index", "data", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("niy*"), (char**)kwlist,
            &ctx_ptr, &index, &py_buf))
        return NULL;

    if (!ctx_ptr) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    if (index < 0 || index >= static_cast<int>(MAX_UBO_BINDINGS)) {
        PyBuffer_Release(&py_buf);
        PyErr_Format(PyExc_ValueError,
                     "UBO index %d out of range [0, %u)", index, MAX_UBO_BINDINGS);
        return NULL;
    }
    if (set0_descriptor_type(static_cast<uint32_t>(index)) != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
        PyBuffer_Release(&py_buf);
        PyErr_Format(PyExc_ValueError, "Binding %d is not a UBO slot", index);
        return NULL;
    }
    if (py_buf.len <= 0) {
        PyBuffer_Release(&py_buf);
        PyErr_SetString(PyExc_ValueError, "Uniform data size must be positive");
        return NULL;
    }

    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    if (!ctx->in_frame) {
        PyBuffer_Release(&py_buf);
        Py_RETURN_FALSE;
    }

    const VkDeviceSize size = static_cast<VkDeviceSize>(py_buf.len);
    const VkDeviceSize align = std::max<VkDeviceSize>(ctx->min_ubo_offset_alignment, 16);
    const VkDeviceSize aligned_size = (size + align - 1) & ~(align - 1);

    UniformRing& ring = ctx->uniform_rings[ctx->current_frame];
    UniformRingChunk* target = nullptr;
    while (ring.active_chunk < ring.chunks.size()) {
        UniformRingChunk* c = ring.chunks[ring.active_chunk].get();
        if (c->offset + aligned_size <= c->capacity) {
            target = c;
            break;
        }
        ring.active_chunk++;
    }
    if (!target) {
        target = alloc_uniform_ring_chunk(ctx, ring, aligned_size);
        if (!target) {
            PyBuffer_Release(&py_buf);
            PyErr_SetString(PyExc_RuntimeError, "Failed to grow Vulkan uniform ring buffer");
            return NULL;
        }
        ring.active_chunk = ring.chunks.size() - 1;
    }

    const VkDeviceSize offset = target->offset;
    memcpy(static_cast<char*>(target->mapped) + offset, py_buf.buf, size);
    target->offset += aligned_size;
    PyBuffer_Release(&py_buf);

    ctx->bound_ubo_buffers[index] = &target->buf;
    ctx->bound_ubo_offsets[index] = offset;
    ctx->bound_ubo_ranges[index] = size;
    ctx->descriptor_dirty = true;
    Py_RETURN_TRUE;
}

extern "C"
PyObject* vulkan_set_fragment_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr, tex_ptr;
    int index;
    static const char* kwlist[] = {"context", "texture", "index", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nni"), (char**)kwlist,
            &ctx_ptr, &tex_ptr, &index))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanTexture* tex = reinterpret_cast<VulkanTexture*>(tex_ptr);

    if (index < 0 || index >= static_cast<int>(MAX_TEXTURE_BINDINGS)) {
        PyErr_Format(PyExc_ValueError,
                     "Texture index %d out of range [0, %u)", index, MAX_TEXTURE_BINDINGS);
        return NULL;
    }
    if (tex != nullptr && !is_valid_texture_handle(ctx, tex)) {
        PyErr_SetString(PyExc_ValueError, "Vulkan texture handle is no longer valid");
        return NULL;
    }

    ctx->bound_textures[index] = tex;
    ctx->descriptor_dirty = true;
    VK_TRACE("set_fragment_texture index=%d tex=%p", index, (void*)tex);

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Descriptor set update (called before draw when dirty)
// ---------------------------------------------------------------------------

// Returns false (with a Python exception set) if descriptor sets could
// not be allocated; drawing without sets bound would be invalid.
static bool flush_descriptors(VulkanContext* ctx) {
    if (!ctx->descriptor_dirty)
        return true;

    uint32_t frame = ctx->current_frame;
    VkCommandBuffer cmd = ctx->frames[frame].command_buffer;

    // Allocate fresh descriptor sets out of the per-frame pool. We never
    // reuse a set within a single command buffer recording: vkCmdBindDescriptorSets
    // captures the descriptor set state, and updating that set later
    // would invalidate the recorded binding (Vulkan disallows it without
    // the UPDATE_AFTER_BIND extension). The pool is reset at the start
    // of every frame so allocations stay cheap.
    VkDescriptorSetLayout layouts[2] = {
        ctx->descriptor_set_layout_ubo,
        ctx->descriptor_set_layout_textures,
    };
    VkDescriptorSet sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    {
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorSetCount = 2;
        alloc.pSetLayouts = layouts;

        auto& pools = ctx->descriptor_pools[frame];
        uint32_t& pool_index = ctx->descriptor_pool_indices[frame];
        for (;;) {
            if (pool_index >= pools.size()) {
                VkDescriptorPool pool = create_frame_descriptor_pool(ctx);
                if (pool == VK_NULL_HANDLE) {
                    PyErr_SetString(PyExc_RuntimeError,
                                    "Vulkan descriptor pool allocation failed");
                    return false;
                }
                pools.push_back(pool);
            }

            alloc.descriptorPool = pools[pool_index];
            VkResult allocation_result = vkAllocateDescriptorSets(
                ctx->device, &alloc, sets);
            if (allocation_result == VK_SUCCESS)
                break;
            if (allocation_result != VK_ERROR_OUT_OF_POOL_MEMORY &&
                allocation_result != VK_ERROR_FRAGMENTED_POOL) {
                PyErr_Format(PyExc_RuntimeError,
                             "Vulkan descriptor set allocation failed (%d)",
                             static_cast<int>(allocation_result));
                return false;
            }
            ++pool_index;
        }
    }

    // Write descriptors for EVERY layout binding (set 0 + set 1) on every
    // flush. User-bound resources go into the slots that have them; the
    // remaining slots are filled with the per-type dummy resources
    // created in vulkan_dummies.cpp. Vulkan validation requires every
    // shader-statically-referenced binding to have a valid descriptor;
    // skipping the write because "the shader's runtime path doesn't
    // sample" is not enough -- the SPIR-V's descriptor declaration
    // counts as static use, even when a specialization-constant if-gate
    // compiles the actual access away.
    VkDescriptorBufferInfo buffer_infos[MAX_UBO_BINDINGS] = {};
    VkWriteDescriptorSet writes[MAX_UBO_BINDINGS + MAX_TEXTURE_BINDINGS] = {};
    uint32_t write_count = 0;

    for (uint32_t i = 0; i < MAX_UBO_BINDINGS; i++) {
        VulkanBuffer* buf = ctx->bound_ubo_buffers[i];
        if (buf) {
            VkDeviceSize off = ctx->bound_ubo_offsets[i];
            if (off >= buf->size) off = 0;
            VkDeviceSize rng = ctx->bound_ubo_ranges[i];
            if (rng == 0 || off + rng > buf->size)
                rng = buf->size - off;
            buffer_infos[i].buffer = buf->buffer;
            buffer_infos[i].offset = off;
            buffer_infos[i].range = rng;
        } else if (set0_descriptor_type(i) == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
            buffer_infos[i].buffer = ctx->dummy.ssbo_buffer;
            buffer_infos[i].offset = 0;
            buffer_infos[i].range = VK_WHOLE_SIZE;
        } else {
            buffer_infos[i].buffer = ctx->dummy.ubo_buffer;
            buffer_infos[i].offset = 0;
            buffer_infos[i].range = VK_WHOLE_SIZE;
        }

        VkWriteDescriptorSet& w = writes[write_count++];
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sets[0];
        w.dstBinding = i;
        w.dstArrayElement = 0;
        w.descriptorCount = 1;
        w.descriptorType = set0_descriptor_type(i);
        w.pBufferInfo = &buffer_infos[i];
    }

    VkDescriptorImageInfo image_infos[MAX_TEXTURE_BINDINGS] = {};

    for (uint32_t i = 0; i < MAX_TEXTURE_BINDINGS; i++) {
        VulkanTexture* tex = ctx->bound_textures[i];
        if (tex && tex->image_view != VK_NULL_HANDLE && tex->sampler != VK_NULL_HANDLE) {
            image_infos[i].sampler = tex->sampler;
            image_infos[i].imageView = tex->image_view;
            image_infos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        } else {
            dummy_image_info_for_binding(ctx, i, image_infos[i]);
        }

        VkWriteDescriptorSet& w = writes[write_count++];
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = sets[1];
        w.dstBinding = i;
        w.dstArrayElement = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &image_infos[i];
    }

    if (write_count > 0)
        vkUpdateDescriptorSets(ctx->device, write_count, writes, 0, nullptr);

    {
        // Summarize what's bound — useful for diagnosing missing bindings
        // for shadow / multishadow descriptors.
        char ubo_state[MAX_UBO_BINDINGS + 1];
        for (uint32_t i = 0; i < MAX_UBO_BINDINGS; ++i)
            ubo_state[i] = ctx->bound_ubo_buffers[i] ? '1' : '0';
        ubo_state[MAX_UBO_BINDINGS] = '\0';
        char tex_state[MAX_TEXTURE_BINDINGS + 1];
        for (uint32_t i = 0; i < MAX_TEXTURE_BINDINGS; ++i)
            tex_state[i] = ctx->bound_textures[i] ? '1' : '0';
        tex_state[MAX_TEXTURE_BINDINGS] = '\0';
        VK_TRACE("flush_descriptors set0=%s set1=%s", ubo_state, tex_state);
    }

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            ctx->shared_pipeline_layout,
                            0, 2, sets, 0, nullptr);

    ctx->descriptor_dirty = false;
    return true;
}

// ---------------------------------------------------------------------------
//  Draw
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_draw_indexed(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr, index_buf_ptr;
    int primitive_type, index_count, index_offset, instance_count;
    static const char* kwlist[] = {"context", "index_buffer", "primitive_type",
                                   "index_count", "index_offset", "instance_count", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nniiii"), (char**)kwlist,
            &ctx_ptr, &index_buf_ptr, &primitive_type,
            &index_count, &index_offset, &instance_count))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    if (index_count < 0 || index_offset < 0 || instance_count < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "Draw index_count, index_offset, and instance_count must be non-negative");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    BufferWithAllocator* index_bwa = resolve_buffer_handle(index_buf_ptr);
    if (!index_bwa)
        return NULL;
    if (index_bwa->ctx != ctx) {
        PyErr_SetString(PyExc_ValueError,
                        "Index buffer belongs to a different Vulkan context");
        return NULL;
    }
    VulkanBuffer* idx_buf = &index_bwa->base;
    if (static_cast<uint64_t>(index_offset) + static_cast<uint64_t>(index_count) >
            idx_buf->size / sizeof(uint32_t)) {
        PyErr_Format(PyExc_ValueError,
                     "Draw range [%d..%lld) exceeds index buffer capacity (%zu indices)",
                     index_offset,
                     static_cast<long long>(index_offset) + index_count,
                     static_cast<size_t>(idx_buf->size / sizeof(uint32_t)));
        return NULL;
    }
    VK_TRACE("draw_indexed prim=%d count=%d offset=%d inst=%d in_pass=%d",
             primitive_type, index_count, index_offset, instance_count, ctx->in_render_pass ? 1 : 0);

    if (!ctx->in_render_pass || index_count == 0 || instance_count == 0)
        Py_RETURN_NONE;

    VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;

    // Flush any pending descriptor set updates.
    if (!flush_descriptors(ctx))
        return NULL;

    // Bind the index buffer at offset 0 and use firstIndex on the draw.
    // This is equivalent to binding with a byte offset and firstIndex=0,
    // but avoids re-binding the index buffer per draw inside a multitexture
    // loop (some drivers misbehave with repeated index-buffer binds).
    vkCmdBindIndexBuffer(cmd, idx_buf->buffer, 0, VK_INDEX_TYPE_UINT32);

    // Issue the draw call.  Primitive topology is baked into the pipeline
    // state, so the primitive_type parameter is not used here.
    (void)primitive_type;
    vkCmdDrawIndexed(cmd,
                     static_cast<uint32_t>(index_count),
                     static_cast<uint32_t>(instance_count),
                     static_cast<uint32_t>(index_offset),  // firstIndex
                     0,   // vertexOffset
                     0);  // firstInstance

    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Depth/stencil state
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_depth_stencil_state(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    int depth_write, depth_test, compare_func;
    static const char* kwlist[] = {"context", "depth_write", "depth_test",
                                   "compare_func", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("niii"), (char**)kwlist,
            &ctx_ptr, &depth_write, &depth_test, &compare_func))
        return NULL;

    // In Vulkan 1.0, depth/stencil state is part of the graphics pipeline
    // and cannot be changed dynamically.  We store the desired state so
    // that the pipeline creation or selection logic can use it.
    // When VK_EXT_extended_dynamic_state is available, we can set these
    // dynamically instead.
    (void)ctx_ptr;
    (void)depth_write;
    (void)depth_test;
    (void)compare_func;

    // TODO: Store depth state on context and use it for pipeline selection.
    // For now this is a no-op placeholder.

    Py_RETURN_NONE;
}
