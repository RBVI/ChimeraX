/*
 * MoltenVK <-> Metal RT interop via VK_EXT_metal_objects.
 *
 * Exports the MTLDevice and MTLCommandQueue from the Vulkan renderer's
 * MoltenVK device so we can use them for native Metal ray tracing.
 */

#include <Python.h>
#include "metal_rt_internal.h"
#include "vulkan_internal.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include <vulkan/vulkan_metal.h>

// Global RT context — one per process (matches the single-window model).
static MetalRTContext* s_rt_ctx = nullptr;

// Qt owns the layer tree for a QWindow.  In particular, recent Qt versions
// may wrap the QMetalLayer used by a MetalSurface in a private container
// layer.  Replacing the QNSView's root layer breaks Qt's display callbacks
// (and crashes when several embedded MetalSurface windows are exposed), so
// find the CAMetalLayer Qt already installed instead.
static CAMetalLayer* metal_layer_for_layer(CALayer* layer) {
    if (!layer)
        return nil;
    if ([layer isKindOfClass:[CAMetalLayer class]])
        return (CAMetalLayer*)layer;
    for (CALayer* sublayer in layer.sublayers) {
        if (CAMetalLayer* metal_layer = metal_layer_for_layer(sublayer))
            return metal_layer;
    }
    return nil;
}

static CAMetalLayer* metal_layer_for_view(NSView* view) {
    return view ? metal_layer_for_layer(view.layer) : nil;
}

static void resize_metal_layer(NSView* view, CAMetalLayer* layer,
                               int pixel_width, int pixel_height) {
    if (!view || !layer)
        return;
    CGFloat scale = view.window.backingScaleFactor;
    if (scale <= 0)
        scale = NSScreen.mainScreen.backingScaleFactor;
    if (scale <= 0)
        scale = 1.0;
    NSRect bounds = view.bounds;
    layer.contentsScale = scale;
    // Qt owns the layer's frame.  Only set the drawable size MoltenVK uses
    // for VkSurfaceCapabilitiesKHR; changing the frame here fights Qt's
    // container-layer layout during docking and resize events.
    CGFloat width = pixel_width > 0
        ? (CGFloat)pixel_width : bounds.size.width * scale;
    CGFloat height = pixel_height > 0
        ? (CGFloat)pixel_height : bounds.size.height * scale;
    layer.drawableSize = CGSizeMake(MAX(width, 1), MAX(height, 1));
}

// ---------------------------------------------------------------------------
//  Create a VkSurfaceKHR from an NSView* via CAMetalLayer.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_create_surface(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t instance_handle;
    Py_ssize_t window_handle;
    int pixel_width = 0, pixel_height = 0;
    static const char* kwlist[] = {
        "instance", "window_handle", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn|ii"), (char**)kwlist,
            &instance_handle, &window_handle, &pixel_width, &pixel_height))
        return NULL;

    if (!instance_handle || !window_handle) {
        PyErr_SetString(PyExc_ValueError, "Invalid Vulkan instance or window handle");
        return NULL;
    }
    VkInstance instance = reinterpret_cast<VkInstance>(instance_handle);
    NSView* view = reinterpret_cast<NSView*>(window_handle);

    CAMetalLayer* metal_layer = metal_layer_for_view(view);
    if (!metal_layer) {
        // GraphicsWindow historically creates its QWidget container before
        // selecting a backend, so its already-created QNSView has no Qt
        // Metal content layer.  Keep that single-window compatibility path;
        // auxiliary windows are configured as MetalSurface before creation
        // and must retain Qt's layer tree.
        [view setWantsLayer:YES];
        metal_layer = [CAMetalLayer layer];
        [view setLayer:metal_layer];
    }
    resize_metal_layer(view, metal_layer, pixel_width, pixel_height);

    VkMetalSurfaceCreateInfoEXT surf_info{};
    surf_info.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
    surf_info.pLayer = metal_layer;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkResult vr = vkCreateMetalSurfaceEXT(instance, &surf_info, nullptr, &surface);
    if (vr != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "vkCreateMetalSurfaceEXT failed");
        return NULL;
    }

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(surface));
}

// ---------------------------------------------------------------------------
//  Update the CAMetalLayer's drawable size to match the current view size.
//  Must be called before swapchain recreation so MoltenVK sees the
//  correct drawableSize in VkSurfaceCapabilitiesKHR.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_resize_surface(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t window_handle;
    int pixel_width = 0, pixel_height = 0;
    static const char* kwlist[] = {"window_handle", "width", "height", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n|ii"), (char**)kwlist,
            &window_handle, &pixel_width, &pixel_height))
        return NULL;

    if (!window_handle) {
        PyErr_SetString(PyExc_ValueError, "Invalid window handle");
        return NULL;
    }
    NSView* view = reinterpret_cast<NSView*>(window_handle);
    CAMetalLayer* layer = metal_layer_for_view(view);
    if (!layer) {
        PyErr_SetString(
            PyExc_RuntimeError,
            "Qt MetalSurface window has no CAMetalLayer to resize");
        return NULL;
    }
    // Callers pass the pixel size they will request from Vulkan so the
    // swapchain extent (taken from drawableSize) matches the renderer's
    // size.  NSView bounds can lag Qt's size during resize events.
    resize_metal_layer(view, layer, pixel_width, pixel_height);
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Initialize from VulkanContext — export Metal objects via MoltenVK.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_init(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    static const char* kwlist[] = {"context", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &ctx_ptr))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* vk_ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);

    if (!vk_ctx->metal_objects_supported) {
        PyErr_SetString(PyExc_RuntimeError,
                        "VK_EXT_metal_objects not available on this device");
        return NULL;
    }

    // Resolve the export function pointer.
    auto pfn = (PFN_vkExportMetalObjectsEXT)vkGetDeviceProcAddr(
        vk_ctx->device, "vkExportMetalObjectsEXT");
    if (!pfn) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to resolve vkExportMetalObjectsEXT");
        return NULL;
    }

    // Export MTLDevice.
    VkExportMetalDeviceInfoEXT deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_DEVICE_INFO_EXT;
    deviceInfo.mtlDevice = nil;

    VkExportMetalObjectsInfoEXT exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
    exportInfo.pNext = &deviceInfo;

    pfn(vk_ctx->device, &exportInfo);

    if (!deviceInfo.mtlDevice) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to export MTLDevice via VK_EXT_metal_objects");
        return NULL;
    }

    // Export MTLCommandQueue from the graphics queue.
    VkExportMetalCommandQueueInfoEXT queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_COMMAND_QUEUE_INFO_EXT;
    queueInfo.queue = vk_ctx->graphics_queue;
    queueInfo.mtlCommandQueue = nil;

    exportInfo.pNext = &queueInfo;
    pfn(vk_ctx->device, &exportInfo);

    if (!queueInfo.mtlCommandQueue) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to export MTLCommandQueue via VK_EXT_metal_objects");
        return NULL;
    }

    // Check that the device supports ray tracing.
    if (![deviceInfo.mtlDevice supportsRaytracing]) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Metal device does not support ray tracing");
        return NULL;
    }

    // Export the timeline semaphore as MTLSharedEvent for GPU-GPU sync.
    id<MTLSharedEvent> syncEvent = nil;
    if (vk_ctx->rt_timeline_semaphore != VK_NULL_HANDLE) {
        VkExportMetalSharedEventInfoEXT eventInfo{};
        eventInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_SHARED_EVENT_INFO_EXT;
        eventInfo.semaphore = vk_ctx->rt_timeline_semaphore;
        eventInfo.mtlSharedEvent = nil;

        VkExportMetalObjectsInfoEXT eventExport{};
        eventExport.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
        eventExport.pNext = &eventInfo;
        pfn(vk_ctx->device, &eventExport);
        syncEvent = eventInfo.mtlSharedEvent;
        fprintf(stderr, "[MetalRT] Exported MTLSharedEvent: %p\n", syncEvent);
    } else {
        fprintf(stderr, "[MetalRT] No timeline semaphore to export\n");
    }

    // Create or refresh the RT context. On re-init (a new Vulkan context
    // after the old one was destroyed) the device and queue MUST be
    // updated too: the previously exported MTLCommandQueue belongs to the
    // destroyed VkDevice, and any Metal call through the stale object is
    // a use-after-free.
    if (!s_rt_ctx)
        s_rt_ctx = new MetalRTContext();
    s_rt_ctx->device = deviceInfo.mtlDevice;
    s_rt_ctx->commandQueue = queueInfo.mtlCommandQueue;
    s_rt_ctx->vk_ctx = vk_ctx;
    s_rt_ctx->pfn_export_metal_objects = pfn;
    s_rt_ctx->syncEvent = syncEvent;

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(s_rt_ctx));
}

// ---------------------------------------------------------------------------
//  Export a VulkanTexture as a MetalRTTexture via VK_EXT_metal_objects.
//
//  Takes a VulkanTexture* handle (from _vulkan) and returns a
//  MetalRTTexture* handle that _metal_rt dispatch functions can use.
//  The caller must free the MetalRTTexture with metal_rt_release_texture.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_export_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr, tex_ptr;
    static const char* kwlist[] = {"context", "texture", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn"), (char**)kwlist,
            &ctx_ptr, &tex_ptr))
        return NULL;

    if (!ctx_ptr || !tex_ptr) {
        PyErr_SetString(PyExc_ValueError, "Invalid MetalRT context or texture handle");
        return NULL;
    }
    MetalRTContext* ctx = reinterpret_cast<MetalRTContext*>(ctx_ptr);
    VulkanTexture* vk_tex = reinterpret_cast<VulkanTexture*>(tex_ptr);

    // Export the VkImage as MTLTexture using the matching aspect plane
    // (DEPTH for depth buffers like the scene depth copy, COLOR otherwise).
    VkExportMetalTextureInfoEXT texInfo{};
    texInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_TEXTURE_INFO_EXT;
    texInfo.image = vk_tex->image;
    texInfo.imageView = VK_NULL_HANDLE;
    texInfo.bufferView = VK_NULL_HANDLE;
    const bool is_depth = (vk_tex->format == VK_FORMAT_D32_SFLOAT ||
                           vk_tex->format == VK_FORMAT_D32_SFLOAT_S8_UINT);
    texInfo.plane = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT
                             : VK_IMAGE_ASPECT_COLOR_BIT;
    texInfo.mtlTexture = nil;

    VkExportMetalObjectsInfoEXT exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
    exportInfo.pNext = &texInfo;

    ctx->pfn_export_metal_objects(ctx->vk_ctx->device, &exportInfo);

    if (!texInfo.mtlTexture) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to export VkImage as MTLTexture");
        return NULL;
    }

    MetalRTTexture* rt_tex = new MetalRTTexture();
    rt_tex->texture = texInfo.mtlTexture;
    rt_tex->sampler = nil;
    rt_tex->pixelFormat = texInfo.mtlTexture.pixelFormat;
    rt_tex->width = vk_tex->width;
    rt_tex->height = vk_tex->height;

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(rt_tex));
}

extern "C"
PyObject* metal_rt_release_texture(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t tex_ptr;
    static const char* kwlist[] = {"texture", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("n"), (char**)kwlist, &tex_ptr))
        return NULL;

    if (tex_ptr) {
        MetalRTTexture* rt_tex = reinterpret_cast<MetalRTTexture*>(tex_ptr);
        delete rt_tex;
    }
    Py_RETURN_NONE;
}

// ---------------------------------------------------------------------------
//  Export a VkDeviceMemory as an MTLBuffer via VK_EXT_metal_objects.
//
//  Takes the VkDeviceMemory handle directly (obtained by _vulkan from VMA).
//  Returns the MTLBuffer pointer as a long for use in dispatch calls.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_export_buffer(PyObject* self, PyObject* args, PyObject* kwds) {
    Py_ssize_t ctx_ptr;
    unsigned long long memory_handle;
    static const char* kwlist[] = {"context", "device_memory", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nK"), (char**)kwlist,
            &ctx_ptr, &memory_handle))
        return NULL;

    MetalRTContext* ctx = reinterpret_cast<MetalRTContext*>(ctx_ptr);
    VkDeviceMemory memory = reinterpret_cast<VkDeviceMemory>(memory_handle);

    VkExportMetalBufferInfoEXT bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_BUFFER_INFO_EXT;
    bufInfo.memory = memory;
    bufInfo.mtlBuffer = nil;

    VkExportMetalObjectsInfoEXT exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_METAL_OBJECTS_INFO_EXT;
    exportInfo.pNext = &bufInfo;

    ctx->pfn_export_metal_objects(ctx->vk_ctx->device, &exportInfo);

    if (!bufInfo.mtlBuffer) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Failed to export VkDeviceMemory as MTLBuffer");
        return NULL;
    }

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(
        (__bridge void*)bufInfo.mtlBuffer));
}

// ---------------------------------------------------------------------------
//  Tear down the RT context.
// ---------------------------------------------------------------------------
extern "C"
PyObject* metal_rt_destroy(PyObject* self, PyObject* args, PyObject* kwds) {
    if (s_rt_ctx) {
        delete s_rt_ctx;
        s_rt_ctx = nullptr;
    }
    Py_RETURN_NONE;
}
