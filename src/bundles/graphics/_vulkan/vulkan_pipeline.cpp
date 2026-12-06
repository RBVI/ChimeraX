/*
 * Vulkan pipeline management: compile GLSL shaders to SPIR-V at runtime
 * via shaderc, and create VkPipeline objects with specialization constants.
 */

#include <Python.h>
#include "vulkan_internal.h"
#include <shaderc/shaderc.h>

#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// GLSL sources are identical across the many specialization/state variants
// of a ChimeraX pipeline.  Keep process-wide SPIR-V so recreating a Vulkan
// device (or merely requesting another variant) does not invoke shaderc again.
static std::unordered_map<std::string, std::vector<uint32_t>> spirv_cache;

static bool compile_glsl_cached(const char* source, shaderc_shader_kind kind,
                                const char* source_name,
                                std::vector<uint32_t>& spirv,
                                std::string& error)
{
    std::string key = std::to_string(static_cast<int>(kind));
    key.push_back('\0');
    key.append(source);
    auto cached = spirv_cache.find(key);
    if (cached != spirv_cache.end()) {
        spirv = cached->second;
        return true;
    }

    shaderc_compiler_t compiler = shaderc_compiler_initialize();
    shaderc_compile_options_t options = shaderc_compile_options_initialize();
    shaderc_compile_options_set_target_env(options, shaderc_target_env_vulkan,
                                           shaderc_env_version_vulkan_1_0);
    shaderc_compile_options_set_optimization_level(
        options, shaderc_optimization_level_performance);
    shaderc_compilation_result_t result = shaderc_compile_into_spv(
        compiler, source, strlen(source), kind, source_name, "main", options);
    if (shaderc_result_get_compilation_status(result) !=
            shaderc_compilation_status_success) {
        error = shaderc_result_get_error_message(result);
        shaderc_result_release(result);
        shaderc_compile_options_release(options);
        shaderc_compiler_release(compiler);
        return false;
    }

    const size_t byte_count = shaderc_result_get_length(result);
    spirv.resize(byte_count / sizeof(uint32_t));
    memcpy(spirv.data(), shaderc_result_get_bytes(result), byte_count);
    spirv_cache.emplace(std::move(key), spirv);
    shaderc_result_release(result);
    shaderc_compile_options_release(options);
    shaderc_compiler_release(compiler);
    return true;
}

bool compile_compute_glsl(const char* source, const char* source_name,
                          std::vector<uint32_t>& spirv, std::string& error)
{
    return compile_glsl_cached(source, shaderc_glsl_compute_shader,
                               source_name, spirv, error);
}

// ---------------------------------------------------------------------------
//  Create a graphics pipeline from GLSL vertex and fragment shader sources.
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_create_pipeline(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr;
    const char* vert_source;
    const char* frag_source;
    int has_depth;
    PyObject* constants;
    int depth_only = 0;
    int color_write = 1;
    int instance_colors = 1;  // 1 = color buffer is per-instance (impostors);
                              // 0 = per-vertex (meshes / ribbons).
    int face_culling = 1;     // 1 = cull back faces; 0 = render both sides
                              // (volume planes, transparent surfaces).
    int blend_op_max = 0;     // 0 = ADD, 1 = MAX (max intensity projection).
    int blend_premult = 0;    // 0 = src=SRC_ALPHA, 1 = src=ONE (used when
                              // dim_transparent_voxels is off).
    int depth_write = 1;      // 0 = leave depth buffer untouched (transparent
                              // volume planes), 1 = write depth.
    int topology = 0;         // 0 = triangle list (Solid), 1 = line list
                              // (Mesh display style), 2 = point list (Dot).
    int oit_mode = 0;         // 0 = normal, 1 = OIT accumulation (2 color
                              // attachments, special blend, uses oit_render_pass).
    int use_active_render_pass = 0; // create against the currently active
                                    // offscreen/color-only render pass.
    int blending = 1;
    int blend_add = 0;        // 1 = additive constant-color blend (blend_add(f))
    int depth_compare_op = 3; // VkCompareOp: 1=LESS, 3=LESS_OR_EQUAL, 4=GREATER, 6=GREATER_OR_EQUAL
    static const char* kwlist[] = {"context", "vert_source", "frag_source",
                                   "has_depth", "constants",
                                   "depth_only", "color_write",
                                   "instance_colors", "face_culling",
                                   "blend_op_max", "blend_premult",
                                   "depth_write", "topology",
                                   "oit_mode", "use_active_render_pass",
                                   "blending", "blend_add",
                                   "depth_compare_op", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nssiO|iiiiiiiiiiiii"), (char**)kwlist,
            &ctx_ptr, &vert_source, &frag_source, &has_depth,
            &constants, &depth_only, &color_write, &instance_colors,
            &face_culling, &blend_op_max, &blend_premult, &depth_write,
            &topology, &oit_mode, &use_active_render_pass, &blending,
            &blend_add, &depth_compare_op))
        return NULL;

    if (!ctx_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VK_TRACE("create_pipeline has_depth=%d depth_only=%d color_write=%d instance_colors=%d face_culling=%d blend_max=%d premult=%d depth_write=%d topology=%d",
             has_depth, depth_only, color_write, instance_colors, face_culling,
             blend_op_max, blend_premult, depth_write, topology);

    // ------------------------------------------------------------------
    //  Build specialization constant data from the Python list.
    //  Each element is an int (0 or 1) that maps to a bool constant in
    //  the GLSL shader declared as:
    //    layout(constant_id = N) const bool SOME_FLAG = false;
    // ------------------------------------------------------------------
    if (!PyList_Check(constants)) {
        PyErr_SetString(PyExc_TypeError,
                        "constants must be a list of ints");
        return NULL;
    }
    Py_ssize_t num_constants = PyList_Size(constants);
    std::vector<uint32_t> spec_data(num_constants);
    std::vector<VkSpecializationMapEntry> spec_entries(num_constants);

    for (Py_ssize_t i = 0; i < num_constants; ++i) {
        PyObject* item = PyList_GetItem(constants, i);
        long v = PyLong_AsLong(item);
        if (v == -1 && PyErr_Occurred())
            return NULL;
        spec_data[i] = v ? 1 : 0;

        spec_entries[i].constantID = static_cast<uint32_t>(i);
        spec_entries[i].offset = static_cast<uint32_t>(i * sizeof(uint32_t));
        spec_entries[i].size = sizeof(uint32_t);
    }

    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = static_cast<uint32_t>(num_constants);
    spec_info.pMapEntries = spec_entries.data();
    spec_info.dataSize = num_constants * sizeof(uint32_t);
    spec_info.pData = spec_data.data();

    // ------------------------------------------------------------------
    //  Compile GLSL to process-cached SPIR-V using shaderc.
    // ------------------------------------------------------------------
    std::vector<uint32_t> vert_spirv, frag_spirv;
    std::string compile_error;
    if (!compile_glsl_cached(vert_source, shaderc_glsl_vertex_shader,
                             "vertex.glsl", vert_spirv, compile_error)) {
        PyErr_Format(PyExc_RuntimeError, "Vertex shader compilation failed: %s",
                     compile_error.c_str());
        return NULL;
    }
    if (!compile_glsl_cached(frag_source, shaderc_glsl_fragment_shader,
                             "fragment.glsl", frag_spirv, compile_error)) {
        PyErr_Format(PyExc_RuntimeError, "Fragment shader compilation failed: %s",
                     compile_error.c_str());
        return NULL;
    }

    // ------------------------------------------------------------------
    //  Create VkShaderModules from compiled SPIR-V.
    // ------------------------------------------------------------------
    VkShaderModule vert_module = create_shader_module(
        ctx, vert_spirv.data(), vert_spirv.size() * sizeof(uint32_t));

    VkShaderModule frag_module = create_shader_module(
        ctx, frag_spirv.data(), frag_spirv.size() * sizeof(uint32_t));

    if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
        if (vert_module != VK_NULL_HANDLE)
            vkDestroyShaderModule(ctx->device, vert_module, nullptr);
        if (frag_module != VK_NULL_HANDLE)
            vkDestroyShaderModule(ctx->device, frag_module, nullptr);
        PyErr_SetString(PyExc_RuntimeError, "Failed to create shader module");
        return NULL;
    }

    // ------------------------------------------------------------------
    //  Shader stage create infos.
    // ------------------------------------------------------------------
    VkPipelineShaderStageCreateInfo shader_stages[2] = {};

    shader_stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shader_stages[0].module = vert_module;
    shader_stages[0].pName = "main";
    shader_stages[0].pSpecializationInfo = num_constants > 0 ? &spec_info : nullptr;

    shader_stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shader_stages[1].module = frag_module;
    shader_stages[1].pName = "main";
    shader_stages[1].pSpecializationInfo = num_constants > 0 ? &spec_info : nullptr;

    // ------------------------------------------------------------------
    //  Vertex input state (matching the Metal backend layout).
    // ------------------------------------------------------------------
    VkVertexInputRate color_rate = instance_colors
        ? VK_VERTEX_INPUT_RATE_INSTANCE
        : VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputBindingDescription bindings[] = {
        { 10, 12, VK_VERTEX_INPUT_RATE_VERTEX },    // position
        { 11, 12, VK_VERTEX_INPUT_RATE_VERTEX },    // texcoord (vec3: xy=2D, xyz=3D)
        { 12, 12, VK_VERTEX_INPUT_RATE_VERTEX },    // normal
        { 13,  4, color_rate },                     // color (RGBA8)
        { 14, 16, VK_VERTEX_INPUT_RATE_INSTANCE },   // shift_and_scale
        { 15, 64, VK_VERTEX_INPUT_RATE_INSTANCE },   // instance matrix (4x float4)
    };

    VkVertexInputAttributeDescription attributes[] = {
        // binding 10: position
        { 0, 10, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        // binding 11: texcoord (vec3 - .xy used for 2D textures, .xyz for 3D)
        { 1, 11, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        // binding 12: normal
        { 2, 12, VK_FORMAT_R32G32B32_SFLOAT, 0 },
        // binding 13: color (normalized byte4)
        { 3, 13, VK_FORMAT_R8G8B8A8_UNORM, 0 },
        // binding 14: shift_and_scale
        { 4, 14, VK_FORMAT_R32G32B32A32_SFLOAT, 0 },
        // binding 15: instance matrix columns
        { 5, 15, VK_FORMAT_R32G32B32A32_SFLOAT,  0 },
        { 6, 15, VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
        { 7, 15, VK_FORMAT_R32G32B32A32_SFLOAT, 32 },
        { 8, 15, VK_FORMAT_R32G32B32A32_SFLOAT, 48 },
    };

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = sizeof(bindings) / sizeof(bindings[0]);
    vertex_input.pVertexBindingDescriptions = bindings;
    vertex_input.vertexAttributeDescriptionCount = sizeof(attributes) / sizeof(attributes[0]);
    vertex_input.pVertexAttributeDescriptions = attributes;

    // ------------------------------------------------------------------
    //  Input assembly.
    // ------------------------------------------------------------------
    VkPrimitiveTopology vk_topology;
    switch (topology) {
        case 1:  vk_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
        case 2:  vk_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
        default: vk_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
    }

    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = vk_topology;
    input_assembly.primitiveRestartEnable = VK_FALSE;

    // ------------------------------------------------------------------
    //  Viewport and scissor (dynamic state).
    // ------------------------------------------------------------------
    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    // ------------------------------------------------------------------
    //  Rasterization state.
    // ------------------------------------------------------------------
    VkPipelineRasterizationStateCreateInfo rasterization{};
    rasterization.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.depthClampEnable = VK_FALSE;
    rasterization.rasterizerDiscardEnable = VK_FALSE;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = face_culling ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    // ChimeraX geometry uses OpenGL's CCW-front convention.  The projection
    // matrix negates clip-space Y, but Vulkan's positive-height viewport also
    // maps NDC Y into its downward framebuffer axis.  Those two orientation
    // reversals cancel, so front-facing triangles remain CCW. Keep this
    // rasterization convention independent of two-sided shading; changing it
    // also changes which faces are culled for volumes and other closed meshes.
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.depthBiasEnable = VK_FALSE;
    rasterization.lineWidth = 1.0f;

    // ------------------------------------------------------------------
    //  Multisample state (no MSAA).
    // ------------------------------------------------------------------
    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    multisample.sampleShadingEnable = VK_FALSE;

    // ------------------------------------------------------------------
    //  Depth/stencil state.
    // ------------------------------------------------------------------
    VkCompareOp vk_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL;
    switch (depth_compare_op) {
        case 0: vk_compare_op = VK_COMPARE_OP_NEVER; break;
        case 1: vk_compare_op = VK_COMPARE_OP_LESS; break;
        case 2: vk_compare_op = VK_COMPARE_OP_EQUAL; break;
        case 3: vk_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL; break;
        case 4: vk_compare_op = VK_COMPARE_OP_GREATER; break;
        case 5: vk_compare_op = VK_COMPARE_OP_NOT_EQUAL; break;
        case 6: vk_compare_op = VK_COMPARE_OP_GREATER_OR_EQUAL; break;
        case 7: vk_compare_op = VK_COMPARE_OP_ALWAYS; break;
        default: vk_compare_op = VK_COMPARE_OP_LESS_OR_EQUAL; break;
    }

    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    depth_stencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth_stencil.depthTestEnable = has_depth ? VK_TRUE : VK_FALSE;
    depth_stencil.depthWriteEnable = (has_depth && depth_write) ? VK_TRUE : VK_FALSE;
    depth_stencil.depthCompareOp = vk_compare_op;
    depth_stencil.depthBoundsTestEnable = VK_FALSE;
    depth_stencil.stencilTestEnable = VK_FALSE;

    // ------------------------------------------------------------------
    //  Color blend state.
    // ------------------------------------------------------------------
    VkPipelineColorBlendAttachmentState blend_attachments[2] = {};
    uint32_t blend_count = 0;

    if (!depth_only && oit_mode) {
        if (!ctx->independent_blend_supported) {
            vkDestroyShaderModule(ctx->device, vert_module, nullptr);
            vkDestroyShaderModule(ctx->device, frag_module, nullptr);
            PyErr_SetString(PyExc_RuntimeError,
                            "OIT pipelines require Vulkan independentBlend feature");
            return NULL;
        }
        // OIT accumulation: 2 color attachments (requires independentBlend).
        // Attachment 0 (accum, RGBA16F): additive blending.
        blend_attachments[0].blendEnable = VK_TRUE;
        blend_attachments[0].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].colorBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].alphaBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[0].colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        // Attachment 1 (revealage, R8): dst *= (1 - src).
        blend_attachments[1].blendEnable = VK_TRUE;
        blend_attachments[1].srcColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend_attachments[1].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        blend_attachments[1].colorBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[1].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        blend_attachments[1].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend_attachments[1].alphaBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
        blend_count = 2;
    } else if (!depth_only && blend_add) {
        // OpenGL blend_add(f): glBlendColor(f,f,f,f); glBlendFunc(CONSTANT_COLOR, ONE).
        blend_attachments[0].blendEnable = blending ? VK_TRUE : VK_FALSE;
        blend_attachments[0].srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
        blend_attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].colorBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        blend_attachments[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].alphaBlendOp = VK_BLEND_OP_ADD;
        blend_attachments[0].colorWriteMask = color_write
            ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
            : 0;
        blend_count = 1;
    } else if (!depth_only) {
        VkBlendFactor src_factor = blend_premult
            ? VK_BLEND_FACTOR_ONE
            : VK_BLEND_FACTOR_SRC_ALPHA;
        VkBlendOp blend_op = blend_op_max ? VK_BLEND_OP_MAX : VK_BLEND_OP_ADD;
        blend_attachments[0].blendEnable = blending ? VK_TRUE : VK_FALSE;
        blend_attachments[0].srcColorBlendFactor = src_factor;
        blend_attachments[0].dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend_attachments[0].colorBlendOp = blend_op;
        // Match OpenGL's glBlendFuncSeparate(SRC_ALPHA, ONE_MINUS_SRC_ALPHA,
        // ONE, ONE_MINUS_SRC_ALPHA) so Porter-Duff alpha does not square src alpha.
        blend_attachments[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        blend_attachments[0].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        blend_attachments[0].alphaBlendOp = blend_op;
        blend_attachments[0].colorWriteMask = color_write
            ? (VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
               VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT)
            : 0;
        blend_count = 1;
    }

    VkPipelineColorBlendStateCreateInfo color_blend{};
    color_blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blend.logicOpEnable = VK_FALSE;
    color_blend.attachmentCount = blend_count;
    color_blend.pAttachments = blend_count ? blend_attachments : nullptr;

    // ------------------------------------------------------------------
    //  Dynamic state: viewport, scissor, blend constants, and line width.
    // ------------------------------------------------------------------
    VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_LINE_WIDTH,
    };

    VkPipelineDynamicStateCreateInfo dynamic_state{};
    dynamic_state.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.dynamicStateCount = 4;
    dynamic_state.pDynamicStates = dynamic_states;

    // ------------------------------------------------------------------
    //  Create the graphics pipeline.
    // ------------------------------------------------------------------
    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = shader_stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterization;
    pipeline_info.pMultisampleState = &multisample;
    pipeline_info.pDepthStencilState = &depth_stencil;
    pipeline_info.pColorBlendState = &color_blend;
    pipeline_info.pDynamicState = &dynamic_state;
    pipeline_info.layout = ctx->shared_pipeline_layout;
    VkRenderPass target_render_pass = ctx->main_render_pass;
    if (depth_only) {
        // May run before the swapchain exists (offscreen capture).
        ensure_depth_only_render_pass(ctx);
        target_render_pass = ctx->depth_only_render_pass;
    }
    else if (oit_mode)
        target_render_pass = ctx->oit_render_pass;
    else if (use_active_render_pass) {
        if (!ctx->render_pass_stack.empty())
            target_render_pass = ctx->render_pass_stack.back().render_pass;
        else if (ctx->active_offscreen != nullptr)
            target_render_pass = ctx->active_offscreen->render_pass;
        else
            target_render_pass = VK_NULL_HANDLE;
    }
    if (target_render_pass == VK_NULL_HANDLE) {
        vkDestroyShaderModule(ctx->device, vert_module, nullptr);
        vkDestroyShaderModule(ctx->device, frag_module, nullptr);
        PyErr_SetString(PyExc_RuntimeError,
                        "No active Vulkan render pass for pipeline creation");
        return NULL;
    }
    pipeline_info.renderPass = target_render_pass;
    pipeline_info.subpass = 0;

    VkPipeline pipeline;
    VkResult result = vkCreateGraphicsPipelines(ctx->device, ctx->pipeline_cache,
                                                1, &pipeline_info, nullptr, &pipeline);

    // Clean up shader modules regardless of pipeline creation result.
    vkDestroyShaderModule(ctx->device, vert_module, nullptr);
    vkDestroyShaderModule(ctx->device, frag_module, nullptr);

    if (result != VK_SUCCESS) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to create graphics pipeline");
        return NULL;
    }

    // ------------------------------------------------------------------
    //  Wrap the pipeline in a VulkanPipeline struct.
    // ------------------------------------------------------------------
    VulkanPipeline* vk_pipeline = new VulkanPipeline();
    vk_pipeline->pipeline = pipeline;
    vk_pipeline->layout = ctx->shared_pipeline_layout;
    ctx->live_pipelines.insert(vk_pipeline);

    return PyLong_FromSsize_t(reinterpret_cast<Py_ssize_t>(vk_pipeline));
}

// ---------------------------------------------------------------------------
//  Bind a pipeline for subsequent draw calls.
// ---------------------------------------------------------------------------

extern "C"
PyObject* vulkan_set_pipeline(PyObject* self, PyObject* args, PyObject* kwds)
{
    Py_ssize_t ctx_ptr, pipeline_ptr;
    static const char* kwlist[] = {"context", "pipeline", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds,
            const_cast<char*>("nn"), (char**)kwlist,
            &ctx_ptr, &pipeline_ptr))
        return NULL;

    if (!ctx_ptr || !pipeline_ptr) {
        PyErr_SetString(PyExc_ValueError, "Vulkan context or pipeline handle is 0");
        return NULL;
    }
    VulkanContext* ctx = reinterpret_cast<VulkanContext*>(ctx_ptr);
    VulkanPipeline* pipeline = reinterpret_cast<VulkanPipeline*>(pipeline_ptr);
    if (!ctx->live_pipelines.count(pipeline)) {
        PyErr_SetString(PyExc_ValueError, "Vulkan pipeline handle is no longer valid");
        return NULL;
    }
    VK_TRACE("set_pipeline %p", (void*)pipeline);

    // Recording is only valid while a frame is being recorded.
    if (!ctx->in_frame)
        Py_RETURN_NONE;

    VkCommandBuffer cmd = ctx->frames[ctx->current_frame].command_buffer;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline->pipeline);

    Py_RETURN_NONE;
}
