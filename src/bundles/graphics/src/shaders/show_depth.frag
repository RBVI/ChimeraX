// Depth-buffer visualization matching OpenGL's USE_SHOW_DEPTH_BUFFER.
#version 460

layout(set = 1, binding = 0) uniform sampler2D depth_tex;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 frag_color;

void main() {
    float c = texture(depth_tex, v_uv).r;
    frag_color = vec4(c, c, c, 1.0);
}
