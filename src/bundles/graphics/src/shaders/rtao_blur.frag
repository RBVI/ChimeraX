// 5x5 depth-aware cross-bilateral spatial blur for RTAO.
// Smooths low-sample Monte Carlo AO noise across smooth surfaces while
// preserving sharp depth silhouettes between atoms/molecules.
#version 460

layout(set = 0, binding = 0) uniform Params {
    vec2  texel_size;       // 1/width, 1/height
    float depth_threshold;  // depth jump that stops blur across edges
    float _pad;
} u;

layout(set = 1, binding = 0) uniform sampler2D ao_tex;
layout(set = 1, binding = 1) uniform sampler2D depth_tex;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 frag_color;

void main() {
    float center_ao = texture(ao_tex, v_uv).r;
    float center_depth = texture(depth_tex, v_uv).r;

    if (center_depth >= 0.9999) {
        frag_color = vec4(1.0, 1.0, 1.0, 1.0);
        return;
    }

    float dt = max(u.depth_threshold, 1e-6);
    float sum = 0.0;
    float wsum = 0.0;

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            vec2 suv = v_uv + vec2(dx, dy) * u.texel_size;
            float sao = texture(ao_tex, suv).r;
            float sd = texture(depth_tex, suv).r;
            float dist2 = float(dx * dx + dy * dy);
            float spatial_w = exp(-dist2 * 0.25);
            float dd = abs(center_depth - sd);
            float depth_w = exp(-(dd * dd) / (dt * dt));
            float w = spatial_w * depth_w;
            sum += sao * w;
            wsum += w;
        }
    }

    float ao = sum / max(wsum, 1e-6);
    frag_color = vec4(ao, ao, ao, 1.0);
}
