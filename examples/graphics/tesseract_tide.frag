#version 330
// Audio-reactive gyroid-lattice + portal-tide fragment shader for `shader-render`.
//
// Usage:
//   render-track tracks/games/demoscene/tesseract_tide.track.json --out-dir /tmp/tt
//   av-timeline /tmp/tt/tesseract_tide.wav --out /tmp/tt/tl.json --bpm 120
//   shader-render examples/graphics/tesseract_tide.frag --duration 84 --timeline /tmp/tt/tl.json --audio /tmp/tt/tesseract_tide.wav --out /tmp/tt/tesseract_tide.mp4

in vec2 v_uv;
out vec4 fragColor;

uniform float u_time;
uniform float u_duration;
uniform vec2 u_resolution;
uniform float u_rms;
uniform float u_sub;
uniform float u_low;
uniform float u_mid;
uniform float u_high;
uniform float u_onset;
uniform float u_beat_phase;
uniform float u_bar_phase;

mat2 rot(float a) {
    float c = cos(a), s = sin(a);
    return mat2(c, -s, s, c);
}

float gyroid(vec3 p) {
    return dot(sin(p), cos(p.yzx));
}

float map_scene(vec3 p) {
    p.xy *= rot(p.z * 0.12 + u_time * 0.18);
    float tunnel = 2.4 - length(p.xy);
    float g = gyroid(p * 1.45) * 0.42;
    float pulse = 0.08 * u_low * sin(p.z * 2.5 - u_time * 6.0);
    return max(tunnel, abs(g) - 0.14 - pulse);
}

vec3 palette(float t) {
    vec3 a = vec3(0.06, 0.10, 0.18);
    vec3 b = vec3(0.18, 0.42, 0.65);
    vec3 c = vec3(0.95, 0.45, 0.25);
    return mix(a, b, smoothstep(0.0, 0.65, t)) + c * pow(clamp(t, 0.0, 1.0), 3.0);
}

void main() {
    vec2 uv = (v_uv - 0.5) * vec2(u_resolution.x / max(1.0, u_resolution.y), 1.0);
    vec3 ro = vec3(0.0, 0.0, u_time * 2.2);
    vec3 rd = normalize(vec3(uv, 1.25 + 0.15 * u_rms));
    rd.xy *= rot(0.15 * sin(u_time * 0.35));

    float dist = 0.0;
    float glow = 0.0;
    for (int i = 0; i < 48; i++) {
        vec3 p = ro + rd * dist;
        float d = map_scene(p);
        glow += 0.018 / (0.04 + abs(d));
        if (d < 0.004 || dist > 26.0) break;
        dist += d * 0.72;
    }

    float shock = exp(-u_beat_phase * 5.0) * (0.4 + 0.8 * u_low);
    float fade_in = smoothstep(0.0, 2.5, u_time);
    float fade_out = 1.0 - smoothstep(max(1.0, u_duration - 4.0), u_duration, u_time);

    vec3 col = palette(glow * (0.14 + 0.12 * u_mid) + shock * 0.25);
    col += vec3(0.15, 0.65, 1.0) * glow * (0.08 + 0.18 * u_high);
    col += vec3(1.0, 0.72, 0.35) * u_onset * 0.18 * exp(-length(uv) * 2.2);

    // Subtle vignette + ACES-like tone curve
    col *= 1.0 - 0.45 * dot(uv, uv);
    col = col / (1.0 + col);
    col = pow(max(col, 0.0), vec3(0.92)) * fade_in * fade_out;
    fragColor = vec4(col, 1.0);
}
