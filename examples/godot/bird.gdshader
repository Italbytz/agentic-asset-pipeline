// Standalone parametric particle bird shader (extracted from Claude Fable 5.2's MOTE).
// Drop onto a MultiMeshInstance3D of QuadMesh (size 2x2) via bird.gd.
// Uses MODELVIEW_MATRIX so the bird follows its parent Node3D position, rotation, and scale.
shader_type spatial;
render_mode unshaded, blend_add, depth_draw_never, depth_test_disabled, cull_disabled, skip_vertex_transform, fog_disabled, shadows_disabled;

uniform float u_time = 0.0;
uniform float u_dt = 0.016;
uniform float u_flap = 0.0;
uniform float u_flap_prev = 0.0;
uniform float u_wake = 1.0;
uniform mat4 u_xform = mat4(1.0);

uniform vec3 col_a = vec3(0.25, 0.52, 0.95);
uniform vec3 col_b = vec3(0.82, 0.92, 1.0);
uniform vec3 col_c = vec3(1.0, 0.80, 0.48);
uniform float exposure = 1.15;
uniform float focus = 12.0;
uniform float aperture = 8.0;
uniform float point_px = 1.6;
uniform float max_px = 36.0;
uniform float streak = 1.0;

varying vec3 v_col;
varying vec2 v_local;
varying flat float v_e;
varying flat float v_soft;

uint pcg(uint v) {
	uint s = v * 747796405u + 2891336453u;
	uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
	return (w >> 22u) ^ w;
}

vec4 hash4(uint n) {
	uint a = pcg(n);
	uint b = pcg(a + 0x9E3779B9u);
	uint c = pcg(b + 0x85EBCA6Bu);
	uint d = pcg(c + 0xC2B2AE35u);
	return vec4(float(a), float(b), float(c), float(d)) * (1.0 / 4294967296.0);
}

vec3 flow(vec3 p, float t) {
	return 0.5 * vec3(
		sin(p.y * 1.31 + t) + sin(p.z * 0.77 - t * 0.7 + 1.3),
		sin(p.z * 1.17 + t * 0.9 + 2.1) + sin(p.x * 0.83 + t * 0.6),
		sin(p.x * 1.23 - t * 0.8 + 4.2) + sin(p.y * 0.71 + t * 1.1 + 0.5)
	);
}

vec3 sdir(float u, float v) {
	float z = 1.0 - 2.0 * u;
	float r = sqrt(max(0.0, 1.0 - z * z));
	float a = TAU * v;
	return vec3(r * cos(a), z, r * sin(a));
}

vec3 eval_bird(vec4 r, vec4 q, float t, float ph, out float tone, out float gain) {
	float part = q.x;
	float bob = -0.24 * sin(ph);
	vec3 p;
	gain = 1.0;
	if (part < 0.54) {
		// wings: travelling wave from shoulder to tip
		float side = r.x < 0.5 ? -1.0 : 1.0;
		float s = pow(r.y, 0.85);
		float c = r.z;
		float L = 4.5 * (1.0 - 0.2 * max(cos(ph), 0.0));
		float chord = mix(1.6, 0.22, pow(s, 1.5));
		chord *= 1.0 + 0.3 * (0.5 + 0.5 * cos(s * 44.0)) * smoothstep(0.2, 1.0, s);
		float le = -0.6 * sin(s * 2.6) + 1.7 * s * s;
		float theta = 0.74 * sin(ph - 1.3 * s) + 0.1;
		float x = s * L;
		p = vec3(x * cos(theta), x * sin(theta) * 0.92, le + c * chord);
		p.y += 0.24 * sin(c * PI) * (1.0 - s) - 0.12 * c * s * cos(ph - 1.3 * s);
		p = vec3(side * (p.x + 0.22), p.y + 0.15 + bob, p.z - 0.65);
		tone = mix(0.15, 1.0, s) * (0.6 + 0.4 * c);
	} else if (part < 0.67) {
		// body, head, beak
		if (q.y < 0.24) {
			p = vec3(0.0, 0.34, -1.8) + sdir(r.z, r.w) * 0.3;
			if (q.y < 0.07) {
				p = vec3(0.0, 0.3 - 0.12 * r.z, -2.02 - r.z * 0.6) + sdir(r.x, r.y) * 0.1 * (1.0 - r.z);
			}
		} else {
			vec3 dir = sdir(r.x, r.y);
			p = dir * vec3(0.44, 0.38, 1.6);
			p.xy *= 1.0 - 0.32 * dir.z;
		}
		p.y += bob;
		tone = 0.08;
		gain = 0.45;
	} else if (part < 0.80) {
		// tail fan
		float a = (r.x - 0.5) * 1.2;
		float l = pow(r.y, 0.7) * 3.1 * (0.78 + 0.22 * cos(a * 26.0));
		p = vec3(sin(a) * l * 0.95, 0.05 - 0.1 * l + 0.1 * sin(ph - l * 1.3 - 0.8) * l + bob * (1.0 - l * 0.3), 1.2 + cos(a) * l);
		tone = 0.25 + 0.6 * r.y;
	} else {
		// wake: motes shed from the wings
		float u = fract(r.x + t * 0.24);
		float side = r.y < 0.5 ? -1.0 : 1.0;
		float s0 = r.z;
		float z = 0.8 + u * u * 24.0;
		float th = 0.74 * sin(ph - 1.3 * s0 - z * 0.3) + 0.1;
		p = vec3(side * s0 * 4.3 * cos(th), s0 * 4.0 * sin(th) * exp(-u * 1.6) + 0.15, z);
		p += flow(p * 0.3, t * 0.5) * (0.15 + 2.2 * u);
		tone = 0.55 + 0.4 * r.w;
		gain = (1.0 - u) * (1.0 - u) * 0.85 * u_wake;
	}
	return p;
}

void vertex() {
	uint id = uint(INSTANCE_ID);
	vec4 r = hash4(id);
	vec4 q = hash4(id ^ 0x5bd1e995u);
	float tone;
	float gain;
	float tone0;
	float gain0;
	vec3 p = eval_bird(r, q, u_time, u_flap, tone, gain);
	vec3 p0 = eval_bird(r, q, u_time - u_dt, u_flap_prev, tone0, gain0);

	vec4 vp = VIEW_MATRIX * (u_xform * vec4(p, 1.0));
	vec4 vp0 = VIEW_MATRIX * (u_xform * vec4(p0, 1.0));
	float dist = -vp.z;
	float res = VIEWPORT_SIZE.y / 720.0;
	float px2view = dist * 2.0 / (abs(PROJECTION_MATRIX[1][1]) * VIEWPORT_SIZE.y);

	float coc = aperture * abs(dist - focus) / max(dist, 0.2) * res;
	float base = point_px * (0.55 + 0.9 * r.z) * res;
	float rad_px = min(base + coc, max_px * res);
	float soft = clamp(2.6 * res / rad_px, 0.1, 1.0);
	float energy = 0.08 * gain * exposure * (base * base) / (rad_px * rad_px) / mix(1.0, 0.3, soft);
	energy *= clamp(pow(focus / max(dist, 0.2), 0.7), 0.3, 2.2);
	energy *= 0.75 + 0.4 * sin(u_time * (1.0 + 2.5 * q.z) + q.y * 40.0 + r.w * 17.0);

	vec2 dv = (vp.xy - vp0.xy) * streak;
	float len = length(dv);
	vec2 dir = len > 1e-6 ? dv / len : vec2(1.0, 0.0);
	float rad_v = rad_px * px2view;
	float e = min(len / max(rad_v, 1e-6), 36.0);
	vec2 c = VERTEX.xy;
	float along = c.x > 0.0 ? 1.0 : -(1.0 + e);
	vec2 off = (dir * along + vec2(-dir.y, dir.x) * c.y) * rad_v;
	energy /= 1.0 + e * 0.6366;

	bool culled = dist < 0.25 || gain <= 0.0005;
	VERTEX = culled ? vec3(0.0, 0.0, 10.0) : vp.xyz + vec3(off, 0.0);

	vec3 col = tone <= 0.6 ? mix(col_a, col_b, smoothstep(0.0, 0.6, tone)) : mix(col_b, col_c, clamp((tone - 0.6) / 0.4, 0.0, 1.0));
	v_col = col * energy;
	v_local = vec2(along, c.y);
	v_e = e;
	v_soft = soft;
}

void fragment() {
	float cx = clamp(v_local.x, -v_e, 0.0);
	float d = length(vec2(v_local.x - cx, v_local.y));
	float a = smoothstep(1.0, 1.0 - v_soft, d);
	a *= mix(0.72 + 0.55 * smoothstep(0.5, 0.95, d), 1.0, v_soft);
	ALBEDO = v_col;
	ALPHA = a;
}
