extends Node3D
## Drop-in parametric particle bird for Godot 4 (extracted from Claude Fable 5.2's MOTE).
## Attach to any Node3D and move/rotate it in 3D space; the wingbeat and wake react
## smoothly to `flap_speed` or external `set_flap_phase(...)` calls.

@export var particle_count: int = 24576
@export var shader_path: String = "res://bird.gdshader"
@export var flap_speed: float = 2.8
@export var gliding: bool = false
@export var wake_intensity: float = 1.0

@export_group("Visuals")
@export var color_body: Color = Color(0.25, 0.52, 0.95)
@export var color_wing: Color = Color(0.82, 0.92, 1.0)
@export var color_tip: Color = Color(1.0, 0.80, 0.48)
@export var exposure: float = 1.15
@export var focus_distance: float = 12.0
@export var aperture: float = 8.0
@export var point_px: float = 1.6
@export var streak: float = 1.0

var material: ShaderMaterial
var mesh_instance: MultiMeshInstance3D

var _time := 0.0
var _flap := 0.0
var _flap_prev := 0.0
var _cur_rate := 2.8
var _external_flap := false


func _ready() -> void:
	var quad := QuadMesh.new()
	quad.size = Vector2(2.0, 2.0)

	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = quad
	mm.instance_count = maxi(256, particle_count)
	mm.custom_aabb = AABB(Vector3(-30, -30, -30), Vector3(60, 60, 60))

	material = ShaderMaterial.new()
	material.shader = load(shader_path)
	_sync_static_params()

	mesh_instance = MultiMeshInstance3D.new()
	mesh_instance.name = "BirdSwarm"
	mesh_instance.multimesh = mm
	mesh_instance.material_override = material
	mesh_instance.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mesh_instance.extra_cull_margin = 64.0
	mesh_instance.ignore_occlusion_culling = true
	add_child(mesh_instance)


func _process(delta: float) -> void:
	if material == null:
		return
	var dt := maxf(delta, 0.0001)
	_time += dt
	if not _external_flap:
		var target_rate := 0.25 if gliding else flap_speed
		_cur_rate = lerpf(_cur_rate, target_rate, clampf(dt * 3.0, 0.0, 1.0))
		_flap_prev = _flap
		_flap += _cur_rate * dt

	material.set_shader_parameter("u_time", _time)
	material.set_shader_parameter("u_dt", dt)
	material.set_shader_parameter("u_flap", _flap)
	material.set_shader_parameter("u_flap_prev", _flap_prev)
	material.set_shader_parameter("u_wake", wake_intensity)
	material.set_shader_parameter("u_xform", global_transform)


func set_flap_phase(phase_rad: float) -> void:
	"""Drive the wingbeat externally (e.g. synced to BPM/beat_phase from score.gd)."""
	_external_flap = true
	_flap_prev = _flap
	_flap = phase_rad


func set_gliding(enabled: bool) -> void:
	_external_flap = false
	gliding = enabled


func _sync_static_params() -> void:
	if material == null:
		return
	material.set_shader_parameter("col_a", Vector3(color_body.r, color_body.g, color_body.b))
	material.set_shader_parameter("col_b", Vector3(color_wing.r, color_wing.g, color_wing.b))
	material.set_shader_parameter("col_c", Vector3(color_tip.r, color_tip.g, color_tip.b))
	material.set_shader_parameter("exposure", exposure)
	material.set_shader_parameter("focus", focus_distance)
	material.set_shader_parameter("aperture", aperture)
	material.set_shader_parameter("point_px", point_px)
	material.set_shader_parameter("streak", streak)
