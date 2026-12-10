"""Shared headless Blender (`bpy`) helpers for procedural 3D asset generation.

Designed to be imported inside Blender's Python environment (`blender --background --python ...`),
while remaining safely importable in standard Python for testing and tooling inspection.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _require_bpy() -> Any:
    try:
        import bpy  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Blender 'bpy' module is not available. Run this script via "
            "'blender --background --python <script.py>'."
        ) from exc
    return bpy


def clear_scene() -> None:
    """Reset Blender to an empty factory scene."""
    bpy = _require_bpy()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def smart_uv(obj: Any, angle_limit_deg: float = 66.0, island_margin: float = 0.02) -> None:
    """Run Smart UV Project on a mesh object."""
    bpy = _require_bpy()
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(angle_limit_deg),
        island_margin=island_margin,
    )
    bpy.ops.object.mode_set(mode="OBJECT")


def add_bevel(
    obj: Any,
    width: float = 0.03,
    segments: int = 2,
    limit_method: str = "ANGLE",
) -> Any:
    """Attach a Bevel modifier to a Blender object and return the modifier."""
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = limit_method
    return mod


def create_material(
    name: str,
    color: tuple[float, float, float, float],
    metallic: float = 0.7,
    roughness: float = 0.25,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 2.0,
) -> Any:
    """Create a Principled BSDF material compatible with Blender 3.x and 4.x."""
    bpy = _require_bpy()
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if emission is not None:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = emission
                bsdf.inputs["Emission Strength"].default_value = emission_strength
            elif "Emission" in bsdf.inputs:
                bsdf.inputs["Emission"].default_value = emission
    return mat


def export_glb(filepath: str | Path, apply_modifiers: bool = True) -> Path:
    """Export the current Blender scene as a `.glb` file."""
    bpy = _require_bpy()
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        export_apply=apply_modifiers,
    )
    return out_path
