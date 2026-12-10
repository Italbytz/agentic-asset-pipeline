"""Shared offline asset pipeline helpers (FluidSynth, SoX, FFmpeg, NumPy DSP, Blender, QA, normal maps)."""

from . import blender, dsp_mastering
from .audio import (
    add_midi_note,
    find_soundfont,
    normalize_wav,
    render_midi_loop,
    save_dsp_ogg,
)
from .textures import generate_normal_map, write_ppm

__all__ = [
    "add_midi_note",
    "blender",
    "dsp_mastering",
    "find_soundfont",
    "generate_normal_map",
    "normalize_wav",
    "render_midi_loop",
    "save_dsp_ogg",
    "write_ppm",
]
