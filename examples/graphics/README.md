# Procedural Graphics & Audio-Visual Examples

All visuals below are generated deterministically with pure NumPy via `agentic_asset_pipeline` (zero external rendering dependencies required for the PNG showcase).

## 1. ODE Attractor Data Textures (`data-texture`)

Precomputed `RGBA32F` trajectories (`xyz` = 3D position, `a` = normalized speed `0..1`) for **Lorenz**, **Aizawa**, and **Rössler** attractors:

![Lorenz, Aizawa, and Rössler attractors](attractors_triptych.png)

```bash
data-texture --generator lorenz --width 128 --height 128 --out-bin /tmp/lorenz.bin --preview-png /tmp/lorenz.png
```

## 1b. Classic Five Patterns in Modern Log-Density HDR & 3D Fresnel (`data-texture`)

Modern rendering of the five classic tiny-rule patterns — **Sierpinski Triangle** (Chaos Game), **Barnsley Fern** (IFS), **Hopalong Attractor**, **Rippling Wave Surface** (analytical 3D Fresnel + specular), and **Gingerbreadman Map** — all available in `data-texture` (`sierpinski`, `barnsley`, `hopalong`, `rippling_wave`, `gingerbreadman`):

![Five classic generative patterns in modern Log-Density HDR and 3D Fresnel](classic_five_hdr.png)

## 1c. Clifford & Peter de Jong Silk Attractors (`data-texture`)

1.5M-iteration Log-Density HDR rendering of `clifford` and `dejong`:

![Clifford and Peter de Jong attractors](clifford_dejong_hdr.png)

## 1d. Seamless Tileable PBR Texture Sets (`pbr-texture`)

Pure-NumPy tileable `albedo` (top) and tangent-space `normal` (bottom) maps for `stone`, `water`, `coral` (Gray-Scott reaction-diffusion), and `lava`:

![Tileable PBR texture grid](pbr_textures_grid.png)

```bash
pbr-texture --preset coral --size 256 --out-dir /tmp/pbr
```

## 1e. 2D Blue-Noise LUT (`noise-lut`)

64×64 tileable uniform blue-noise LUT (shown 4× nearest-neighbor upscaled) for dithering and raymarching jitter:

![64x64 tileable blue-noise LUT](blue_noise_64.png)

```bash
noise-lut --size 64 --out-png /tmp/blue_noise_64.png --out-bin /tmp/blue_noise_64.bin
```

## 2. Blue-Noise Typography Point Cloud (`pointcloud-text`)

8,192 evenly spaced 2D blue-noise points sampled from `"MOTE"` (using the built-in pure-NumPy 5×7 fallback rasterizer, or any `.ttf` font when Pillow is installed):

![MOTE blue-noise point cloud](mote_pointcloud.png)

```bash
pointcloud-text "MOTE" --out /tmp/text_points.json --count 8192 --raw-rgba32f /tmp/text_points.bin
```

## 3. Audio-Visual Score & Shader Pipeline (`--export-score` + `shader-render`)

Multi-band audio-visual envelopes (`sub`, `low`, `mid`, `high`, `onset`, `rms`) extracted from `tracks/games/demoscene/tesseract_tide.track.json` with section boundaries:

![TESSERACT TIDE 6-band AV envelope sheet](tesseract_tide_av_sheet.png)

Render the included audio-reactive gyroid shader (`tesseract_tide.frag`) to 1080p60 MP4 (requires `pip install agentic-asset-pipeline[graphics]` + `ffmpeg`):

```bash
render-track tracks/games/demoscene/tesseract_tide.track.json --out-dir /tmp/tt --export-score
av-timeline /tmp/tt/tesseract_tide.wav --out /tmp/tt/tl.json --bpm 120
shader-render examples/graphics/tesseract_tide.frag --duration 84 --timeline /tmp/tt/tl.json --audio /tmp/tt/tesseract_tide.wav --out /tmp/tt/tesseract_tide.mp4
```

## Regenerate Showcase PNGs

```bash
python3 examples/graphics/render_showcase.py
```
