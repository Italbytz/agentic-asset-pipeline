"""Tests for procedural_gfx (pointcloud-text, data-texture) and godot-shot-qa --fast-shots."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agentic_asset_pipeline import qa
from agentic_asset_pipeline.procedural_gfx import (
    ATTRACTOR_GENERATORS,
    generate_blue_noise_lut,
    generate_data_texture,
    generate_text_pointcloud,
    main_data_texture,
    main_noise_lut,
    main_pointcloud_text,
)
from agentic_asset_pipeline.textures import PBR_PRESETS, main_pbr_texture
from agentic_asset_pipeline.visual_qa import write_png


class TestProceduralGfxAndFastShots(unittest.TestCase):
    def test_pointcloud_text_fallback_and_cli(self) -> None:
        data = generate_text_pointcloud("MOTE", count=512, seed=7)
        self.assertEqual(data["text"], "MOTE")
        self.assertEqual(data["count"], 512)
        self.assertEqual(len(data["points"]), 512 * 2)
        self.assertGreater(data["aspect"], 0.0)
        xs = data["points"][0::2]
        self.assertGreaterEqual(min(xs), -1.01)
        self.assertLessEqual(max(xs), 1.01)

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "text.json"
            out_raw = Path(tmp) / "text.bin"
            rc = main_pointcloud_text(
                ["TIDE", "--out", str(out_json), "--count", "256", "--raw-rgba32f", str(out_raw)]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertEqual(out_raw.stat().st_size, 256 * 4 * 4)

    def test_data_texture_generators_and_cli(self) -> None:
        for gen in ATTRACTOR_GENERATORS:
            tex, meta = generate_data_texture(gen, width=32, height=16)
            self.assertEqual(tex.shape, (16, 32, 4))
            self.assertEqual(tex.dtype, np.float32)
            self.assertEqual(meta["count"], 512)
            self.assertTrue(np.all(np.isfinite(tex)))
            self.assertGreaterEqual(float(np.min(tex[:, :, 3])), 0.0)
            self.assertLessEqual(float(np.max(tex[:, :, 3])), 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_bin = Path(tmp) / "lorenz.bin"
            out_json = Path(tmp) / "lorenz.json"
            out_png = Path(tmp) / "lorenz.png"
            rc = main_data_texture(
                [
                    "--generator",
                    "lorenz",
                    "--width",
                    "16",
                    "--height",
                    "16",
                    "--out-bin",
                    str(out_bin),
                    "--out-json",
                    str(out_json),
                    "--preview-png",
                    str(out_png),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(out_bin.stat().st_size, 16 * 16 * 4 * 4)
            self.assertEqual(json.loads(out_json.read_text())["count"], 256)
            self.assertTrue(out_png.is_file())

    def test_godot_shot_qa_fast_shots_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            proj.mkdir()
            shots_dir = Path(tmp) / "shots"

            def _fake_run(cmd: list[str], capture_output: bool = True, text: bool = True) -> mock.Mock:
                # Verify single-launch `-- --shots=<dir> --shot-times=1,5`
                self.assertIn("--", cmd)
                idx = cmd.index("--")
                user_args = cmd[idx + 1 :]
                self.assertTrue(any(a.startswith("--shots=") for a in user_args))
                self.assertIn("--shot-times=1,5", user_args)
                shots_dir.mkdir(parents=True, exist_ok=True)
                img_a = np.full((32, 32, 3), 40, dtype=np.uint8)
                img_b = np.full((32, 32, 3), 180, dtype=np.uint8)
                img_b[:16, :16, 0] = 250
                write_png(shots_dir / "shot_01.png", img_a)
                write_png(shots_dir / "shot_02.png", img_b)
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(qa, "require_executable", return_value="/usr/bin/godot"),
                mock.patch.object(qa.subprocess, "run", side_effect=_fake_run),
            ):
                rc = qa.main(
                    [
                        "--project",
                        str(proj),
                        "--scene",
                        "res://main.tscn",
                        "--times",
                        "1,5",
                        "--fast-shots",
                        "--out",
                        str(shots_dir),
                    ]
                )
            self.assertEqual(rc, 0)

    def test_blue_noise_lut_and_pbr_textures(self) -> None:
        lut = generate_blue_noise_lut(size=32, seed=7)
        self.assertEqual(lut.shape, (32, 32))
        self.assertEqual(lut.dtype, np.float32)
        self.assertAlmostEqual(float(np.mean(lut)), 0.5, delta=0.02)

        with tempfile.TemporaryDirectory() as tmp:
            lut_png = Path(tmp) / "bn.png"
            lut_bin = Path(tmp) / "bn.bin"
            rc = main_noise_lut(["--size", "32", "--out-png", str(lut_png), "--out-bin", str(lut_bin)])
            self.assertEqual(rc, 0)
            self.assertTrue(lut_png.is_file())
            self.assertEqual(lut_bin.stat().st_size, 32 * 32 * 4)

            for preset in PBR_PRESETS:
                out_dir = Path(tmp) / preset
                rc_pbr = main_pbr_texture(["--preset", preset, "--size", "64", "--out-dir", str(out_dir)])
                self.assertEqual(rc_pbr, 0)
                for suffix in ("albedo", "normal", "roughness", "height"):
                    self.assertTrue((out_dir / f"{preset}_{suffix}.png").is_file())


if __name__ == "__main__":
    unittest.main()
