"""Audio quality assurance, stem masking analysis, arrangement density, and reference profiling.

CLI:
  audio-qa check path/to/track.wav [--target-lufs -14] [--max-true-peak -1.0] [--loop] [--strict] [--json]
  audio-qa masking path/to/stems_dir [--json]
  audio-qa arrangement path/to/track_or_wav [--json]
  audio-qa reference path/to/ref.wav [--json]
  audio-qa critique path/to/track.wav [--command "..."] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import dsp_mastering as dsp
from .instrument_probe import read_wav_stereo
from .sequences import expand_spec

BAND_DEFS: tuple[tuple[str, float, float], ...] = (
    ("sub", 20.0, 60.0),
    ("bass", 60.0, 120.0),
    ("low_mid", 120.0, 350.0),
    ("mid", 350.0, 1000.0),
    ("high_mid", 1000.0, 3500.0),
    ("presence", 3500.0, 8000.0),
    ("air", 8000.0, 18000.0),
)


def _band_energies_db(stereo: np.ndarray, sr: int) -> dict[str, float]:
    """Compute per-band RMS energy in dBFS for a stereo buffer."""
    mono = 0.5 * (stereo[0] + stereo[1])
    n = mono.size
    if n == 0 or not np.any(mono):
        return {name: -120.0 for name, _, _ in BAND_DEFS}
    spec = np.fft.rfft(mono)
    power = (np.abs(spec) ** 2) / max(1, n * n)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    out: dict[str, float] = {}
    for name, lo, hi in BAND_DEFS:
        mask = (freqs >= lo) & (freqs < hi)
        band_p = float(np.sum(power[mask])) if np.any(mask) else 0.0
        out[name] = round(10.0 * math.log10(max(band_p, 1e-12)), 2)
    return out


def check_wav(
    wav_path: str | Path,
    *,
    target_lufs: float = -14.0,
    lufs_tolerance: float = 3.0,
    max_true_peak_dbtp: float = -1.0,
    is_loop: bool = False,
) -> dict[str, Any]:
    """Run comprehensive technical QA checks on a mastered stereo WAV."""
    sr, stereo = read_wav_stereo(wav_path)
    n = stereo.shape[1]
    dur_s = n / sr if sr > 0 else 0.0

    lufs = dsp.measure_lufs(stereo, sr)
    true_peak_dbtp = dsp.measure_true_peak_dbtp(stereo)
    sample_peak = float(np.max(np.abs(stereo))) if n > 0 else 0.0
    sample_peak_db = round(20.0 * math.log10(max(sample_peak, 1e-12)), 3)
    rms = float(np.sqrt(np.mean(stereo * stereo))) if n > 0 else 0.0
    rms_db = round(20.0 * math.log10(max(rms, 1e-12)), 3)
    crest_db = round(sample_peak_db - rms_db, 3)

    dc_offset = round(float(np.max(np.abs(np.mean(stereo, axis=1)))) if n > 0 else 0.0, 6)

    # Stereo correlation & mono folddown loss
    l_ac = stereo[0] - np.mean(stereo[0]) if n > 0 else stereo[0]
    r_ac = stereo[1] - np.mean(stereo[1]) if n > 0 else stereo[1]
    denom = float(np.sqrt(np.sum(l_ac * l_ac) * np.sum(r_ac * r_ac)))
    correlation = round(float(np.sum(l_ac * r_ac) / denom) if denom > 1e-12 else 1.0, 4)

    mono_sig = 0.5 * (stereo[0] + stereo[1])
    mono_rms = float(np.sqrt(np.mean(mono_sig * mono_sig))) if n > 0 else 0.0
    mono_loss_db = round(20.0 * math.log10(max(rms, 1e-12) / max(mono_rms, 1e-12)), 3)

    # Silence / tail cut / loop seam
    tail_n = max(1, min(n, int(round(0.02 * sr))))
    tail_rms = float(np.sqrt(np.mean(stereo[:, -tail_n:] ** 2))) if n > 0 else 0.0
    tail_db = round(20.0 * math.log10(max(tail_rms, 1e-12)), 2)

    seam_jump = round(float(np.max(np.abs(stereo[:, 0] - stereo[:, -1]))) if n > 1 else 0.0, 5)

    findings: list[dict[str, Any]] = []
    if true_peak_dbtp > max_true_peak_dbtp:
        findings.append(
            {
                "severity": "error",
                "code": "true_peak_exceeded",
                "message": f"True peak {true_peak_dbtp} dBTP exceeds ceiling {max_true_peak_dbtp} dBTP",
            }
        )
    if abs(lufs["integrated_lufs"] - target_lufs) > lufs_tolerance:
        findings.append(
            {
                "severity": "warning",
                "code": "lufs_out_of_range",
                "message": (
                    f"Integrated loudness {lufs['integrated_lufs']} LUFS deviates from "
                    f"target {target_lufs} ± {lufs_tolerance} LUFS"
                ),
            }
        )
    if dc_offset > 0.01:
        findings.append(
            {
                "severity": "warning",
                "code": "dc_offset",
                "message": f"DC offset {dc_offset} exceeds 0.01",
            }
        )
    if correlation < 0.0:
        findings.append(
            {
                "severity": "error",
                "code": "phase_cancellation",
                "message": f"Negative stereo correlation ({correlation}) risks mono phase cancellation",
            }
        )
    if not is_loop and tail_db > -24.0:
        findings.append(
            {
                "severity": "warning",
                "code": "truncated_tail",
                "message": f"Final 20ms RMS is {tail_db} dBFS; reverb/decay tail may be cut off",
            }
        )
    if is_loop and seam_jump > 0.05:
        findings.append(
            {
                "severity": "warning",
                "code": "loop_seam_click",
                "message": f"Loop seam discontinuity {seam_jump} (> 0.05) may click on wrap",
            }
        )

    passed = not any(f["severity"] == "error" for f in findings)
    return {
        "file": str(wav_path),
        "sample_rate": sr,
        "duration_s": round(dur_s, 3),
        "integrated_lufs": lufs["integrated_lufs"],
        "short_term_max_lufs": lufs["short_term_max_lufs"],
        "short_term_min_lufs": lufs["short_term_min_lufs"],
        "true_peak_dbtp": true_peak_dbtp,
        "sample_peak_dbfs": sample_peak_db,
        "rms_dbfs": rms_db,
        "crest_factor_db": crest_db,
        "dc_offset": dc_offset,
        "stereo_correlation": correlation,
        "mono_folddown_loss_db": mono_loss_db,
        "tail_20ms_dbfs": tail_db,
        "loop_seam_jump": seam_jump,
        "spectral_bands_dbfs": _band_energies_db(stereo, sr),
        "findings": findings,
        "passed": passed,
    }


def analyze_stem_masking(
    stems_dir: str | Path,
    *,
    active_threshold_db: float = -36.0,
    collision_margin_db: float = 6.0,
) -> dict[str, Any]:
    """Compare stem WAVs in ``stems_dir`` and report pairwise frequency-band masking hotspots."""
    root = Path(stems_dir)
    wavs = sorted(p for p in root.glob("*.wav") if p.stem != "reverb")
    if len(wavs) < 2:
        raise ValueError(f"Need at least 2 stem WAVs in {stems_dir}, found {len(wavs)}")

    stem_bands: dict[str, dict[str, float]] = {}
    for p in wavs:
        sr, stereo = read_wav_stereo(p)
        stem_bands[p.stem] = _band_energies_db(stereo, sr)

    names = sorted(stem_bands)
    collisions: list[dict[str, Any]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for band, _, _ in BAND_DEFS:
                ea = stem_bands[a][band]
                eb = stem_bands[b][band]
                if ea > active_threshold_db and eb > active_threshold_db and abs(ea - eb) <= collision_margin_db:
                    collisions.append(
                        {
                            "stems": [a, b],
                            "band": band,
                            "energy_a_dbfs": ea,
                            "energy_b_dbfs": eb,
                            "delta_db": round(abs(ea - eb), 2),
                        }
                    )

    collisions.sort(key=lambda c: -(c["energy_a_dbfs"] + c["energy_b_dbfs"]))
    return {
        "stems_dir": str(root),
        "stem_bands_dbfs": stem_bands,
        "collisions": collisions,
    }


def analyze_arrangement(target: str | Path) -> dict[str, Any]:
    """Analyze bar-by-bar instrument density (for ``*.track.json``) or energy contour (for ``*.wav``)."""
    p = Path(target)
    if p.suffix.lower() == ".wav":
        sr, stereo = read_wav_stereo(p)
        hop = max(1, sr * 2)  # 2-second windows
        n = stereo.shape[1]
        win_rms: list[float] = []
        for s0 in range(0, n, hop):
            seg = stereo[:, s0 : s0 + hop]
            r = float(np.sqrt(np.mean(seg * seg)))
            win_rms.append(round(20.0 * math.log10(max(r, 1e-12)), 2))
        spread = round(max(win_rms) - min(win_rms), 2) if win_rms else 0.0
        return {
            "source": str(p),
            "kind": "wav",
            "window_s": 2.0,
            "window_rms_dbfs": win_rms,
            "dynamic_contrast_db": spread,
            "flatline_warning": spread < 3.0 and len(win_rms) >= 4,
        }

    spec = expand_spec(json.loads(p.read_text(encoding="utf-8")))
    bars = int(spec["meta"]["bars"])
    inst = spec.get("instruments", {})
    sections = spec.get("sections", [])
    patterns = spec.get("patterns", {})
    lead_bars = {int(ev[0]) for ev in patterns.get("lead", [])}
    rhythm_bars = {int(ev[0]) for ev in patterns.get("rhythm", [])}

    per_bar: list[dict[str, Any]] = []
    counts: list[int] = []
    for b in range(bars):
        sec: dict[str, Any] = {}
        for s in sections:
            if int(s.get("start_bar", 0)) <= b < int(s.get("end_bar", 0)):
                sec.update(s)
        active: list[str] = []
        drum_st = sec.get("drums", inst.get("drums", {}).get("style", "four_on_the_floor"))
        if (drum_st and drum_st != "none") or b in rhythm_bars:
            active.append("drums")
        bass_st = sec.get("bass", inst.get("bass", {}).get("synth", "sub_bass"))
        if bass_st and bass_st != "none" and float(sec.get("bass_gain", 1.0)) > 0.0:
            active.append("bass")
        pad_st = sec.get("pad", inst.get("pad", {}).get("synth", "supersaw"))
        if pad_st and pad_st != "none" and float(sec.get("pad_gain", 1.0)) > 0.0:
            active.append("pad")
        arp_en = bool(inst.get("arp", {}).get("enabled", True))
        arp_st = sec.get("arp", inst.get("arp", {}).get("synth", "pluck"))
        if arp_st != "none" and float(sec.get("arp_gain", 1.0 if arp_en else 0.0)) > 0.0:
            active.append("arp")
        lead_st = sec.get("lead", inst.get("lead", {}).get("synth", "fm_lead"))
        if lead_st != "none" and float(sec.get("lead_gain", 1.0)) > 0.0 and b in lead_bars:
            active.append("lead")
        counts.append(len(active))
        per_bar.append({"bar": b, "active_count": len(active), "voices": active})

    spread = (max(counts) - min(counts)) if counts else 0
    return {
        "source": str(p),
        "kind": "track_spec",
        "bars": bars,
        "min_active": min(counts) if counts else 0,
        "max_active": max(counts) if counts else 0,
        "density_contrast": spread,
        "flatline_warning": spread == 0 and bars >= 8,
        "per_bar": per_bar,
    }


def _estimate_bpm(stereo: np.ndarray, sr: int) -> float:
    """Estimate BPM from onset-energy autocorrelation in [60, 180] BPM."""
    mono = 0.5 * (stereo[0] + stereo[1])
    hop = max(1, sr // 100)  # 100 Hz control rate
    pad = (-mono.size) % hop
    padded = np.pad(mono, (0, pad)) if pad else mono
    env = np.sqrt(np.mean(padded.reshape(-1, hop) ** 2, axis=1))
    onset = np.maximum(0.0, np.diff(env, prepend=env[:1]))
    if onset.size < 200 or not np.any(onset):
        return 120.0
    onset = onset - np.mean(onset)
    ctrl_sr = sr / hop
    ac = np.correlate(onset, onset, mode="full")[onset.size - 1 :]
    lo_lag = max(1, int(round(ctrl_sr * 60.0 / 180.0)))
    hi_lag = min(ac.size - 1, int(round(ctrl_sr * 60.0 / 60.0)))
    if hi_lag <= lo_lag:
        return 120.0
    best_lag = lo_lag + int(np.argmax(ac[lo_lag : hi_lag + 1]))
    return round(60.0 * ctrl_sr / best_lag, 1)


def _rms_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(arr * arr)))
    return round(20.0 * math.log10(max(r, 1e-6)), 2)


def compute_section_stem_rms(
    stems: dict[str, np.ndarray],
    sections: list[dict[str, Any]],
    sr: int,
    mix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a Section-x-Stem RMS matrix (dBFS) from rendered stems and section timings."""
    if sr <= 0:
        raise ValueError("sr must be positive")
    n_samples = mix.shape[1] if mix is not None else max((s.shape[1] for s in stems.values()), default=0)
    sec_list = sections or [{"name": "full", "start": 0.0, "end": n_samples / float(sr)}]
    stem_names = [k for k, v in stems.items() if v.size > 0 and np.any(v)]

    matrix: dict[str, dict[str, float]] = {name: {} for name in stem_names}
    master_rms: dict[str, float] = {}
    for sec in sec_list:
        sec_name = str(sec.get("name", "section"))
        s0 = max(0, int(round(float(sec.get("start", 0.0)) * sr)))
        s1 = min(n_samples, int(round(float(sec.get("end", n_samples / float(sr))) * sr)))
        for stem_name in stem_names:
            seg = stems[stem_name][:, s0:s1]
            matrix[stem_name][sec_name] = _rms_dbfs(seg)
        if mix is not None:
            master_rms[sec_name] = _rms_dbfs(mix[:, s0:s1])

    contrast_db = (
        round(max(master_rms.values()) - min(master_rms.values()), 2)
        if len(master_rms) >= 2
        else 0.0
    )
    return {
        "sections": [str(s.get("name", "section")) for s in sec_list],
        "stems": stem_names,
        "stem_rms_dbfs": matrix,
        "master_rms_dbfs": master_rms,
        "section_contrast_db": contrast_db,
        "flatline_warning": len(master_rms) >= 2 and contrast_db < 1.5,
    }


def analyze_section_stem_rms(
    track_json: str | Path,
    *,
    sr: int = 22050,
    dry_preview: bool = False,
) -> dict[str, Any]:
    """Render a ``*.track.json`` and compute its Section-x-Stem RMS matrix in dBFS."""
    from .track_render import render_track_with_stems

    p = Path(track_json)
    spec = json.loads(p.read_text(encoding="utf-8"))
    mix, timeline, stems = render_track_with_stems(spec, sr=sr, dry_preview=dry_preview)
    res = compute_section_stem_rms(stems, timeline.get("sections", []), sr, mix=mix)
    res["source"] = str(p)
    res["sample_rate"] = sr
    return res


def analyze_reference(wav_path: str | Path) -> dict[str, Any]:
    """Extract target loudness, spectral balance, BPM, and energy segmentation from a reference WAV."""
    qa = check_wav(wav_path)
    sr, stereo = read_wav_stereo(wav_path)
    arr = analyze_arrangement(wav_path)
    return {
        "file": str(wav_path),
        "estimated_bpm": _estimate_bpm(stereo, sr),
        "integrated_lufs": qa["integrated_lufs"],
        "true_peak_dbtp": qa["true_peak_dbtp"],
        "crest_factor_db": qa["crest_factor_db"],
        "stereo_correlation": qa["stereo_correlation"],
        "spectral_bands_dbfs": qa["spectral_bands_dbfs"],
        "energy_windows_dbfs": arr["window_rms_dbfs"],
    }


def critique_wav(wav_path: str | Path, *, command: str | None = None) -> dict[str, Any]:
    """Run deterministic audio diagnostics and optional external multimodal audio-critic hook."""
    qa = check_wav(wav_path)
    hook_output: str | None = None
    if command:
        proc = subprocess.run(
            command.replace("{wav}", str(wav_path)),
            shell=True,
            check=True,
            capture_output=True,
            text=True,
        )
        hook_output = proc.stdout.strip()
    return {
        "file": str(wav_path),
        "qa_summary": {
            "integrated_lufs": qa["integrated_lufs"],
            "true_peak_dbtp": qa["true_peak_dbtp"],
            "crest_factor_db": qa["crest_factor_db"],
            "stereo_correlation": qa["stereo_correlation"],
            "findings": qa["findings"],
        },
        "multimodal_critique": hook_output,
        "hook_configured": bool(command),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audio QA, stem masking, arrangement, and reference analysis.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_chk = sub.add_parser("check", help="Check mastered WAV for LUFS, True Peak, phase, and loop seam")
    p_chk.add_argument("wav")
    p_chk.add_argument("--target-lufs", type=float, default=-14.0)
    p_chk.add_argument("--lufs-tolerance", type=float, default=3.0)
    p_chk.add_argument("--max-true-peak", type=float, default=-1.0)
    p_chk.add_argument("--loop", action="store_true")
    p_chk.add_argument("--strict", action="store_true")
    p_chk.add_argument("--json", action="store_true")

    p_msk = sub.add_parser("masking", help="Analyze frequency-band collisions across stem WAVs")
    p_msk.add_argument("stems_dir")
    p_msk.add_argument("--json", action="store_true")

    p_arr = sub.add_parser("arrangement", help="Analyze bar-by-bar density or WAV energy contrast")
    p_arr.add_argument("target")
    p_arr.add_argument("--json", action="store_true")

    p_ref = sub.add_parser("reference", help="Extract target profile (BPM, LUFS, spectrum) from a reference WAV")
    p_ref.add_argument("wav")
    p_ref.add_argument("--json", action="store_true")

    p_cri = sub.add_parser("critique", help="Run QA summary + optional external multimodal audio-critic command")
    p_cri.add_argument("wav")
    p_cri.add_argument("--command", default=None, help="Shell command template using {wav}")
    p_cri.add_argument("--json", action="store_true")

    p_mat = sub.add_parser("stem-matrix", help="Compute Section-x-Stem RMS matrix (dBFS) for a *.track.json")
    p_mat.add_argument("track")
    p_mat.add_argument("--sr", type=int, default=22050, help="Render sample rate (default: 22050)")
    p_mat.add_argument("--dry-preview", action="store_true", help="Use fast dry preview rendering")
    p_mat.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "check":
        res = check_wav(
            args.wav,
            target_lufs=args.target_lufs,
            lufs_tolerance=args.lufs_tolerance,
            max_true_peak_dbtp=args.max_true_peak,
            is_loop=args.loop,
        )
        print(json.dumps(res, indent=2) if args.json else f"{res['file']}: {res['integrated_lufs']} LUFS, {res['true_peak_dbtp']} dBTP, passed={res['passed']}")
        return 1 if (args.strict and not res["passed"]) else 0
    if args.cmd == "masking":
        res = analyze_stem_masking(args.stems_dir)
        print(json.dumps(res, indent=2) if args.json else f"{len(res['collisions'])} masking collision(s) in {res['stems_dir']}")
        return 0
    if args.cmd == "arrangement":
        res = analyze_arrangement(args.target)
        print(json.dumps(res, indent=2) if args.json else f"{res['source']}: flatline_warning={res['flatline_warning']}")
        return 0
    if args.cmd == "reference":
        res = analyze_reference(args.wav)
        print(json.dumps(res, indent=2) if args.json else f"{res['file']}: ~{res['estimated_bpm']} BPM, {res['integrated_lufs']} LUFS")
        return 0
    if args.cmd == "stem-matrix":
        res = analyze_section_stem_rms(args.track, sr=args.sr, dry_preview=args.dry_preview)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            secs = res["sections"]
            print(f"Section-x-Stem RMS (dBFS) for {res['source']} (contrast={res['section_contrast_db']} dB):")
            for stem_name in res["stems"]:
                row = "  ".join(f"{s}:{res['stem_rms_dbfs'][stem_name][s]:6.1f}" for s in secs)
                print(f"  {stem_name:10s} {row}")
            if res["master_rms_dbfs"]:
                mrow = "  ".join(f"{s}:{res['master_rms_dbfs'][s]:6.1f}" for s in secs)
                print(f"  {'MASTER':10s} {mrow}")
        return 0
    res = critique_wav(args.wav, command=args.command)
    print(json.dumps(res, indent=2) if args.json else f"{res['file']}: {len(res['qa_summary']['findings'])} finding(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
