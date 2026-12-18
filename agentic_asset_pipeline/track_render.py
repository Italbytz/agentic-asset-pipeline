"""Pure NumPy DSP renderer for `*.track.json` specifications."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import breakbeat
from . import dsp_mastering as dsp
from . import sfz_sampler
from .dependencies import find_executable, require_executable
from .events import event_markers, render_events
from .free_tracks import automation_values, render_voice, section_gain, track_rng
from .presets import resolve_instrument_presets
from .sequences import chord_segments, expand_spec
from .timebase import Timebase, parse_tempo_map
from .track_schema import (
    _drum_events_for_bar,
    _expect_number,
    _pattern_for_bar,
    _resolve_synth,
    _section_for_bar,
    parse_time_signature,
    validate_track_spec,
)


def _humanize_offsets(
    role_seed: int,
    bar: int,
    event_index: int,
    humanize_cfg: dict[str, Any] | None,
) -> tuple[float, float]:
    """Return deterministic `(dt_seconds, gain_scale)` for one note/hit without RNG."""
    if not humanize_cfg:
        return 0.0, 1.0
    timing_ms = float(humanize_cfg.get("timing_ms", 0.0))
    vel_amt = float(humanize_cfg.get("velocity", 0.0))
    h1 = ((bar * 73856093) ^ (event_index * 19349663) ^ (role_seed * 83492791)) & 0xFFFF
    h2 = ((bar * 2654435761) ^ (event_index * 2246822519) ^ (role_seed * 3266489917)) & 0xFFFF
    u1 = (h1 / 32767.5) - 1.0
    u2 = (h2 / 32767.5) - 1.0
    dt_s = u1 * (timing_ms / 1000.0)
    gain_scale = max(0.25, 1.0 + u2 * vel_amt)
    return dt_s, gain_scale


def _dry_preview_voice(
    freq: float,
    dur_s: float,
    sr: int,
    *,
    kind: str = "pulse",
    attack_s: float = 0.008,
    release_s: float = 0.06,
) -> np.ndarray:
    """Fast, lightweight reference waveform for ``--dry-preview`` composition checks."""
    dur_eff = max(0.02, float(dur_s))
    n = max(2, int(round(dur_eff * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    if kind == "sine":
        raw = np.sin(2.0 * np.pi * freq * t)
    elif kind == "saw":
        raw = dsp.polyblep_saw(freq, dur_eff, sr)[:n]
    else:
        raw = dsp.polyblep_pulse(freq, dur_eff, sr, duty=0.4)[:n]
    env = dsp.adsr_envelope(
        n,
        sr,
        attack_s=min(attack_s, dur_eff * 0.25),
        decay_s=min(0.08, dur_eff * 0.25),
        sustain=0.72,
        release_s=min(release_s, dur_eff * 0.3),
    )
    return raw[:n] * env[:n]


def _build_drums(
    drums: np.ndarray,
    default_style: str,
    bars: int,
    beat_sec: float,
    rep_offset_sec: float,
    sr: int,
    rng: np.random.Generator,
    sections: list[dict[str, Any]],
    fx_cfg: dict[str, Any],
    rhythm_events: list[Any] | None = None,
    swing_default: float = 0.0,
    start_bar: int = 0,
    end_bar: int | None = None,
    humanize_cfg: dict[str, Any] | None = None,
    drums_cfg: dict[str, Any] | None = None,
    beats_per_bar: float = 4.0,
    timebase: Timebase | None = None,
    drum_events_out: dict[str, list[float]] | None = None,
) -> tuple[list[float], list[float]]:
    """Populate 1 repetition of drums and return (all_kick_times, loop_kick_times).

    Besides the named groove styles, an explicit ``patterns.rhythm`` list may place
    individual voices (typically produced by a permutation generator). Rhythm events are
    additive: they layer on top of whatever groove the section declares.
    """
    dcfg = drums_cfg or {}
    kick = dsp.synth_kick(
        sr,
        rng,
        base_hz=float(dcfg.get("kick_base_hz", 44.0)),
        body_decay=float(dcfg.get("kick_body_decay", 5.4)),
        click_level=float(dcfg.get("kick_click_level", 0.35)),
        drive=float(dcfg.get("kick_drive", 1.8)),
        sweep_hz=float(dcfg.get("kick_sweep_hz", 115.0)),
        sweep_decay=float(dcfg.get("kick_sweep_decay", 26.0)),
        click_lp_hz=float(dcfg.get("kick_click_lp_hz", 4800.0)),
    )
    snare = dsp.synth_snare(
        sr,
        rng,
        tone_hz=float(dcfg.get("snare_tone_hz", 188.0)),
        noise_decay=float(dcfg.get("snare_noise_decay", 12.5)),
        noise_mix=float(dcfg.get("snare_noise_mix", 0.7)),
        stereo_width=float(dcfg.get("snare_stereo_width", 0.0)),
        noise_hp_hz=float(dcfg.get("snare_noise_hp_hz", 900.0)),
        noise_lp_hz=float(dcfg.get("snare_noise_lp_hz", 8500.0)),
        tone_decay=float(dcfg.get("snare_tone_decay", 24.0)),
    )
    rim = dsp.synth_rimshot(sr, rng)
    hat_c = dsp.synth_hat(
        sr,
        rng,
        open_=False,
        decay_closed=float(dcfg.get("hat_closed_decay", 75.0)),
        hp_hz=float(dcfg.get("hat_hp_hz", 5500.0)),
        lp_hz=float(dcfg.get("hat_lp_hz", 12500.0)),
        metal_mix=float(dcfg.get("hat_metal_mix", 0.45)),
    )
    hat_o = dsp.synth_hat(
        sr,
        rng,
        open_=True,
        decay_open=float(dcfg.get("hat_open_decay", 8.5)),
        hp_hz=float(dcfg.get("hat_hp_hz", 5500.0)),
        lp_hz=float(dcfg.get("hat_lp_hz", 12500.0)),
        metal_mix=float(dcfg.get("hat_metal_mix", 0.45)),
    )
    clap = dsp.synth_clap(sr, rng)
    tom_h = dsp.synth_tom(sr, rng, low=False)
    tom_l = dsp.synth_tom(sr, rng, low=True)
    cowbell = dsp.synth_cowbell(sr, rng)
    shaker = dsp.synth_shaker(sr, rng)

    breath_bars = set(int(b) for b in fx_cfg.get("breath_bars", []))
    snare_roll_bars = set(int(b) for b in fx_cfg.get("snare_rolls", []))
    final_kick_bars = set(int(b) for b in fx_cfg.get("final_kicks", []))

    rhythm_by_bar: dict[int, list[tuple[str, float, float, float]]] = {}
    for event in rhythm_events or []:
        bar_i, beat, voice, gain, pan = event
        rhythm_by_bar.setdefault(int(bar_i), []).append((str(voice), float(beat), float(gain), float(pan)))

    kicks_all: list[float] = []
    kicks_rel: list[float] = []
    stop_bar = bars if end_bar is None else min(bars, end_bar)

    voices = {
        "kick": kick,
        "snare": snare,
        "rim": rim,
        "hat_closed": hat_c,
        "hat_open": hat_o,
        "clap": clap,
        "tom_high": tom_h,
        "tom_low": tom_l,
        "cowbell": cowbell,
        "shaker": shaker,
    }

    for bar in range(max(0, start_bar), stop_bar):
        sec = _section_for_bar(bar, sections, {"drums": default_style, "drum_swing": swing_default})
        style = sec.get("drums", default_style)
        bar_rel = timebase.drum_bar_start(bar) if timebase is not None else bar * beats_per_bar * beat_sec
        for ev_idx, (voice, beat, gain, pan) in enumerate(_drum_events_for_bar(
            bar,
            style,
            sec,
            breath_bars,
            snare_roll_bars,
            final_kick_bars,
        )):
            dt_h, g_h = _humanize_offsets(1, bar, ev_idx, humanize_cfg)
            event_rel = bar_rel + (timebase.beats(bar, beat) if timebase is not None else beat * beat_sec)
            event_abs = max(0.0, rep_offset_sec + event_rel + dt_h)
            dsp.place_stereo(drums, voices[voice], event_abs, sr, gain=gain * g_h, pan=pan)
            if voice == "kick":
                kicks_all.append(event_abs)
                kicks_rel.append(event_rel)
            elif drum_events_out is not None:
                if voice in ("snare", "clap", "rim"):
                    drum_events_out.setdefault("snare", []).append(event_rel)
                elif voice in ("hat_closed", "hat_open"):
                    drum_events_out.setdefault("hat", []).append(event_rel)

        for ev_idx, event in enumerate(rhythm_by_bar.get(bar, ())):
            voice, beat, gain, pan = event
            dt_h, g_h = _humanize_offsets(2, bar, ev_idx, humanize_cfg)
            event_rel = bar_rel + (timebase.beats(bar, float(beat)) if timebase is not None else float(beat) * beat_sec)
            event_abs = max(0.0, rep_offset_sec + event_rel + dt_h)
            dsp.place_stereo(drums, voices[voice], event_abs, sr, gain=float(gain) * g_h, pan=float(pan))
            if voice == "kick":
                kicks_all.append(event_abs)
                kicks_rel.append(event_rel)
            elif drum_events_out is not None:
                if voice in ("snare", "clap", "rim"):
                    drum_events_out.setdefault("snare", []).append(event_rel)
                elif voice in ("hat_closed", "hat_open"):
                    drum_events_out.setdefault("hat", []).append(event_rel)

    return kicks_all, kicks_rel


def _sub_mix(cfg: dict[str, Any]) -> float:
    """Sub-octave *mix* (0..1) for `synth_sub_bass` voices (`sub_pad`, `sub_bass`).

    `sub_octave` is an integer *octave count* for `analog_lead` (presets such as
    `big_saw_bass` set it to 1). Reading that value as a mix turned every `sub_pad` into a pure
    sine one octave lower. Use `sub_mix` for the mix; a legacy float `sub_octave` strictly
    between 0 and 1 is still honoured.
    """
    if "sub_mix" in cfg:
        return float(np.clip(float(cfg["sub_mix"]), 0.0, 1.0))
    legacy = cfg.get("sub_octave", 0.0)
    if isinstance(legacy, float) and 0.0 < legacy < 1.0:
        return legacy
    return 0.0


def _apply_instrument_dsp(
    bus: np.ndarray,
    cfg: dict[str, Any],
    sr: int,
    bpm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply optional per-instrument waveshaping, SVF modulation, and stereo chorus."""
    if not cfg or not np.any(bus):
        return bus

    if "drive" in cfg or "waveshape_mode" in cfg:
        drive_val = float(cfg.get("drive", 1.5))
        ws_mode = str(cfg.get("waveshape_mode", "soft_tanh"))
        if drive_val > 0.0:
            bus = dsp.waveshape(bus, sr, mode=ws_mode, drive=drive_val)

    # `bus_filter: false` opts a voice out of the one-shot bus envelope, which is correct
    # for pads but dulls a note-based voice that already carries its own per-note filter
    # envelope (e.g. `analog_lead`): the bus ADSR would only bloom on the first note.
    if any(k in cfg for k in ("cutoff_hz", "filter_env_hz", "lfo_to_cutoff")) and cfg.get(
        "bus_filter", True
    ):
        base_cutoff = float(cfg.get("cutoff_hz", 2000.0))
        q_val = float(cfg.get("q", 1.2))
        filter_env_hz = float(cfg.get("filter_env_hz", 0.0))
        lfo_to_cutoff = float(cfg.get("lfo_to_cutoff", 0.0))
        lfo_rate_beats = float(cfg.get("lfo_rate_beats", 1.0))
        lfo_waveform = str(cfg.get("lfo_waveform", "sine"))
        n_samples = bus.shape[1]

        cutoff: float | np.ndarray = base_cutoff
        if filter_env_hz != 0.0:
            f_env = dsp.adsr_envelope(
                n_samples,
                sr,
                attack_s=float(cfg.get("filter_attack_s", 0.01)),
                decay_s=float(cfg.get("filter_decay_s", 0.25)),
                sustain=float(cfg.get("filter_sustain", 0.3)),
                release_s=float(cfg.get("filter_release_s", 0.15)),
            )
            cutoff = cutoff + filter_env_hz * f_env
        if lfo_to_cutoff != 0.0:
            lfo = dsp.lfo_signal(
                n_samples,
                sr,
                bpm=bpm,
                rate_beats=lfo_rate_beats,
                waveform=lfo_waveform,
                rng=rng,
            )
            cutoff = cutoff + lfo_to_cutoff * lfo
        if cfg.get("mseg_cutoff"):
            mseg = dsp.mseg_envelope(
                n_samples,
                sr,
                bpm=bpm,
                points=cfg["mseg_cutoff"],
                loop_beats=float(cfg.get("mseg_beats", 4.0)),
            )
            cutoff = cutoff * mseg
        if isinstance(cutoff, np.ndarray):
            cutoff = np.clip(cutoff, 20.0, 0.45 * float(sr))

        f_mode = str(cfg.get("filter_mode", "lp")).lower()
        if f_mode == "ladder":
            bus = dsp.ladder_filter(
                bus,
                sr,
                cutoff,
                q=q_val,
                drive=float(cfg.get("filter_drive", 1.0)),
            )
        elif f_mode == "comb":
            fc_scalar = float(np.mean(cutoff)) if isinstance(cutoff, np.ndarray) else float(cutoff)
            bus = dsp.comb_filter(
                bus,
                sr,
                freq_hz=fc_scalar,
                feedback=float(cfg.get("comb_feedback", 0.65)),
                damp_hz=float(cfg.get("comb_damp_hz", 4000.0)),
                mix=float(cfg.get("filter_mix", 0.65)),
            )
        elif f_mode == "formant":
            bus = dsp.formant_filter(
                bus,
                sr,
                vowel=str(cfg.get("formant_vowel", "a")),
                q=float(cfg.get("q", 5.0)),
                mix=float(cfg.get("filter_mix", 0.85)),
            )
        else:
            bus = dsp.svf_filter(
                bus,
                sr,
                cutoff,
                q=q_val,
                mode=f_mode,
                poles=int(cfg.get("filter_poles", 1)),
            )

    # Lead-bus highpass: a note-based voice whose peak is dominated by sub-oscillator
    # energy and attack transients loses loudness under a peak-normalising master, because
    # those components compete with the bass bus without adding perceived presence. Rolling
    # off below ~150 Hz hands the headroom back to the mid band that actually cuts through.
    if float(cfg.get("highpass_hz", 0.0)) > 0.0:
        bus = np.stack([dsp._one_pole_hp(bus[ch], sr, float(cfg["highpass_hz"])) for ch in range(bus.shape[0])])

    # Targeted presence lift: applied after the filter so it can restore the mid/presence
    # energy a per-note envelope or a busy bus takes away. Linear and time-invariant, so a
    # bus-level application is equivalent to per-note.
    if cfg.get("presence_hz") is not None and float(cfg.get("presence_gain", 1.0)) != 1.0:
        bus = dsp.parametric_eq(
            bus,
            sr,
            float(cfg["presence_hz"]),
            gain=float(cfg.get("presence_gain", 1.0)),
            q=float(cfg.get("presence_q", 1.2)),
        )

    if "chorus_mix" in cfg or "chorus_voices" in cfg:
        chorus_mix = float(cfg.get("chorus_mix", 0.4))
        chorus_voices = int(cfg.get("chorus_voices", 4))
        if chorus_mix > 0.0:
            bus = dsp.stereo_chorus(bus, sr, voices=chorus_voices, mix=chorus_mix)

    phaser_mix = float(cfg.get("phaser_mix", 0.0))
    if phaser_mix > 0.0:
        bus = dsp.stereo_phaser(
            bus,
            sr,
            mix=phaser_mix,
            rate_hz=float(cfg.get("phaser_rate_hz", 0.28)),
            depth=float(cfg.get("phaser_depth", 0.65)),
            feedback=float(cfg.get("phaser_feedback", 0.25)),
        )

    flanger_mix = float(cfg.get("flanger_mix", 0.0))
    if flanger_mix > 0.0:
        bus = dsp.stereo_flanger(
            bus,
            sr,
            rate_hz=float(cfg.get("flanger_rate_hz", 0.25)),
            depth_ms=float(cfg.get("flanger_depth_ms", 2.5)),
            feedback=float(cfg.get("flanger_fb", 0.5)),
            mix=flanger_mix,
        )

    rotary_mix = float(cfg.get("rotary_mix", 0.0))
    if rotary_mix > 0.0:
        bus = dsp.rotary_speaker(
            bus,
            sr,
            rate_hz=float(cfg.get("rotary_rate_hz", 1.2)),
            mix=rotary_mix,
            depth=float(cfg.get("rotary_depth", 0.65)),
        )

    combulator_mix = float(cfg.get("combulator_mix", 0.0))
    if combulator_mix > 0.0:
        bus = dsp.combulator(
            bus,
            sr,
            freqs=cfg.get("combulator_freqs", (220.0, 277.18, 329.63)),
            feedback=float(cfg.get("combulator_fb", 0.65)),
            damp_hz=float(cfg.get("combulator_damp_hz", 4000.0)),
            mix=combulator_mix,
        )

    if cfg.get("mseg_gain"):
        mg = dsp.mseg_envelope(
            bus.shape[1],
            sr,
            bpm=bpm,
            points=cfg["mseg_gain"],
            loop_beats=float(cfg.get("mseg_beats", 4.0)),
        )
        bus = bus * np.clip(mg, 0.0, 2.0)

    if float(cfg.get("mono_below_hz", 0.0)) > 0.0:
        bus = dsp.mono_below(bus, sr, cutoff_hz=float(cfg["mono_below_hz"]))

    delay_beats = float(cfg.get("delay_beats", 0.0))
    delay_fb = float(cfg.get("delay_fb", 0.32))
    delay_mix = float(cfg.get("delay_mix", 0.0))
    if delay_beats > 0.0 and delay_mix > 0.0:
        beat_sec = 60.0 / max(float(bpm), 1.0)
        wet = dsp.pingpong_delay(
            bus,
            sr,
            delay_s=beat_sec * delay_beats,
            fb=delay_fb,
            damp_hz=float(cfg["delay_damp_hz"]) if cfg.get("delay_damp_hz") is not None else None,
            hp_hz=float(cfg["delay_hp_hz"]) if cfg.get("delay_hp_hz") is not None else None,
        ) - bus
        bus = bus + wet * delay_mix

    reverb_mix = float(cfg.get("reverb_mix", 0.0))
    if reverb_mix > 0.0:
        if cfg.get("reverb_ir_path"):
            ir = dsp.load_reverb_ir(str(cfg["reverb_ir_path"]), sr)
        else:
            ir = dsp.make_stereo_reverb_ir(
                sr,
                rng,
                length_s=float(cfg.get("reverb_length_s", 1.5)),
                rt60=float(cfg.get("reverb_rt60", 1.3)),
            )
        wet = np.stack([dsp.fft_convolve(bus[ch], ir[ch]) for ch in range(bus.shape[0])])
        bus = bus + wet * reverb_mix

    ott_mix = float(cfg.get("ott_mix", 0.0))
    if ott_mix > 0.0:
        bus = dsp.multiband_ott(
            bus,
            sr,
            mix=ott_mix,
            amount=float(cfg.get("ott_amount", 0.75)),
            low_hz=float(cfg.get("ott_low_hz", 250.0)),
            high_hz=float(cfg.get("ott_high_hz", 2500.0)),
        )

    return bus


def _curve_value(points: list[Any], t: float, default: float) -> float:
    """Piecewise-linear interpolation over ``[[fraction, value], ...]`` automation points."""
    if not points:
        return default
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    if t <= xs[0]:
        return ys[0]
    if t >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if t <= xs[i]:
            span = xs[i] - xs[i - 1]
            if span <= 0.0:
                return ys[i]
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (t - xs[i - 1]) / span
    return ys[-1]


def _automation_array(points: list[Any] | None, n: int, t_norm: np.ndarray, default: float, lo: float, hi: float) -> np.ndarray | None:
    """Sample an automation curve at every frame, or return None when no curve is declared.

    Points are piecewise-linearly interpolated (vectorised) and held flat outside the
    declared range, so a curve may start or end anywhere inside ``[0, 1]``.
    """
    if not points:
        return None
    xs = np.array([float(p[0]) for p in points], dtype=np.float64)
    ys = np.array([float(p[1]) for p in points], dtype=np.float64)
    if xs.size == 1:
        return np.full(n, float(np.clip(ys[0], lo, hi)), dtype=np.float64)
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    return np.clip(np.interp(t_norm, xs, ys), lo, hi)


def _stage_drums(ctx: SimpleNamespace) -> None:
    """Drum grooves and `patterns.rhythm` for one repetition; collects kick times for sidechain/timeline."""
    tb = ctx.tb
    bars = ctx.bars
    beat_sec = ctx.beat_sec
    beats_per_bar = ctx.beats_per_bar
    drum_style = ctx.drum_style
    drums = ctx.drums
    drums_cfg = ctx.drums_cfg
    drums_hum = ctx.drums_hum
    fx_cfg = ctx.fx_cfg
    kick_times_all = ctx.kick_times_all
    kick_times_loop = ctx.kick_times_loop
    meta_swing = ctx.meta_swing
    render_end_bar = ctx.render_end_bar
    render_start_bar = ctx.render_start_bar
    rep = ctx.rep
    rep_off = ctx.rep_off
    reps = ctx.reps
    req_end = ctx.req_end
    req_start = ctx.req_start
    rhythm_events = ctx.rhythm_events
    rng = ctx.rng
    sections = ctx.sections
    sr = ctx.sr
    drum_events_rel: dict[str, list[float]] = {}
    k_all, k_rel = _build_drums(
        drums,
        drum_style,
        bars,
        beat_sec,
        rep_off,
        sr,
        rng,
        sections,
        fx_cfg,
        rhythm_events,
        meta_swing,
        start_bar=render_start_bar,
        end_bar=render_end_bar,
        humanize_cfg=drums_hum,
        drums_cfg=drums_cfg,
        beats_per_bar=beats_per_bar,
        timebase=tb,
        drum_events_out=drum_events_rel,
    )
    kick_times_all.extend(k_all)
    ctx.snare_times_all.extend(rep_off + t for t in drum_events_rel.get("snare", []))
    if rep == reps - 1:
        t0_req, t1_req = tb.bar_start(req_start), tb.bar_start(req_end)
        kick_times_loop = [
            round(t - t0_req, 4)
            for t in k_rel
            if t0_req <= t < t1_req
        ]
        assert drum_events_rel is not None
        ctx.snare_times_loop = sorted(
            round(t - t0_req, 4)
            for t in drum_events_rel.get("snare", [])
            if t0_req <= t < t1_req
        )
        ctx.hat_times_loop = sorted(
            round(t - t0_req, 4)
            for t in drum_events_rel.get("hat", [])
            if t0_req <= t < t1_req
        )
    ctx.kick_times_loop = kick_times_loop


def _stage_fx(ctx: SimpleNamespace) -> None:
    """Bar-level impacts and risers plus the `fx.events` one-shot layer for one repetition."""
    tb = ctx.tb
    bar_dur = ctx.bar_dur
    bars = ctx.bars
    beat_sec = ctx.beat_sec
    dry_preview = ctx.dry_preview
    fx = ctx.fx
    fx_cfg = ctx.fx_cfg
    fx_post = ctx.fx_post
    render_end_bar = ctx.render_end_bar
    render_start_bar = ctx.render_start_bar
    rep_off = ctx.rep_off
    rng = ctx.rng
    seed = ctx.seed
    sr = ctx.sr
    # Impacts & Risers
    if not dry_preview and fx_cfg.get("impacts"):
        imp = dsp.synth_impact(sr, rng)
        for b in fx_cfg["impacts"]:
            b_int = int(b)
            if not (render_start_bar <= b_int < render_end_bar):
                continue
            dsp.place_stereo(fx, imp, rep_off + tb.bar_start(b_int), sr, gain=0.8 if b_int >= bars - 4 else 0.55)
    if not dry_preview and fx_cfg.get("risers"):
        for b in fx_cfg["risers"]:
            b_int = int(b)
            if not (render_start_bar <= b_int < render_end_bar):
                continue
            riser = dsp.synth_riser(tb.bar_dur_at(b_int), sr, rng)
            dsp.place_stereo(fx, riser, rep_off + tb.bar_start(b_int), sr, gain=0.32)
    # One-shot events (fx.events): own RNG per event, so the rest stays bit-identical
    if not dry_preview and fx_cfg.get("events"):
        render_events(
            fx,
            fx_cfg["events"],
            bar_dur=bar_dur,
            beat_sec=beat_sec,
            time_offset=rep_off,
            sr=sr,
            seed=seed,
            start_bar=render_start_bar,
            end_bar=render_end_bar,
            post_buf=fx_post,
            timebase=tb,
        )


def _stage_harmony(ctx: SimpleNamespace) -> None:
    """Chord segments: pad voicings, bass line and arpeggio for one repetition."""
    tb = ctx.tb
    arp = ctx.arp
    arp_cfg = ctx.arp_cfg
    arp_enabled = ctx.arp_enabled
    arp_gain = ctx.arp_gain
    arp_hum = ctx.arp_hum
    arp_step_beats = ctx.arp_step_beats
    arp_steps = ctx.arp_steps
    arp_synth = ctx.arp_synth
    bar_dur = ctx.bar_dur
    bass = ctx.bass
    bass_cfg = ctx.bass_cfg
    bass_gain = ctx.bass_gain
    bass_hum = ctx.bass_hum
    bass_steps = ctx.bass_steps
    bass_synth = ctx.bass_synth
    beats_per_bar = ctx.beats_per_bar
    dry_preview = ctx.dry_preview
    is_loop = ctx.is_loop
    pad = ctx.pad
    pad_cfg = ctx.pad_cfg
    pad_gain = ctx.pad_gain
    pad_skank = ctx.pad_skank
    pad_synth = ctx.pad_synth
    prev_bass_freq = ctx.prev_bass_freq
    render_end_bar = ctx.render_end_bar
    render_start_bar = ctx.render_start_bar
    rep_off = ctx.rep_off
    rng = ctx.rng
    sec_defaults = ctx.sec_defaults
    sections = ctx.sections
    segments = ctx.segments
    sr = ctx.sr
    # Chords, Pad, Bass, Arp
    for segment in segments:
        chord_notes, bass_root = segment["notes"], int(segment["root"])
        seg_start, seg_end = segment["start_bar"], segment["end_bar"]
        if seg_end <= render_start_bar or seg_start >= render_end_bar:
            continue
        bar0, bar_last = seg_start, seg_end - 1
        bars_per_chord = bar_last - bar0 + 1
        sec_c = _section_for_bar(bar0, sections, sec_defaults)
        cur_pad_synth = _resolve_synth(sec_c, "pad", pad_synth)
        c_start = rep_off + tb.bar_start(bar0)
        c_dur = bars_per_chord * bar_dur if tb.constant else tb.bar_start(bar0 + bars_per_chord) - tb.bar_start(bar0)
        sec_pad_g = float(sec_c.get("pad_gain", 1.0)) * float(segment.get("gain", 1.0))

        if cur_pad_synth != "none" and sec_pad_g > 0.0:
            if dry_preview:
                n_c = max(2, int(c_dur * sr))
                c_mix = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    c_mix += _dry_preview_voice(dsp.midi_hz(m), c_dur, sr, kind="sine", attack_s=0.02, release_s=0.04)[:n_c]
                norm = 1.0 / max(1, len(chord_notes))
                dsp.place_stereo(pad, np.stack([c_mix, c_mix]) * norm, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "supersaw":
                span_s = c_dur + (1.2 if not is_loop else 0.0)
                n_c = max(2, int(span_s * sr))
                c_l = np.zeros(n_c, dtype=np.float64)
                c_r = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    c_l += dsp.synth_supersaw(f, n_c, sr, rng)
                    c_r += dsp.synth_supersaw(f, n_c, sr, rng)
                atk = 0.7 if not is_loop else 0.04
                rel = 1.2 if not is_loop else 0.04
                env = np.clip(np.arange(n_c) / (atk * sr), 0.0, 1.0) * np.clip(
                    (n_c - np.arange(n_c)) / (rel * sr), 0.0, 1.0
                )
                norm = 1.0 / max(1, len(chord_notes))
                spread = float(np.clip(pad_cfg.get("stereo_spread", 0.65), 0.0, 1.0))
                mid_c = 0.5 * (c_l + c_r)
                side_c = 0.5 * (c_l - c_r) * spread
                c_st = np.stack([(mid_c + side_c) * env, (mid_c - side_c) * env]) * norm
                dsp.place_stereo(pad, c_st, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "polyblep_pulse":
                span_s = c_dur + (1.2 if not is_loop else 0.0)
                n_c = max(2, int(span_s * sr))
                dur_exact = n_c / sr
                duty = float(pad_cfg.get("duty", 0.5))
                c_l = np.zeros(n_c, dtype=np.float64)
                c_r = np.zeros(n_c, dtype=np.float64)
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    c_l += dsp.polyblep_pulse(f * 0.998, dur_exact, sr, duty=duty, phase0=float(rng.random()))[:n_c]
                    c_r += dsp.polyblep_pulse(f * 1.002, dur_exact, sr, duty=duty, phase0=float(rng.random()))[:n_c]
                atk = 0.7 if not is_loop else 0.04
                rel = 1.2 if not is_loop else 0.04
                env = dsp.adsr_envelope(
                    n_c,
                    sr,
                    attack_s=float(pad_cfg.get("amp_attack_s", atk)),
                    decay_s=float(pad_cfg.get("amp_decay_s", 0.12)),
                    sustain=float(pad_cfg.get("amp_sustain", 0.85)),
                    release_s=float(pad_cfg.get("amp_release_s", rel)),
                )
                norm = 1.0 / max(1, len(chord_notes))
                spread = float(np.clip(pad_cfg.get("stereo_spread", 0.65), 0.0, 1.0))
                mid_c = 0.5 * (c_l + c_r)
                side_c = 0.5 * (c_l - c_r) * spread
                c_st = np.stack([(mid_c + side_c) * env, (mid_c - side_c) * env]) * norm
                dsp.place_stereo(pad, c_st, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "additive_saw":
                norm = 1.0 / max(1.0, float(np.sqrt(len(chord_notes))))
                c_l = np.zeros(max(2, int(c_dur * sr)), dtype=np.float64)
                c_r = np.zeros_like(c_l)
                cut0 = float(pad_cfg.get("cutoff_hz", 1100.0))
                cut1 = pad_cfg.get("cutoff_end_hz")
                for m in chord_notes:
                    f = dsp.midi_hz(m)
                    sig_l = dsp.synth_additive_saw(
                        f,
                        c_dur,
                        sr,
                        rng,
                        cutoff_hz=cut0,
                        cutoff_end_hz=float(cut1) if cut1 is not None else None,
                        res=float(pad_cfg.get("res", 0.15)),
                        cents=-8.0,
                        amp_attack_s=float(pad_cfg.get("amp_attack_s", 0.5)),
                        amp_decay_s=float(pad_cfg.get("amp_decay_s", 0.3)),
                        amp_sustain=float(pad_cfg.get("amp_sustain", 0.9)),
                        amp_release_s=float(pad_cfg.get("amp_release_s", 0.7)),
                    )
                    sig_r = dsp.synth_additive_saw(
                        f,
                        c_dur,
                        sr,
                        rng,
                        cutoff_hz=cut0,
                        cutoff_end_hz=float(cut1) if cut1 is not None else None,
                        res=float(pad_cfg.get("res", 0.15)),
                        cents=8.0,
                        amp_attack_s=float(pad_cfg.get("amp_attack_s", 0.5)),
                        amp_decay_s=float(pad_cfg.get("amp_decay_s", 0.3)),
                        amp_sustain=float(pad_cfg.get("amp_sustain", 0.9)),
                        amp_release_s=float(pad_cfg.get("amp_release_s", 0.7)),
                    )
                    c_l += sig_l[: len(c_l)]
                    c_r += sig_r[: len(c_r)]
                c_st = np.stack([c_l, c_r]) * norm
                dsp.place_stereo(pad, c_st, c_start, sr, gain=pad_gain * sec_pad_g)
            elif cur_pad_synth == "sfz":
                sfz_spec = pad_cfg.get("sfz") or pad_cfg.get("sfz_path")
                if sfz_spec:
                    for b_idx in range(bars_per_chord):
                        cur_bar = bar0 + b_idx
                        if not (render_start_bar <= cur_bar < render_end_bar):
                            continue
                        b_start = c_start + b_idx * bar_dur if tb.constant else rep_off + tb.bar_start(bar0 + b_idx)
                        for n_i, m in enumerate(chord_notes):
                            sig = sfz_sampler.render_sfz_note(
                                sfz_spec, int(m), tb.beats(cur_bar, 3.9), sr, velocity=90, rr_index=cur_bar + n_i
                            )
                            dsp.place_stereo(pad, sig, b_start, sr, gain=pad_gain * sec_pad_g * 0.45)
            elif cur_pad_synth == "drawbar_organ":
                for b_idx in range(bars_per_chord):
                    cur_bar = bar0 + b_idx
                    if not (render_start_bar <= cur_bar < render_end_bar):
                        continue
                    b_start = c_start + b_idx * bar_dur if tb.constant else rep_off + tb.bar_start(bar0 + b_idx)
                    drawbars = tuple(float(x) for x in pad_cfg.get("drawbars", (0.7, 0.0, 0.8, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0)))
                    key_click = float(pad_cfg.get("key_click", 0.0))
                    rotary_depth = float(pad_cfg.get("rotary_depth", 0.0))
                    chorus_rate = float(pad_cfg.get("chorus_rate", 2.2))
                    rotary_rate = pad_cfg.get("rotary_rate")
                    percussion_level = float(pad_cfg.get("percussion_level", 0.0))
                    percussion_harmonic = float(pad_cfg.get("percussion_harmonic", 3.0))
                    percussion_decay_s = float(pad_cfg.get("percussion_decay_s", 0.14))
                    overdrive = float(pad_cfg.get("overdrive", 0.0))
                    for m in chord_notes:
                        org = dsp.synth_drawbar_organ(
                            dsp.midi_hz(m),
                            tb.beats(cur_bar, 3.9),
                            sr,
                            drawbars=drawbars,
                            chorus_rate=chorus_rate,
                            key_click=key_click,
                            rotary_depth=rotary_depth,
                            rotary_rate=float(rotary_rate) if rotary_rate is not None else None,
                            percussion_level=percussion_level,
                            percussion_harmonic=percussion_harmonic,
                            percussion_decay_s=percussion_decay_s,
                            overdrive=overdrive,
                        )
                        dsp.place_stereo(pad, org, b_start, sr, gain=pad_gain * sec_pad_g * 0.42)
                    if pad_skank:
                        for bt in range(4):
                            sk_t = b_start + tb.beats(cur_bar, bt + 0.5)
                            for m in chord_notes:
                                sk = dsp.synth_drawbar_organ(
                                    dsp.midi_hz(m),
                                    tb.beats(cur_bar, 0.24),
                                    sr,
                                    drawbars=drawbars,
                                    chorus_rate=chorus_rate,
                                    key_click=key_click,
                                    rotary_depth=rotary_depth,
                                    rotary_rate=float(rotary_rate) if rotary_rate is not None else None,
                                    percussion_level=percussion_level,
                                    percussion_harmonic=percussion_harmonic,
                                    percussion_decay_s=percussion_decay_s,
                                    overdrive=overdrive,
                                )
                                dsp.place_stereo(pad, sk, sk_t, sr, gain=pad_gain * sec_pad_g * 0.82)

        for b_idx in range(bars_per_chord):
            cur_bar = bar0 + b_idx
            if not (render_start_bar <= cur_bar < render_end_bar):
                continue
            sec_b = _section_for_bar(cur_bar, sections, sec_defaults)
            b_start = c_start + b_idx * bar_dur if tb.constant else rep_off + tb.bar_start(bar0 + b_idx)
            cur_bass = sec_b.get("bass", bass_synth)
            cur_bass_g = float(sec_b.get("bass_gain", 1.0))

            if cur_bass and cur_bass != "none" and cur_bass_g > 0.0:
                if cur_bass == "sub_pad":
                    if dry_preview:
                        sig = _dry_preview_voice(dsp.midi_hz(bass_root), tb.beats(cur_bar, 3.95), sr, kind="sine")
                    else:
                        sig = dsp.synth_sub_bass(
                            dsp.midi_hz(bass_root),
                            tb.beats(cur_bar, 3.95),
                            sr,
                            warmth=0.05,
                            release_s=0.3,
                            sub_octave=_sub_mix(bass_cfg),
                        )
                    dsp.place_stereo(bass, sig, b_start, sr, gain=bass_gain * cur_bass_g * 1.35)
                else:
                    for b_ev_idx, (off_b, semi, dur_b, rel_g) in enumerate(_pattern_for_bar(bass_steps, cur_bar)):
                        f = dsp.midi_hz(bass_root + int(semi))
                        dur_s = tb.beats(cur_bar, float(dur_b))
                        if dry_preview:
                            sig = _dry_preview_voice(f, dur_s, sr, kind="sine" if cur_bass == "sub_bass" else "saw")
                        elif cur_bass == "sfz":
                            sfz_spec = bass_cfg.get("sfz") or bass_cfg.get("sfz_path")
                            sig = sfz_sampler.render_sfz_note(
                                sfz_spec, bass_root + int(semi), dur_s, sr,
                                velocity=int(np.clip(round(105 * float(rel_g)), 20, 127)),
                                rr_index=cur_bar * 8 + b_ev_idx,
                            )
                        elif cur_bass == "karplus_strong":
                            sig = dsp.synth_karplus_strong(f, dur_s, sr, rng, damping=0.993, brightness=0.38)
                        elif cur_bass == "pluck":
                            sig = dsp.synth_pluck(f, dur_s, sr, duty=0.38, decay=8.5)
                        elif cur_bass == "additive_saw":
                            sig = dsp.synth_additive_saw(
                                f,
                                dur_s,
                                sr,
                                rng,
                                cutoff_hz=float(bass_cfg.get("cutoff_hz", 900.0)),
                                cutoff_end_hz=float(bass_cfg["cutoff_end_hz"]) if "cutoff_end_hz" in bass_cfg else None,
                                cutoff_env_hz=float(bass_cfg.get("cutoff_env_hz", 0.0)),
                                cutoff_decay_s=float(bass_cfg.get("cutoff_decay_s", 0.11)),
                                res=float(bass_cfg.get("res", 0.25)),
                                amp_attack_s=float(bass_cfg.get("amp_attack_s", 0.005)),
                                amp_decay_s=float(bass_cfg.get("amp_decay_s", 0.12)),
                                amp_sustain=float(bass_cfg.get("amp_sustain", 0.85)),
                                amp_release_s=float(bass_cfg.get("amp_release_s", 0.04)),
                            )
                        elif cur_bass == "analog_lead":
                            sig = dsp.synth_analog_lead(
                                f,
                                dur_s,
                                sr,
                                rng,
                                voices=int(bass_cfg.get("voices", 3)),
                                detune_cents=float(bass_cfg.get("detune_cents", 22.0)),
                                duty=float(bass_cfg.get("duty", 0.5)),
                                pulse_mix=float(bass_cfg.get("pulse_mix", 0.25)),
                                sub_level=float(bass_cfg.get("sub_level", 0.5)),
                                sub_octave=int(bass_cfg.get("sub_octave", 1)),
                                amp_attack_s=float(bass_cfg.get("amp_attack_s", 0.006)),
                                amp_decay_s=float(bass_cfg.get("amp_decay_s", 0.22)),
                                amp_sustain=float(bass_cfg.get("amp_sustain", 0.45)),
                                amp_release_s=float(bass_cfg.get("amp_release_s", 0.06)),
                                cutoff_hz=float(bass_cfg.get("cutoff_hz", 260.0)),
                                q=float(bass_cfg.get("q", 1.0)),
                                filter_env_hz=float(bass_cfg.get("filter_env_hz", 1300.0)),
                                filter_decay_s=float(bass_cfg.get("filter_decay_s", 0.16)),
                                filter_sustain=float(bass_cfg.get("filter_sustain", 0.05)),
                                width=float(bass_cfg.get("width", 1.35)),
                                filter_keytrack=float(bass_cfg.get("filter_keytrack", 0.0)),
                                filter_poles=int(bass_cfg.get("filter_poles", 1)),
                                start_freq=prev_bass_freq,
                                glide_s=float(bass_cfg.get("glide_s", 0.0)),
                                vibrato_rate_hz=float(bass_cfg.get("vibrato_rate_hz", 0.0)),
                                vibrato_cents=float(bass_cfg.get("vibrato_cents", 0.0)),
                                vibrato_delay_s=float(bass_cfg.get("vibrato_delay_s", 0.0)),
                                pwm_rate_hz=float(bass_cfg.get("pwm_rate_hz", 0.0)),
                                pwm_depth=float(bass_cfg.get("pwm_depth", 0.0)),
                                velocity=float(rel_g),
                                vel_to_cutoff=float(bass_cfg.get("vel_to_cutoff", 0.0)),
                            )
                            prev_bass_freq = f
                        elif cur_bass == "polyblep_pulse":
                            raw = dsp.polyblep_pulse(f, dur_s, sr, duty=float(bass_cfg.get("duty", 0.35)))
                            env = dsp.adsr_envelope(
                                len(raw),
                                sr,
                                attack_s=float(bass_cfg.get("amp_attack_s", 0.004)),
                                decay_s=float(bass_cfg.get("amp_decay_s", 0.12)),
                                sustain=float(bass_cfg.get("amp_sustain", 0.7)),
                                release_s=float(bass_cfg.get("amp_release_s", 0.05)),
                            )
                            sig = raw * env
                        else:
                            sig = dsp.synth_sub_bass(
                                f,
                                dur_s,
                                sr,
                                warmth=float(bass_cfg.get("warmth", 0.38)),
                                sub_octave=_sub_mix(bass_cfg),
                            )
                        dt_h, g_h = _humanize_offsets(3, cur_bar, b_ev_idx, bass_hum)
                        dsp.place_stereo(
                            bass,
                            sig,
                            max(0.0, b_start + tb.beats(cur_bar, float(off_b)) + dt_h),
                            sr,
                            gain=bass_gain * cur_bass_g * float(rel_g) * g_h,
                        )

            cur_arp_g = float(sec_b.get("arp_gain", 1.0 if arp_enabled else 0.0))
            cur_arp_synth = _resolve_synth(sec_b, "arp", arp_synth)
            if cur_arp_g > 0.0 and cur_arp_synth != "none":
                if arp_steps:
                    arp_events = arp_steps
                else:
                    seq = [chord_notes[i % len(chord_notes)] for i in range(len(chord_notes))] + [
                        chord_notes[-1] + 12
                    ]
                    n_steps = max(1, int(round(beats_per_bar / arp_step_beats)))
                    arp_events = [
                        [
                            round(k * arp_step_beats, 4),
                            int(seq[k % len(seq)] + 12 - chord_notes[0]),
                            round(arp_step_beats * 0.85, 4),
                            round(1.1 if k % 4 == 0 else 0.78, 4),
                        ]
                        for k in range(n_steps)
                    ]
                for k, (off_b, semi, dur_b, rel_g) in enumerate(_pattern_for_bar(arp_events, cur_bar)):
                    dt_h, g_h = _humanize_offsets(4, cur_bar, k, arp_hum)
                    at = max(0.0, b_start + tb.beats(cur_bar, float(off_b)) + dt_h)
                    f = dsp.midi_hz(min(chord_notes) + int(semi))
                    dur_s = tb.beats(cur_bar, float(dur_b))
                    if dry_preview:
                        sig = _dry_preview_voice(f, dur_s, sr, kind="pulse")
                    elif cur_arp_synth == "karplus_strong":
                        sig = dsp.synth_karplus_strong(
                            f,
                            dur_s,
                            sr,
                            rng,
                            damping=float(arp_cfg.get("damping", 0.994)),
                            brightness=float(arp_cfg.get("brightness", 0.55)),
                            strike_mix=float(arp_cfg.get("strike_mix", 0.25)),
                        )
                    elif cur_arp_synth == "sfz":
                        sfz_spec = arp_cfg.get("sfz") or arp_cfg.get("sfz_path")
                        sig = sfz_sampler.render_sfz_note(
                            sfz_spec, min(chord_notes) + int(semi), dur_s, sr,
                            velocity=int(np.clip(round(100 * float(rel_g)), 20, 127)),
                            rr_index=cur_bar * 16 + k,
                        )
                    elif cur_arp_synth == "mallet":
                        sig = dsp.synth_mallet(
                            f,
                            dur_s,
                            sr,
                            rng,
                            strike_bright=float(arp_cfg.get("strike_bright", 1.0)),
                            overtone_mix=float(arp_cfg.get("overtone_mix", 0.25)),
                            decay=float(arp_cfg.get("decay", 5.5)),
                            release_s=float(arp_cfg.get("amp_release_s", 0.14)),
                        )
                    else:
                        sig = dsp.synth_pluck(f, dur_s, sr, decay=float(arp_cfg.get("decay", 14.0)))
                    dsp.place_stereo(
                        arp,
                        sig,
                        at,
                        sr,
                        gain=arp_gain * cur_arp_g * float(rel_g) * g_h,
                        pan=0.34 * np.sin(k * 0.55),
                    )
    ctx.prev_bass_freq = prev_bass_freq


def _stage_lead(ctx: SimpleNamespace) -> None:
    """Lead melody (`patterns.lead`) for one repetition; records lead events for the timeline."""
    tb = ctx.tb
    _sustained_dur_beats = ctx._sustained_dur_beats
    beats_per_bar = ctx.beats_per_bar
    dry_preview = ctx.dry_preview
    lead = ctx.lead
    lead_bright = ctx.lead_bright
    lead_cfg = ctx.lead_cfg
    lead_events = ctx.lead_events
    lead_gain = ctx.lead_gain
    lead_hum = ctx.lead_hum
    lead_notes = ctx.lead_notes
    lead_synth = ctx.lead_synth
    prev_lead_freq = ctx.prev_lead_freq
    render_end_bar = ctx.render_end_bar
    render_start_bar = ctx.render_start_bar
    rep = ctx.rep
    rep_off = ctx.rep_off
    reps = ctx.reps
    req_end = ctx.req_end
    req_start = ctx.req_start
    rng = ctx.rng
    sec_defaults = ctx.sec_defaults
    sections = ctx.sections
    sr = ctx.sr
    # Lead
    if lead_synth and lead_synth != "none":
        for idx, (bar_i, bt_in_bar, midi_note, dur_b) in enumerate(lead_notes):
            bar_int = int(bar_i)
            if not (render_start_bar <= bar_int < render_end_bar):
                continue
            sec_l = _section_for_bar(bar_int, sections, sec_defaults)
            cur_lead_synth = _resolve_synth(sec_l, "lead", lead_synth)
            if cur_lead_synth == "none":
                continue
            lt_rel = tb.note_time(float(bar_i), float(bt_in_bar))
            lt_abs = rep_off + lt_rel
            f = dsp.midi_hz(float(midi_note))
            eff_dur_b = _sustained_dur_beats(float(bar_i) * beats_per_bar + float(bt_in_bar), float(dur_b))
            dur_s = tb.span(float(bar_i) * beats_per_bar + float(bt_in_bar), eff_dur_b)
            if dry_preview:
                sig = _dry_preview_voice(f, dur_s * 0.95, sr, kind="saw")
            elif cur_lead_synth == "sfz":
                sfz_spec = lead_cfg.get("sfz") or lead_cfg.get("sfz_path")
                sig = sfz_sampler.render_sfz_note(
                    sfz_spec, int(midi_note), dur_s, sr, velocity=105, rr_index=idx
                )
            elif cur_lead_synth == "karplus_strong":
                sig = dsp.synth_karplus_strong(
                    f,
                    dur_s * 0.95,
                    sr,
                    rng,
                    damping=float(lead_cfg.get("damping", 0.9965)),
                    brightness=float(lead_cfg.get("brightness", 0.58)),
                    strike_mix=float(lead_cfg.get("strike_mix", 0.45)),
                )
            elif cur_lead_synth == "pluck":
                sig = dsp.synth_pluck(f, dur_s * 0.9, sr, duty=0.35, decay=9.0)
            elif cur_lead_synth == "additive_saw":
                sig = dsp.synth_additive_saw(
                    f,
                    dur_s * 0.95,
                    sr,
                    rng,
                    cutoff_hz=float(lead_cfg.get("cutoff_hz", 3200.0)),
                    cutoff_end_hz=float(lead_cfg["cutoff_end_hz"]) if "cutoff_end_hz" in lead_cfg else None,
                    cutoff_env_hz=float(lead_cfg.get("cutoff_env_hz", 0.0)),
                    cutoff_decay_s=float(lead_cfg.get("cutoff_decay_s", 0.22)),
                    res=float(lead_cfg.get("res", 0.2)),
                    vib=float(lead_cfg.get("vib", 0.004)),
                    amp_attack_s=float(lead_cfg.get("amp_attack_s", 0.008)),
                    amp_decay_s=float(lead_cfg.get("amp_decay_s", 0.16)),
                    amp_sustain=float(lead_cfg.get("amp_sustain", 0.72)),
                    amp_release_s=float(lead_cfg.get("amp_release_s", 0.1)),
                )
            elif cur_lead_synth == "polyblep_pulse":
                raw = dsp.polyblep_pulse(f, dur_s * 0.9, sr, duty=float(lead_cfg.get("duty", 0.4)))
                env = dsp.adsr_envelope(
                    len(raw),
                    sr,
                    attack_s=float(lead_cfg.get("amp_attack_s", 0.008)),
                    decay_s=float(lead_cfg.get("amp_decay_s", 0.15)),
                    sustain=float(lead_cfg.get("amp_sustain", 0.75)),
                    release_s=float(lead_cfg.get("amp_release_s", 0.08)),
                )
                sig = raw * env
            elif cur_lead_synth == "analog_lead":
                sig = dsp.synth_analog_lead(
                    f,
                    dur_s,
                    sr,
                    rng,
                    voices=int(lead_cfg.get("voices", 3)),
                    detune_cents=float(lead_cfg.get("detune_cents", 20.0)),
                    duty=float(lead_cfg.get("duty", 0.5)),
                    pulse_mix=float(lead_cfg.get("pulse_mix", 0.30)),
                    sub_level=float(lead_cfg.get("sub_level", 0.0)),
                    sub_octave=int(lead_cfg.get("sub_octave", 1)),
                    amp_attack_s=float(lead_cfg.get("amp_attack_s", 0.012)),
                    amp_decay_s=float(lead_cfg.get("amp_decay_s", 0.12)),
                    amp_sustain=float(lead_cfg.get("amp_sustain", 0.78)),
                    amp_release_s=float(lead_cfg.get("amp_release_s", 0.12)),
                    cutoff_hz=float(lead_cfg.get("cutoff_hz", 4600.0)),
                    q=float(lead_cfg.get("q", 1.2)),
                    filter_env_hz=float(lead_cfg.get("filter_env_hz", 5200.0)),
                    filter_attack_s=float(lead_cfg.get("filter_attack_s", 0.010)),
                    filter_decay_s=float(lead_cfg.get("filter_decay_s", 0.14)),
                    filter_sustain=float(lead_cfg.get("filter_sustain", 0.75)),
                    filter_release_s=float(lead_cfg.get("filter_release_s", 0.10)),
                    filter_mode=str(lead_cfg.get("filter_mode", "lp")),
                    width=float(lead_cfg.get("width", 1.0)),
                    tail_s=lead_cfg.get("release_tail_s", None),
                    filter_keytrack=float(lead_cfg.get("filter_keytrack", 0.0)),
                    filter_poles=int(lead_cfg.get("filter_poles", 1)),
                    start_freq=prev_lead_freq if prev_lead_freq is not None else lead_cfg.get("start_freq", None),
                    glide_s=float(lead_cfg.get("glide_s", 0.0)),
                    vibrato_rate_hz=float(lead_cfg.get("vibrato_rate_hz", 0.0)),
                    vibrato_cents=float(lead_cfg.get("vibrato_cents", 0.0)),
                    vibrato_delay_s=float(lead_cfg.get("vibrato_delay_s", 0.0)),
                    pwm_rate_hz=float(lead_cfg.get("pwm_rate_hz", 0.0)),
                    pwm_depth=float(lead_cfg.get("pwm_depth", 0.0)),
                    velocity=float(lead_cfg.get("velocity", 1.0)),
                    vel_to_cutoff=float(lead_cfg.get("vel_to_cutoff", 0.0)),
                )
                prev_lead_freq = f
            elif cur_lead_synth == "mallet":
                sig = dsp.synth_mallet(
                    f,
                    dur_s,
                    sr,
                    rng,
                    strike_bright=float(lead_cfg.get("strike_bright", 1.0)),
                    overtone_mix=float(lead_cfg.get("overtone_mix", 0.25)),
                    decay=float(lead_cfg.get("decay", 5.5)),
                    release_s=float(lead_cfg.get("amp_release_s", 0.14)),
                )
            elif cur_lead_synth == "fm_voice":
                sig = dsp.synth_fm_voice(
                    f,
                    dur_s * 0.9,
                    sr,
                    ratio=float(lead_cfg.get("ratio", 2.0)),
                    mod_index=float(lead_cfg.get("mod_index", 2.5)),
                    mod_env_amount=float(lead_cfg.get("mod_env_amount", 3.0)),
                    mod_decay_s=float(lead_cfg.get("mod_decay_s", 0.18)),
                    feedback=float(lead_cfg.get("feedback", 0.0)),
                    amp_attack_s=float(lead_cfg.get("amp_attack_s", 0.005)),
                    amp_decay_s=float(lead_cfg.get("amp_decay_s", 0.18)),
                    amp_sustain=float(lead_cfg.get("amp_sustain", 0.6)),
                    amp_release_s=float(lead_cfg.get("amp_release_s", 0.12)),
                )
            else:
                bright = lead_bright * float(sec_l.get("lead_bright", 1.0))
                sig = dsp.synth_fm_lead(f, dur_s * 0.9, sr, bright=bright)
            dt_h, g_h = _humanize_offsets(5, bar_int, idx, lead_hum)
            dsp.place_stereo(
                lead,
                sig,
                max(0.0, lt_abs + dt_h),
                sr,
                gain=lead_gain * float(sec_l.get("lead_gain", 1.0)) * g_h,
                pan=0.14 * np.sin(idx * 0.7),
            )
            if rep == reps - 1 and req_start <= bar_int < req_end:
                lead_events.append(
                    {"t": round(lt_rel - tb.bar_start(req_start), 4), "note": int(midi_note), "dur": round(dur_s, 4)}
                )
    ctx.prev_lead_freq = prev_lead_freq


def _stage_extra_tracks(ctx: SimpleNamespace) -> None:
    """Legacy `patterns.extra_tracks` (mixed into the lead bus) for one repetition."""
    tb = ctx.tb
    _sustained_dur_beats = ctx._sustained_dur_beats
    beats_per_bar = ctx.beats_per_bar
    dry_preview = ctx.dry_preview
    lead = ctx.lead
    patterns = ctx.patterns
    render_end_bar = ctx.render_end_bar
    render_start_bar = ctx.render_start_bar
    rep_off = ctx.rep_off
    rng = ctx.rng
    sr = ctx.sr
    for t_idx, extra in enumerate(patterns.get("extra_tracks", [])):
        extra_gain = float(extra.get("gain", 0.5))
        extra_pan = float(np.clip(extra.get("pan", 0.0), -1.0, 1.0))
        extra_sfz = extra.get("sfz") or extra.get("sfz_path")
        extra_synth = str(extra.get("synth", "sfz" if extra_sfz else "analog_lead"))
        for n_idx, ev in enumerate(extra.get("notes", [])):
            eb, ebt, en, ed = ev[:4]
            vel = int(ev[4]) if len(ev) == 5 else 92
            bar_int = int(eb)
            if not (render_start_bar <= bar_int < render_end_bar):
                continue
            et_abs = rep_off + tb.note_time(float(eb), float(ebt))
            f = dsp.midi_hz(float(en))
            eff_ed = _sustained_dur_beats(float(eb) * beats_per_bar + float(ebt), float(ed))
            dur_s = tb.span(float(eb) * beats_per_bar + float(ebt), eff_ed)
            if dry_preview:
                sig = _dry_preview_voice(f, dur_s * 0.95, sr, kind="saw")
            elif extra_synth == "sfz" and extra_sfz:
                sig = sfz_sampler.render_sfz_note(
                    extra_sfz, int(en), dur_s, sr, velocity=vel, rr_index=n_idx
                )
            elif extra_synth == "pluck":
                sig = dsp.synth_pluck(f, dur_s, sr, duty=0.35, decay=9.0)
            elif extra_synth == "fm_lead":
                sig = dsp.synth_fm_lead(f, dur_s, sr, bright=float(extra.get("bright", 1.0)))
            else:
                sig = dsp.synth_analog_lead(
                    f,
                    dur_s,
                    sr,
                    rng,
                    voices=int(extra.get("voices", 2)),
                    detune_cents=float(extra.get("detune_cents", 10.0)),
                    pulse_mix=float(extra.get("pulse_mix", 0.35)),
                    cutoff_hz=float(extra.get("cutoff_hz", 2600.0)),
                    amp_attack_s=float(extra.get("amp_attack_s", 0.015)),
                    amp_decay_s=float(extra.get("amp_decay_s", 0.25)),
                    amp_sustain=float(extra.get("amp_sustain", 0.65)),
                    amp_release_s=float(extra.get("amp_release_s", 0.14)),
                )
            dsp.place_stereo(
                lead,
                sig,
                max(0.0, et_abs),
                sr,
                gain=extra_gain * (vel / 127.0),
                pan=extra_pan,
            )


def _stage_bus_dsp(ctx: SimpleNamespace) -> None:
    """Per-instrument bus DSP and pad/arp filter sweeps (skipped in dry preview)."""
    arp = ctx.arp
    arp_cfg = ctx.arp_cfg
    bass = ctx.bass
    bass_cfg = ctx.bass_cfg
    bpm = ctx.bpm
    dry_preview = ctx.dry_preview
    dsp_cfg = ctx.dsp_cfg
    lead = ctx.lead
    lead_cfg = ctx.lead_cfg
    loop_dur = ctx.loop_dur
    pad = ctx.pad
    pad_cfg = ctx.pad_cfg
    render_origin_sec = ctx.render_origin_sec
    reps = ctx.reps
    seed = ctx.seed
    sr = ctx.sr
    if not dry_preview:
        dsp_rng = np.random.default_rng(seed)
        bass = _apply_instrument_dsp(bass, bass_cfg, sr, bpm, dsp_rng)
        pad = _apply_instrument_dsp(pad, pad_cfg, sr, bpm, dsp_rng)
        arp = _apply_instrument_dsp(arp, arp_cfg, sr, bpm, dsp_rng)
        lead = _apply_instrument_dsp(lead, lead_cfg, sr, bpm, dsp_rng)

        # Optional STFT filter sweep on pad (and optional arp filter sweep).
        cut_points = list(dsp_cfg.get("pad_cutoff_points") or [])
        cut_points += list(dsp_cfg.get("pad_cutoff_curve") or [])
        cut_points.sort(key=lambda p: float(p[0]))
        if cut_points and np.any(pad):
            pts = [
                (float(rep * loop_dur - render_origin_sec + float(p[0]) * loop_dur), float(p[1]))
                for rep in range(reps)
                for p in cut_points
            ]
            lpf = dsp.lowpass_fn(pts, order=2.0)
            pad = np.stack([dsp.stft_filter(pad[ch], sr, lpf) for ch in range(2)])

        arp_cut_points = list(dsp_cfg.get("arp_cutoff_points") or [])
        arp_cut_points += list(dsp_cfg.get("arp_cutoff_curve") or [])
        arp_cut_points.sort(key=lambda p: float(p[0]))
        if arp_cut_points and np.any(arp):
            pts_a = [
                (float(rep * loop_dur - render_origin_sec + float(p[0]) * loop_dur), float(p[1]))
                for rep in range(reps)
                for p in arp_cut_points
            ]
            lpf_a = dsp.lowpass_fn(pts_a, order=1.5)
            arp = np.stack([dsp.stft_filter(arp[ch], sr, lpf_a) for ch in range(2)])
    ctx.arp = arp
    ctx.bass = bass
    ctx.lead = lead
    ctx.pad = pad


def _stage_mixdown(ctx: SimpleNamespace) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Automation, sidechain, delay/reverb sends, fades, mastering and timeline assembly."""
    tb = ctx.tb
    free_tracks = ctx.free_tracks
    track_bufs = ctx.track_bufs
    track_events = ctx.track_events
    arp = ctx.arp
    bar_dur = ctx.bar_dur
    bars = ctx.bars
    bars_range = ctx.bars_range
    bass = ctx.bass
    beat_sec = ctx.beat_sec
    bpm = ctx.bpm
    drums = ctx.drums
    dry_preview = ctx.dry_preview
    dsp_cfg = ctx.dsp_cfg
    fx = ctx.fx
    fx_cfg = ctx.fx_cfg
    fx_post = ctx.fx_post
    is_loop = ctx.is_loop
    kick_times_all = ctx.kick_times_all
    kick_times_loop = ctx.kick_times_loop
    lead = ctx.lead
    lead_events = ctx.lead_events
    loop_dur = ctx.loop_dur
    meta = ctx.meta
    n_loop = ctx.n_loop
    n_total = ctx.n_total
    pad = ctx.pad
    render_origin_sec = ctx.render_origin_sec
    render_start_bar = ctx.render_start_bar
    req_end = ctx.req_end
    req_start = ctx.req_start
    rng = ctx.rng
    sections = ctx.sections
    seed = ctx.seed
    segments = ctx.segments
    spec = ctx.spec
    sr = ctx.sr
    times = np.arange(n_total) / sr
    if bars_range is not None:
        t_frac = ((times + render_origin_sec) % loop_dur) / loop_dur if loop_dur else np.zeros(n_total)
    else:
        t_frac = (np.arange(n_total) % n_loop) / n_loop if n_loop else np.zeros(n_total)

    def _auto(key: str, default: float, lo: float, hi: float) -> np.ndarray | float:
        curve = dsp_cfg.get(key)
        sampled = _automation_array(curve, n_total, t_frac, default, lo, hi)
        return default if sampled is None else sampled

    for bus_key, bus_name in (
        ("pad_gain_curve", "pad"),
        ("arp_gain_curve", "arp"),
        ("lead_gain_curve", "lead"),
        ("bass_gain_curve", "bass"),
    ):
        if dsp_cfg.get(bus_key):
            scaled = _automation_array(dsp_cfg[bus_key], n_total, t_frac, 1.0, 0.0, 2.0)
            if scaled is not None:
                if bus_name == "pad":
                    pad = pad * scaled
                elif bus_name == "arp":
                    arp = arp * scaled
                elif bus_name == "lead":
                    lead = lead * scaled
                else:
                    bass = bass * scaled

    if dry_preview:
        duck = 1.0
        verb = np.zeros_like(drums)
    else:
        duck = dsp.sidechain_duck(
            times,
            kick_times_all,
            depth=_auto("sidechain_depth_curve", float(dsp_cfg.get("sidechain_depth", 0.55)), 0.0, 0.95),
            release_rate=_auto("sidechain_release_curve", float(dsp_cfg.get("sidechain_release", 9.0)), 0.5, 60.0),
        )
        snare_depth_default = float(dsp_cfg.get("sidechain_snare_depth", 0.0))
        if snare_depth_default > 0.0 or dsp_cfg.get("sidechain_snare_depth_curve"):
            duck = duck * dsp.sidechain_duck(
                times,
                ctx.snare_times_all,
                depth=_auto("sidechain_snare_depth_curve", snare_depth_default, 0.0, 0.95),
                release_rate=float(dsp_cfg.get("sidechain_snare_release", 14.0)),
            )

        delay_beats = float(dsp_cfg.get("delay_beats", 0.75))
        delay_fb_default = float(dsp_cfg.get("delay_fb", 0.36))
        delay_fb = _auto("delay_fb_curve", delay_fb_default, 0.0, 0.92)
        if delay_beats > 0.0 and (delay_fb_default > 0.0 or dsp_cfg.get("delay_fb_curve")):
            delay_damp_hz = dsp_cfg.get("delay_damp_hz")
            delay_hp_hz = dsp_cfg.get("delay_hp_hz")
            damp_auto = _auto("delay_damp_curve", float(delay_damp_hz) if delay_damp_hz is not None else 0.0, 0.0, 0.45 * sr)
            lead = dsp.pingpong_delay(
                lead,
                sr,
                delay_s=beat_sec * delay_beats,
                fb=delay_fb,
                damp_hz=(float(delay_damp_hz) if delay_damp_hz is not None else None)
                if not dsp_cfg.get("delay_damp_curve")
                else damp_auto,
                hp_hz=float(delay_hp_hz) if delay_hp_hz is not None else None,
            )

        rng = np.random.default_rng(seed)
        if dsp_cfg.get("reverb_ir_path"):
            ir = dsp.load_reverb_ir(str(dsp_cfg["reverb_ir_path"]), sr)
        else:
            ir = dsp.make_stereo_reverb_ir(
                sr,
                rng,
                length_s=float(dsp_cfg.get("reverb_length_s", 2.0)),
                rt60=float(dsp_cfg.get("reverb_rt60", 1.8)),
                hf_damp=float(dsp_cfg.get("reverb_hf_damp", 0.0)),
            )
        send = pad * 0.42 + lead * 0.36 + arp * 0.28 + drums * 0.08 + fx * 0.4
        for f_track in free_tracks:
            f_auto = f_track.get("automation") or {}
            if "reverb_send" in f_auto:
                f_send = automation_values(f_auto["reverb_send"], tb, _loop_times(ctx, n_total), "reverb_send")
            else:
                f_send = float(f_track.get("reverb_send", 0.3))
            send = send + track_bufs[str(f_track["name"])] * f_send
        verb = np.stack([dsp.fft_convolve(send[ch], ir[ch]) for ch in range(2)]) * _auto(
            "reverb_mix_curve", float(dsp_cfg.get("reverb_mix", 0.45)), 0.0, 1.0
        )

    bass_ducked = bass * duck
    pad_ducked = pad * duck
    arp_ducked = arp * duck

    raw_stems = {
        "drums": drums,
        "bass": bass_ducked,
        "pad": pad_ducked,
        "arp": arp_ducked,
        "lead": lead,
        "fx": fx,
        "reverb": verb,
    }
    mix_all = drums + fx + verb + pad_ducked + arp_ducked + bass_ducked + lead
    for f_track in free_tracks:
        t_name = str(f_track["name"])
        t_buf = track_bufs[t_name]
        duck_amt = float(f_track.get("duck", 0.0))
        if duck_amt > 0.0 and not dry_preview:
            t_buf = t_buf * (1.0 - duck_amt + duck_amt * duck)
        d_send = float(f_track.get("delay_send", 0.0))
        if d_send > 0.0 and not dry_preview:
            dry_part = t_buf * d_send
            t_buf = t_buf + (
                dsp.pingpong_delay(dry_part, sr, delay_s=beat_sec * float(dsp_cfg.get("delay_beats", 0.75)),
                                   fb=float(dsp_cfg.get("delay_fb", 0.36)))
                - dry_part
            )
        raw_stems[f"track_{t_name}"] = t_buf
        mix_all = mix_all + t_buf

    if bars_range is not None:
        if tb.constant:
            s0 = int(round((req_start - render_start_bar) * bar_dur * sr))
            s1 = s0 + int(round((req_end - req_start) * bar_dur * sr))
        else:
            s0 = int(round((tb.bar_start(req_start) - tb.bar_start(render_start_bar)) * sr))
            s1 = s0 + int(round((tb.bar_start(req_end) - tb.bar_start(req_start)) * sr))
        out_raw = mix_all[:, s0:s1]
        stems = {name: arr[:, s0:s1] for name, arr in raw_stems.items()}
        out_dur = (req_end - req_start) * bar_dur if tb.constant else tb.bar_start(req_end) - tb.bar_start(req_start)
    elif is_loop and not dry_preview:
        out_raw = mix_all[:, n_loop : n_loop * 2]
        stems = {name: arr[:, n_loop : n_loop * 2] for name, arr in raw_stems.items()}
        out_dur = loop_dur
    else:
        out_raw = mix_all
        stems = dict(raw_stems)
        out_dur = loop_dur

    if bars_range is None and not is_loop and fx_cfg.get("fade_out_bar") is not None:
        fade_t0 = tb.bar_start(int(fx_cfg["fade_out_bar"]))
        fade_rate = float(fx_cfg.get("fade_out_rate", 0.45))
        t_out = np.arange(out_raw.shape[1]) / sr
        fade_env = np.where(t_out >= fade_t0, np.exp(-(t_out - fade_t0) * fade_rate), 1.0)
        fade_env *= np.clip((loop_dur - t_out) / 0.25, 0.0, 1.0)
        out_raw = out_raw * fade_env
        stems = {name: arr * fade_env for name, arr in stems.items()}

    if fx_cfg.get("breath_cuts"):
        origin_t = tb.bar_start(req_start) if bars_range is not None else 0.0
        n_out_raw = out_raw.shape[1]
        for cut_spec in fx_cfg["breath_cuts"]:
            cut_bar = int(cut_spec["bar"])
            cut_sec = float(cut_spec.get("sec", 0.22))
            t_end = tb.bar_start(cut_bar) - origin_t
            t_start = t_end - cut_sec
            i0 = max(0, int(round(t_start * sr)))
            i1 = min(n_out_raw, int(round(t_end * sr)))
            if i1 > i0:
                ramp = np.linspace(1.0, 0.0, i1 - i0) ** 2
                out_raw[:, i0:i1] *= ramp
                for arr in stems.values():
                    arr[:, i0:i1] *= ramp

    if np.any(fx_post):
        if bars_range is not None:
            post = fx_post[:, s0:s1]
        elif is_loop and not dry_preview:
            post = fx_post[:, n_loop : n_loop * 2]
        else:
            post = fx_post
        post_ir = dsp.make_stereo_reverb_ir(sr, np.random.default_rng(seed + 1), length_s=2.6, rt60=2.4)
        post_wet = np.stack([dsp.fft_convolve(post[ch], post_ir[ch]) for ch in range(2)])
        post_mix = post + post_wet * float(dsp_cfg.get("post_fade_reverb_mix", 0.35))
        out_raw = out_raw + post_mix
        stems["fx"] = stems["fx"] + post_mix

    n_out = out_raw.shape[1]
    if bars_range is not None:
        t_out_frac = (((np.arange(n_out) / sr) + tb.bar_start(req_start)) % loop_dur) / loop_dur if loop_dur else np.zeros(n_out)
    else:
        t_out_frac = (np.arange(n_out) % n_loop) / n_loop if n_loop else np.zeros(n_out)

    def _auto_out(key: str, default: float, lo: float, hi: float) -> np.ndarray | float:
        sampled = _automation_array(dsp_cfg.get(key), n_out, t_out_frac, default, lo, hi)
        return default if sampled is None else sampled

    if dry_preview:
        loop_stereo = dsp.master_limit(out_raw, drive=1.0, peak=0.89, sr=sr)
    else:
        shaped = dsp.mid_side_shape(
            out_raw,
            sr,
            mono_below_hz=float(dsp_cfg.get("mid_side_mono_hz", 130.0)),
            side_width=_auto_out("mid_side_width_curve", float(dsp_cfg.get("mid_side_width", 1.25)), 0.0, 2.5),
        )
        glue_amt = float(dsp_cfg.get("glue", 0.0))
        if glue_amt > 0.0:
            shaped = dsp.bus_glue(shaped, sr, amount=glue_amt)
        ott_mix = float(dsp_cfg.get("ott_mix", 0.0))
        if ott_mix > 0.0:
            shaped = dsp.multiband_ott(
                shaped,
                sr,
                mix=ott_mix,
                amount=float(dsp_cfg.get("ott_amount", 0.65)),
            )
        loop_stereo = dsp.master_limit(
            shaped,
            drive=_auto_out("drive_curve", float(dsp_cfg.get("drive", 1.32)), 1.0, 6.0),
            peak=_auto_out("peak_curve", float(dsp_cfg.get("peak", 0.90)), 0.05, 1.0),
            sr=sr,
        )
        if is_loop and bars_range is None:
            loop_stereo = dsp.repair_loop_seam(loop_stereo, sr)

    bands = dsp.analyse_bands(loop_stereo, sr, out_dur, fps=60.0)
    section_markers = [
        {
            "name": str(section.get("name", f"Section {index + 1}")),
            "start": round(tb.bar_start(int(section.get("start_bar", 0))), 4),
            "end": round(tb.bar_start(int(section.get("end_bar", bars))), 4),
        }
        for index, section in enumerate(sections)
    ]
    fx_markers: dict[str, list[float]] = {}
    for key in ("impacts", "risers", "snare_rolls", "breath_bars", "final_kicks"):
        if key in fx_cfg:
            fx_markers[key] = [round(tb.bar_start(int(bar)), 4) for bar in fx_cfg[key]]
    timeline: dict[str, Any] = {
        "title": meta.get("title", "untitled"),
        "bpm": bpm,
        "bars": bars,
        "loop": is_loop,
        "loop_duration": round(out_dur, 4),
        "dry_preview": dry_preview,
        "sections": section_markers,
        "chords": [
            {
                "notes": segment["notes"],
                "root": segment["root"],
                "start": round(tb.bar_start(int(segment["start_bar"])), 4),
                "end": round(tb.bar_start(int(segment["end_bar"])), 4),
            }
            for segment in segments
        ],
        "fx": fx_markers,
        "events": event_markers(fx_cfg.get("events"), bar_dur, beat_sec, timebase=tb),
        "automation": {
            key: dsp_cfg[key]
            for key in sorted(dsp_cfg)
            if key.endswith("_curve") and dsp_cfg[key]
        },
        "generations": spec.get("generations", []),
        "kicks": kick_times_loop,
        "snares": getattr(ctx, "snare_times_loop", []),
        "hats": getattr(ctx, "hat_times_loop", []),
        "lead": lead_events,
        "bands": bands,
    }
    if free_tracks:
        timeline["tracks"] = track_events
    if not tb.constant:
        timeline["tempo"] = tb.markers()
    if bars_range is not None:
        timeline["bars_range"] = [req_start, req_end]
    return loop_stereo, timeline, stems


def _stage_free_tracks(ctx: SimpleNamespace) -> None:
    """Free `tracks` (any synth, own bus) for one repetition; each track has its own RNG."""
    tb = ctx.tb
    for track in ctx.free_tracks:
        name = str(track["name"])
        buf = ctx.track_bufs[name]
        synth = str(track.get("synth", "analog_lead"))
        params = dict(track.get("params") or {})
        gain = float(track.get("gain", 0.4))
        pan = float(np.clip(track.get("pan", 0.0), -1.0, 1.0))
        rng = track_rng(ctx.seed, name)
        bb_bank = None
        if synth == "breakbeat" and not ctx.dry_preview:
            banks = getattr(ctx, "breakbeat_banks", None)
            if banks is None:
                banks = {}
                ctx.breakbeat_banks = banks
            if name not in banks:
                banks[name] = breakbeat.prepare_breakbeat_bank(
                    params, ctx.sr, ctx.bpm, ctx.beats_per_bar, rng
                )
            bb_bank = banks[name]
        for n_idx, ev in enumerate(track.get("notes") or []):
            bar_i, beat_i, note, dur_b = ev[:4]
            vel = int(ev[4]) if len(ev) == 5 else 100
            bar_int = int(bar_i)
            if not (ctx.render_start_bar <= bar_int < ctx.render_end_bar):
                continue
            sec_gain = section_gain(ctx.sections, bar_int, name)
            if sec_gain <= 0.0:
                continue
            abs_beat = float(bar_i) * ctx.beats_per_bar + float(beat_i)
            t_rel = tb.note_time(float(bar_i), float(beat_i))
            dur_s = tb.span(abs_beat, ctx._sustained_dur_beats(abs_beat, float(dur_b)))
            if ctx.dry_preview:
                sig = _dry_preview_voice(dsp.midi_hz(float(note)), dur_s, ctx.sr, kind="saw")
            elif bb_bank is not None:
                sig = breakbeat.render_breakbeat_slice(bb_bank, int(round(note)), dur_s)
            else:
                sig = render_voice(synth, float(note), dur_s, ctx.sr, rng, params, velocity=vel, rr_index=n_idx)
            dsp.place_stereo(buf, sig, max(0.0, ctx.rep_off + t_rel), ctx.sr, gain=gain * sec_gain * (vel / 127.0), pan=pan)
            if ctx.rep == ctx.reps - 1 and ctx.req_start <= bar_int < ctx.req_end:
                ctx.track_events[name].append(
                    {"t": round(t_rel - tb.bar_start(ctx.req_start), 4), "note": int(note), "dur": round(dur_s, 4)}
                )


def _loop_times(ctx: SimpleNamespace, n: int) -> np.ndarray:
    """Loop-relative time (seconds) of every output sample, for bar-positioned automation."""
    t = np.arange(n) / ctx.sr + ctx.render_origin_sec
    return t % ctx.loop_dur if ctx.loop_dur > 0 else t


def _stage_free_tracks_dsp(ctx: SimpleNamespace) -> None:
    """Per-track insert DSP (`tracks[].fx`, private RNG) and `automation` (cutoff, gain, pan)."""
    t_loop: np.ndarray | None = None
    for track in ctx.free_tracks:
        name = str(track["name"])
        fx_cfg = track.get("fx") or {}
        if fx_cfg and not ctx.dry_preview:
            rng = track_rng(ctx.seed + 1, name)
            ctx.track_bufs[name] = _apply_instrument_dsp(ctx.track_bufs[name], fx_cfg, ctx.sr, ctx.bpm, rng)
        auto = track.get("automation") or {}
        if not auto:
            continue
        buf = ctx.track_bufs[name]
        if t_loop is None:
            t_loop = _loop_times(ctx, buf.shape[1])
        if "cutoff_hz" in auto and not ctx.dry_preview and np.any(buf):
            pts = [
                (rep * ctx.loop_dur - ctx.render_origin_sec + ctx.tb.note_time(float(bar), 0.0), float(hz))
                for rep in range(ctx.reps)
                for bar, hz in auto["cutoff_hz"]
            ]
            lpf = dsp.lowpass_fn(pts, order=2.0)
            buf = np.stack([dsp.stft_filter(buf[ch], ctx.sr, lpf) for ch in range(2)])
        if "gain" in auto:
            buf = buf * automation_values(auto["gain"], ctx.tb, t_loop, "gain")
        if "pan" in auto:
            ang = (automation_values(auto["pan"], ctx.tb, t_loop, "pan") + 1.0) * np.pi / 4.0
            buf = np.stack([buf[0] * np.cos(ang), buf[1] * np.sin(ang)]) * np.sqrt(2.0)
        ctx.track_bufs[name] = buf


def render_track_with_stems(
    spec: dict[str, Any],
    sr: int = dsp.SR_DEFAULT,
    *,
    dry_preview: bool = False,
    bars_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    """Render a parsed `*.track.json` specification into `(stereo_audio, timeline_dict, stems)`.

    Generator declarations inside event lists and automation curves are expanded first, so
    every downstream stage (validation, harmony QA, synthesis, MIDI export) sees the same
    explicit event form and the same deterministic result.
    """
    spec = expand_spec(spec)
    validate_track_spec(spec)
    spec = resolve_instrument_presets(spec)
    meta = spec["meta"]
    bpm = float(meta["bpm"])
    bars = int(meta["bars"])
    seed = int(meta.get("seed", 42))
    is_loop = bool(meta.get("loop", True))
    meta_swing = float(
        np.clip(_expect_number(meta.get("swing", 0.0), "meta.swing", minimum=0.0), 0.0, 0.45)
    )

    if bars_range is not None:
        req_start, req_end = int(bars_range[0]), int(bars_range[1])
        if req_start < 0 or req_end <= req_start or req_end > bars:
            raise ValueError(f"bars_range must satisfy 0 <= start < end <= {bars}, got {bars_range}")
        pre_roll_bars = 0 if dry_preview else 2
        render_start_bar = max(0, req_start - pre_roll_bars)
        render_end_bar = req_end
        reps = 1
    else:
        req_start, req_end = 0, bars
        render_start_bar, render_end_bar = 0, bars
        reps = 2 if (is_loop and not dry_preview) else 1

    beat_sec = 60.0 / bpm
    _, _, beats_per_bar = parse_time_signature(meta)
    bar_dur = beats_per_bar * beat_sec
    tb = Timebase(bpm, beats_per_bar, bars, parse_tempo_map(meta, bars))
    loop_dur = tb.total()
    n_loop = int(round(loop_dur * sr))
    render_dur = (
        (render_end_bar - render_start_bar) * bar_dur
        if tb.constant
        else tb.bar_start(render_end_bar) - tb.bar_start(render_start_bar)
    )
    n_render = int(round(render_dur * sr))
    n_total = n_loop * reps if bars_range is None else n_render
    render_origin_sec = tb.bar_start(render_start_bar)

    inst = spec.get("instruments", {})
    patterns = spec["patterns"]
    dsp_cfg = spec.get("dsp", {})
    sections = spec.get("sections", [])
    fx_cfg = spec.get("fx", {})

    segments = chord_segments(spec)

    drums = np.zeros((2, n_total), dtype=np.float64)
    bass = np.zeros((2, n_total), dtype=np.float64)
    pad = np.zeros((2, n_total), dtype=np.float64)
    arp = np.zeros((2, n_total), dtype=np.float64)
    lead = np.zeros((2, n_total), dtype=np.float64)
    fx = np.zeros((2, n_total), dtype=np.float64)
    fx_post = np.zeros((2, n_total), dtype=np.float64)  # fx.events with post_fade: true
    free_tracks = [t for t in (spec.get("tracks") or []) if isinstance(t, dict)]
    track_bufs = {str(t["name"]): np.zeros((2, n_total), dtype=np.float64) for t in free_tracks}
    track_events: dict[str, list[dict[str, float | int]]] = {str(t["name"]): [] for t in free_tracks}

    drums_cfg = inst.get("drums", {})
    drum_style = drums_cfg.get("style", "four_on_the_floor")
    drums_hum = drums_cfg.get("humanize")
    bass_cfg = inst.get("bass", {})
    bass_synth = bass_cfg.get("synth", "sub_bass")
    bass_gain = float(bass_cfg.get("gain", 0.65))
    bass_hum = bass_cfg.get("humanize")
    pad_cfg = inst.get("pad", {})
    pad_synth = pad_cfg.get("synth", "supersaw")
    pad_gain = float(pad_cfg.get("gain", 0.36))
    pad_skank = bool(pad_cfg.get("skank", False))
    arp_cfg = inst.get("arp", {})
    arp_enabled = bool(arp_cfg.get("enabled", True))
    arp_synth = arp_cfg.get("synth", "pluck")
    arp_gain = float(arp_cfg.get("gain", 0.22))
    arp_hum = arp_cfg.get("humanize")
    lead_cfg = inst.get("lead", {})
    lead_synth = lead_cfg.get("synth", "fm_lead")
    lead_gain = float(lead_cfg.get("gain", 0.42))
    lead_bright = float(lead_cfg.get("bright", 1.15))
    lead_hum = lead_cfg.get("humanize")

    bass_steps = patterns.get(
        "bass_pattern",
        [[i * 0.5, 12 if i % 4 == 3 else 0, 0.45, 1.0] for i in range(8)],
    )
    arp_steps = patterns.get("arp_pattern")
    arp_step_beats = float(patterns.get("arp_step_beats", 0.25))
    lead_notes = patterns.get("lead", [])
    rhythm_events = patterns.get("rhythm", [])
    cc64_events = sorted(
        (float(cb) * beats_per_bar + float(cbt), int(val))
        for cb, cbt, ctrl, val in patterns.get("cc", [])
        if int(ctrl) == 64
    )

    def _sustained_dur_beats(start_beat: float, dur_beats: float) -> float:
        end_beat = start_beat + dur_beats
        if not cc64_events:
            return dur_beats
        pedal_down = False
        for t_cc, val in cc64_events:
            if t_cc <= end_beat:
                pedal_down = val >= 64
            elif pedal_down and val < 64:
                return max(dur_beats, t_cc - start_beat)
        if pedal_down:
            return max(dur_beats, float(bars) * beats_per_bar - start_beat)
        return dur_beats

    sec_defaults = {
        "drums": drum_style,
        "bass": bass_synth,
        "pad": pad_synth,
        "arp": arp_synth,
        "lead": lead_synth,
        "bass_gain": 1.0,
        "arp_gain": 1.0 if arp_enabled else 0.0,
        "pad_gain": 1.0,
        "lead_bright": 1.0,
        "lead_gain": 1.0,
        "drum_swing": meta_swing,
    }

    kick_times_all: list[float] = []
    kick_times_loop: list[float] = []
    snare_times_all: list[float] = []
    lead_events: list[dict[str, float | int]] = []

    ctx = SimpleNamespace(**locals())
    for rep in range(reps):
        ctx.rep = rep
        rng = np.random.default_rng(seed)
        rep_off = rep * loop_dur - render_origin_sec
        prev_bass_freq: float | None = None
        prev_lead_freq: float | None = None
        ctx.rng, ctx.rep_off = rng, rep_off
        ctx.prev_bass_freq, ctx.prev_lead_freq = prev_bass_freq, prev_lead_freq
        _stage_drums(ctx)
        _stage_fx(ctx)
        _stage_harmony(ctx)
        _stage_lead(ctx)
        _stage_extra_tracks(ctx)
        _stage_free_tracks(ctx)
    _stage_bus_dsp(ctx)
    _stage_free_tracks_dsp(ctx)
    return _stage_mixdown(ctx)


def render_track_spec(
    spec: dict[str, Any],
    sr: int = dsp.SR_DEFAULT,
    *,
    dry_preview: bool = False,
    bars_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render a parsed `*.track.json` specification into `(stereo_audio, timeline_dict)`."""
    loop_stereo, timeline, _stems = render_track_with_stems(
        spec,
        sr=sr,
        dry_preview=dry_preview,
        bars_range=bars_range,
    )
    return loop_stereo, timeline


def build_av_score(
    timeline: dict[str, Any],
    wav_path: str | Path | None = None,
    *,
    env_fps: int = 60,
) -> dict[str, Any]:
    """Build a compact, engine-ready AV score JSON from a rendered timeline and optional WAV."""
    bpm = float(timeline.get("bpm", 120.0))
    bars = max(1, int(timeline.get("bars", 1)))
    duration = float(timeline.get("loop_duration", 0.0))
    bar_sec = round(duration / bars, 6) if duration > 0 else round(240.0 / max(1.0, bpm), 6)

    events: dict[str, Any] = {
        "kick": [[round(float(t), 4), 1.0] for t in timeline.get("kicks", [])],
        "snare": [[round(float(t), 4), 1.0] for t in timeline.get("snares", [])],
        "hat": [[round(float(t), 4), 1.0] for t in timeline.get("hats", [])],
        "lead": [
            [round(float(ev["t"]), 4), int(ev["note"]), round(float(ev["dur"]), 4)]
            for ev in timeline.get("lead", [])
        ],
        "fx": timeline.get("events", []),
    }
    if timeline.get("tracks"):
        events["tracks"] = {
            str(name): [
                [round(float(ev["t"]), 4), int(ev["note"]), round(float(ev["dur"]), 4)]
                for ev in rows
            ]
            for name, rows in timeline["tracks"].items()
        }

    score: dict[str, Any] = {
        "title": timeline.get("title", "untitled"),
        "bpm": bpm,
        "bar_sec": bar_sec,
        "bars": bars,
        "duration": duration,
        "sections": timeline.get("sections", []),
        "chords": timeline.get("chords", []),
        "events": events,
    }
    if wav_path is not None:
        from .av_timeline import extract_av_timeline

        av = extract_av_timeline(wav_path, fps=env_fps, bpm=bpm)
        score["env_fps"] = av["fps"]
        score["env"] = {
            k: [round(float(v), 3) for v in av[k]]
            for k in ("sub", "low", "mid", "high", "rms", "onset")
            if k in av
        }
    return score


def render_track_file(
    track_json: str | Path,
    out_dir: str | Path,
    make_ogg: bool = False,
    make_mp3: bool = False,
    *,
    dry_preview: bool = False,
    bars_range: tuple[int, int] | None = None,
    export_stems: bool = False,
    export_score: bool = False,
) -> dict[str, Any]:
    """Load `track_json`, render audio + timeline to `out_dir`, and return output paths."""
    src = Path(track_json)
    spec = json.loads(src.read_text(encoding="utf-8"))
    stem = src.name.replace(".track.json", "").replace(".json", "")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if bars_range is not None:
        bars_total = int(spec.get("meta", {}).get("bars", 0))
        if bars_total > 0 and bars_range[1] > bars_total:
            raise ValueError(f"bars_range end ({bars_range[1]}) exceeds meta.bars ({bars_total})")

    loop_stereo, timeline, stems = render_track_with_stems(
        spec,
        dry_preview=dry_preview,
        bars_range=bars_range,
    )
    suffix = ""
    if dry_preview:
        suffix += "_preview"
    if bars_range is not None:
        suffix += f"_bars{bars_range[0]}-{bars_range[1]}"

    wav_path = out / f"{stem}{suffix}.wav"
    mp3_path = out / f"{stem}{suffix}.mp3" if make_mp3 else None
    tl_path = out / f"{stem}{suffix}_timeline.json"

    dsp.export_audio(loop_stereo, dsp.SR_DEFAULT, str(wav_path), str(mp3_path) if mp3_path else None)
    tl_path.write_text(json.dumps(timeline, indent=2), encoding="utf-8")

    result: dict[str, Any] = {
        "wav": str(wav_path),
        "timeline": str(tl_path),
        "duration": timeline["loop_duration"],
    }
    if mp3_path:
        result["mp3"] = str(mp3_path)
    if export_stems:
        stems_dir = out / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        stem_paths: dict[str, str] = {}
        for stem_name, stem_audio in stems.items():
            if stem_name == "reverb" and not np.any(stem_audio):
                continue
            stem_wav = stems_dir / f"{stem_name}.wav"
            dsp.export_audio(stem_audio, dsp.SR_DEFAULT, str(stem_wav))
            stem_paths[stem_name] = str(stem_wav)
        result["stems"] = stem_paths
    if export_score:
        score_path = out / f"{stem}{suffix}_score.json"
        score_data = build_av_score(timeline, wav_path=wav_path)
        score_path.write_text(json.dumps(score_data, separators=(",", ":")), encoding="utf-8")
        result["score"] = str(score_path)
    if make_ogg:
        ogg_path = out / f"{stem}{suffix}.ogg"
        sox_bin = find_executable("sox")
        if sox_bin:
            subprocess.run([sox_bin, str(wav_path), "-C", "6", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            ffmpeg_bin = require_executable("ffmpeg", "encoding Ogg Vorbis output")
            subprocess.run([ffmpeg_bin, "-y", "-i", str(wav_path), "-ac", "2", "-c:a", "vorbis", "-strict", "-2", "-b:a", "192k", str(ogg_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result["ogg"] = str(ogg_path)
    return result
