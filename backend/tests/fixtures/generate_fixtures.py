"""Deterministic real WAV edge-case fixture generator for sgm-reaper-suite (seed=42)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.io import wavfile

SEED = 42
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "wav"

CLIP_BURSTS_24BIT: list[dict[str, Any]] = [
    {"time_sec": 0.500, "duration_ms": 2.0, "channel": 0},
    {"time_sec": 1.100, "duration_ms": 2.0, "channel": 1},
    {"time_sec": 1.800, "duration_ms": 2.0, "channel": 0},
    {"time_sec": 2.500, "duration_ms": 2.0, "channel": 1},
    {"time_sec": 3.200, "duration_ms": 2.0, "channel": 0},
]

GROUND_TRUTH: dict[str, dict[str, Any]] = {
    "stereo_44k_clean.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "target_lufs": -18.0,
    },
    "stereo_48k_clean.wav": {
        "sr": 48000,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "target_lufs": -18.0,
    },
    "stereo_96k_clean.wav": {
        "sr": 96000,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "target_lufs": -18.0,
    },
    "mono_44k.wav": {
        "sr": 44100,
        "channels": 1,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "target_lufs": -18.0,
    },
    "quad_48k.wav": {
        "sr": 48000,
        "channels": 4,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "target_lufs": -18.0,
    },
    "float32_overs.wav": {
        "sr": 48000,
        "channels": 2,
        "subtype": "FLOAT",
        "duration_sec": 4.0,
        "peak_dbfs": 3.0,
    },
    "clipped_24bit.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "clip_events": CLIP_BURSTS_24BIT,
    },
    "short_200ms.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 0.20,
    },
    "silence_3s.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 3.0,
    },
    "dc_offset.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration_sec": 4.0,
        "dc_offset": 0.15,
    },
}


def _synthesize_musical_signal(
    sr: int,
    duration_sec: float,
    channels: int,
    rng: np.random.Generator,
    quiet_margin_sec: float = 0.40,
    noise_floor_db: float = -72.0,
) -> np.ndarray:
    """Synthesize a deterministic musical chord + drums signal with quiet room-tone margins."""
    n_samples = round(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / sr
    out = np.zeros((n_samples, channels), dtype=np.float64)

    # Active musical window leaving quiet room-tone margins at start and end
    active_start = quiet_margin_sec
    active_end = max(duration_sec - quiet_margin_sec, active_start + 0.05)
    fade_sec = min(0.08, (active_end - active_start) * 0.2)

    env = np.zeros(n_samples, dtype=np.float64)
    in_active = (t >= active_start) & (t <= active_end)
    env[in_active] = 1.0
    if fade_sec > 0.0:
        fade_in_mask = (t >= active_start) & (t < active_start + fade_sec)
        env[fade_in_mask] = 0.5 * (
            1.0 - np.cos(np.pi * (t[fade_in_mask] - active_start) / fade_sec)
        )
        fade_out_mask = (t > active_end - fade_sec) & (t <= active_end)
        env[fade_out_mask] = 0.5 * (
            1.0 + np.cos(np.pi * (t[fade_out_mask] - (active_end - fade_sec)) / fade_sec)
        )

    # Rich musical chord tones with slight per-channel detune/phase diversity
    base_freqs = [110.0, 164.81, 220.0, 261.63, 329.63, 392.00, 493.88]
    base_amps = [0.22, 0.18, 0.20, 0.16, 0.14, 0.12, 0.08]
    for ch in range(channels):
        chord = np.zeros(n_samples, dtype=np.float64)
        detune = 1.0 + 0.0012 * (ch - (channels - 1) / 2.0)
        for idx, (freq, amp) in enumerate(zip(base_freqs, base_amps, strict=True)):
            phase = 0.37 * ch + 0.71 * idx
            chord += amp * np.sin(2.0 * np.pi * (freq * detune) * t + phase)
        out[:, ch] += chord * env

    # Percussive drum hits (kick + snare) inside the active musical window
    beat_times = np.arange(active_start + 0.10, active_end - 0.15, 0.50)
    for beat_idx, beat_t in enumerate(beat_times):
        start_idx = round(beat_t * sr)
        kick_len = min(round(0.18 * sr), n_samples - start_idx)
        if kick_len > 0:
            tk = np.arange(kick_len, dtype=np.float64) / sr
            freq_sweep = 48.0 + 82.0 * np.exp(-tk / 0.025)
            phase_k = 2.0 * np.pi * np.cumsum(freq_sweep) / sr
            kick = 0.45 * np.sin(phase_k) * np.exp(-tk / 0.055)
            out[start_idx : start_idx + kick_len, :] += kick[:, np.newaxis]

        if beat_idx % 2 == 1:
            snare_len = min(round(0.12 * sr), n_samples - start_idx)
            if snare_len > 0:
                ts = np.arange(snare_len, dtype=np.float64) / sr
                snare_env = np.exp(-ts / 0.030)
                noise = rng.standard_normal((snare_len, channels))
                body = np.sin(2.0 * np.pi * 195.0 * ts)[:, np.newaxis]
                snare = (0.18 * noise + 0.20 * body) * snare_env[:, np.newaxis]
                out[start_idx : start_idx + snare_len, :] += snare

    # Add quiet room tone across full track so noise floor is realistic and well-defined
    room_amp = 10.0 ** (noise_floor_db / 20.0)
    out += rng.standard_normal((n_samples, channels)) * room_amp

    # Remove residual DC offset
    out -= np.mean(out, axis=0, keepdims=True)
    return out


def _calibrate_lufs(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    """Scale signal to exact target integrated BS.1770 LUFS."""
    meter = pyln.Meter(sr)
    data = audio[:, 0] if audio.shape[1] == 1 else audio
    current_lufs = float(meter.integrated_loudness(data))
    gain = 10.0 ** ((target_lufs - current_lufs) / 20.0)
    scaled = audio * gain
    peak = float(np.max(np.abs(scaled)))
    if peak >= 0.89:
        raise ValueError(f"Calibrated signal peak too high ({peak:.4f}); adjust synthesis headroom")
    return scaled


def _inject_flattop_clip_bursts(
    audio: np.ndarray, sr: int, bursts: list[dict[str, Any]]
) -> np.ndarray:
    """Inject sample-accurate flat-top hard-clip plateaus on designated channels."""
    clipped = audio.copy()
    n_samples = clipped.shape[0]
    ramp_len = 8

    for burst in bursts:
        start_idx = round(float(burst["time_sec"]) * sr)
        hold_len = max(3, round((float(burst["duration_ms"]) / 1000.0) * sr))
        ch = int(burst["channel"])

        end_hold = start_idx + hold_len
        if start_idx < ramp_len or end_hold + ramp_len + 440 >= n_samples:
            raise ValueError(f"Clip burst at {burst['time_sec']}s out of signal bounds")

        # Smooth cosine ramp into +1.0 plateau
        pre_val = clipped[start_idx - ramp_len, ch]
        ramp_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, ramp_len + 1) / (ramp_len + 1)))
        clipped[start_idx - ramp_len : start_idx, ch] = pre_val + (0.95 - pre_val) * ramp_in

        # Exact flat-top hard clip at +1.0
        clipped[start_idx:end_hold, ch] = 1.0

        # Smooth cosine ramp out from +1.0 plateau
        post_val = clipped[end_hold + ramp_len, ch]
        ramp_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(1, ramp_len + 1) / (ramp_len + 1)))
        clipped[end_hold : end_hold + ramp_len, ch] = post_val + (0.95 - post_val) * ramp_out

        # Small gentle negative recovery lobe to keep mean near zero without clipping
        rec_start = end_hold + ramp_len
        rec_len = 440
        rec_t = np.linspace(0.0, np.pi, rec_len)
        clipped[rec_start : rec_start + rec_len, ch] -= 0.18 * np.sin(rec_t)

    return np.clip(clipped, -1.0, 1.0)


def _write_wav(path: Path, audio: np.ndarray, sr: int, subtype: str) -> str:
    """Write WAV file deterministically and return its SHA-256 hex digest."""
    data = audio[:, 0] if audio.shape[1] == 1 else audio
    if subtype == "FLOAT":
        # Avoid libsndfile PEAK chunk wall-clock timestamp to keep IEEE float WAV byte-deterministic
        wavfile.write(str(path), sr, np.ascontiguousarray(data, dtype=np.float32))
    else:
        sf.write(str(path), data, sr, subtype=subtype, format="WAV")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_all_fixtures(output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, str]:
    """Generate all 10 deterministic WAV edge-case fixtures and return {filename: sha256}."""
    output_dir.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}

    # 1. stereo_44k_clean.wav
    rng = np.random.default_rng(SEED + 1)
    sig = _calibrate_lufs(_synthesize_musical_signal(44100, 4.0, 2, rng), 44100, -18.0)
    checksums["stereo_44k_clean.wav"] = _write_wav(
        output_dir / "stereo_44k_clean.wav", sig, 44100, "PCM_24"
    )

    # 2. stereo_48k_clean.wav
    rng = np.random.default_rng(SEED + 2)
    sig = _calibrate_lufs(_synthesize_musical_signal(48000, 4.0, 2, rng), 48000, -18.0)
    checksums["stereo_48k_clean.wav"] = _write_wav(
        output_dir / "stereo_48k_clean.wav", sig, 48000, "PCM_24"
    )

    # 3. stereo_96k_clean.wav
    rng = np.random.default_rng(SEED + 3)
    sig = _calibrate_lufs(_synthesize_musical_signal(96000, 4.0, 2, rng), 96000, -18.0)
    checksums["stereo_96k_clean.wav"] = _write_wav(
        output_dir / "stereo_96k_clean.wav", sig, 96000, "PCM_24"
    )

    # 4. mono_44k.wav
    rng = np.random.default_rng(SEED + 4)
    sig = _calibrate_lufs(_synthesize_musical_signal(44100, 4.0, 1, rng), 44100, -18.0)
    checksums["mono_44k.wav"] = _write_wav(output_dir / "mono_44k.wav", sig, 44100, "PCM_24")

    # 5. quad_48k.wav
    rng = np.random.default_rng(SEED + 5)
    sig = _calibrate_lufs(_synthesize_musical_signal(48000, 4.0, 4, rng), 48000, -18.0)
    checksums["quad_48k.wav"] = _write_wav(output_dir / "quad_48k.wav", sig, 48000, "PCM_24")

    # 6. float32_overs.wav (48 kHz, 2ch, IEEE float32 peaking at exact +3.0 dBFS without flat-top)
    rng = np.random.default_rng(SEED + 6)
    sr_f = 48000
    base = _synthesize_musical_signal(sr_f, 4.0, 2, rng)
    t_f = np.arange(base.shape[0], dtype=np.float64) / sr_f
    swell = np.exp(-0.5 * ((t_f - 2.0) / 0.18) ** 2) * np.sin(2.0 * np.pi * 437.5 * t_f)
    combined = 0.25 * base + np.column_stack([swell, swell * 0.92])
    target_peak_linear = 10.0 ** (3.0 / 20.0)
    combined = combined * (target_peak_linear / float(np.max(np.abs(combined))))
    checksums["float32_overs.wav"] = _write_wav(
        output_dir / "float32_overs.wav", combined.astype(np.float32), sr_f, "FLOAT"
    )

    # 7. clipped_24bit.wav (44.1 kHz, 2ch, 24-bit, 5 exact flat-top clipped bursts)
    rng = np.random.default_rng(SEED + 7)
    base_clip = _synthesize_musical_signal(44100, 4.0, 2, rng)
    base_clip = base_clip * (0.30 / float(np.max(np.abs(base_clip))))
    clipped = _inject_flattop_clip_bursts(base_clip, 44100, CLIP_BURSTS_24BIT)
    checksums["clipped_24bit.wav"] = _write_wav(
        output_dir / "clipped_24bit.wav", clipped, 44100, "PCM_24"
    )

    # 8. short_200ms.wav (44.1 kHz, 2ch, exact 0.20s)
    rng = np.random.default_rng(SEED + 8)
    n_short = round(44100 * 0.20)
    t_s = np.arange(n_short, dtype=np.float64) / 44100
    fade_s = np.minimum(1.0, np.minimum(t_s / 0.015, (0.20 - t_s) / 0.015))
    fade_s = np.clip(fade_s, 0.0, 1.0)
    left_s = 0.25 * (np.sin(2.0 * np.pi * 220.0 * t_s) + 0.5 * np.sin(2.0 * np.pi * 330.0 * t_s))
    right_s = 0.25 * (
        np.sin(2.0 * np.pi * 220.0 * t_s + 0.3) + 0.5 * np.sin(2.0 * np.pi * 440.0 * t_s)
    )
    short_sig = np.column_stack([left_s * fade_s, right_s * fade_s])
    short_sig += rng.standard_normal(short_sig.shape) * 1e-4
    checksums["short_200ms.wav"] = _write_wav(
        output_dir / "short_200ms.wav", short_sig, 44100, "PCM_24"
    )

    # 9. silence_3s.wav (44.1 kHz, 2ch, exact zeros)
    silence = np.zeros((round(44100 * 3.0), 2), dtype=np.float64)
    checksums["silence_3s.wav"] = _write_wav(
        output_dir / "silence_3s.wav", silence, 44100, "PCM_24"
    )

    # 10. dc_offset.wav (44.1 kHz, 2ch, +0.15 DC bias without clipping)
    rng = np.random.default_rng(SEED + 10)
    dc_base = _synthesize_musical_signal(44100, 4.0, 2, rng)
    dc_base = dc_base * (0.35 / float(np.max(np.abs(dc_base))))
    dc_base -= np.mean(dc_base, axis=0, keepdims=True)
    dc_sig = dc_base + 0.15
    checksums["dc_offset.wav"] = _write_wav(
        output_dir / "dc_offset.wav", dc_sig, 44100, "PCM_24"
    )

    return checksums


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Step 0 WAV fixtures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated WAV fixtures.",
    )
    args = parser.parse_args()
    checksums = generate_all_fixtures(args.output_dir)
    print(json.dumps(checksums, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
