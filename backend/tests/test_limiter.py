"""TDD test suite for TransparentLimiter (real WAV fixtures, zero mocks)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from sgm_luthier.limiter import TransparentLimiter

WAV_DIR = Path(__file__).resolve().parent / "fixtures" / "wav"


def _independent_true_peak_dbtp(audio: np.ndarray, db_floor: float = -120.0) -> float:
    """Independent 4x polyphase oversampled true-peak measurement."""
    arr = audio[:, np.newaxis] if audio.ndim == 1 else audio
    sample_peak = float(np.max(np.abs(arr)))
    if sample_peak == 0.0:
        return db_floor
    oversampled = resample_poly(arr, 4, 1, axis=0)
    peak = max(sample_peak, float(np.max(np.abs(oversampled))))
    return max(db_floor, 20.0 * math.log10(peak))


def _independent_lufs(audio: np.ndarray, sr: int) -> float:
    """Independent ITU-R BS.1770-4 integrated loudness measurement."""
    meter = pyln.Meter(sr)
    data = audio[:, 0] if (audio.ndim == 2 and audio.shape[1] == 1) else audio
    return float(meter.integrated_loudness(data))


def test_silence_3s_produces_finite_audio_no_crash() -> None:
    audio, sr = sf.read(str(WAV_DIR / "silence_3s.wav"), always_2d=True, dtype="float64")
    limiter = TransparentLimiter(sample_rate=sr, target_lufs=-14.0, true_peak_ceiling=-1.0)

    out = limiter.process(audio)

    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) == 0.0


def test_short_200ms_produces_finite_audio_no_value_error() -> None:
    audio, sr = sf.read(str(WAV_DIR / "short_200ms.wav"), always_2d=True, dtype="float64")
    limiter = TransparentLimiter(sample_rate=sr, target_lufs=-14.0, true_peak_ceiling=-1.0)

    out = limiter.process(audio)

    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))
    tp_db = _independent_true_peak_dbtp(out)
    assert tp_db <= -1.0, f"Expected true peak <= -1.0 dBTP, got {tp_db:.3f} dBTP"


@pytest.mark.parametrize(
    "target_lufs,ceiling_dbtp",
    [
        (-14.0, -1.0),
        (-11.0, -1.0),
        (-8.0, -0.5),
    ],
)
def test_stereo_44k_clean_hits_target_lufs_and_strict_true_peak_ceiling(
    target_lufs: float,
    ceiling_dbtp: float,
) -> None:
    audio, sr = sf.read(str(WAV_DIR / "stereo_44k_clean.wav"), always_2d=True, dtype="float64")
    limiter = TransparentLimiter(
        sample_rate=sr,
        target_lufs=target_lufs,
        true_peak_ceiling=ceiling_dbtp,
    )

    out = limiter.process(audio)

    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))

    measured_lufs = _independent_lufs(out, sr)
    assert abs(measured_lufs - target_lufs) <= 0.5, (
        f"Expected {target_lufs:.1f} ±0.5 LUFS, got {measured_lufs:.3f} LUFS"
    )

    measured_tp = _independent_true_peak_dbtp(out)
    assert measured_tp <= ceiling_dbtp, (
        f"True peak {measured_tp:.3f} dBTP exceeded ceiling {ceiling_dbtp:.2f} dBTP"
    )

    # Exact determinism across repeated invocations
    out_repeat = limiter.process(audio)
    np.testing.assert_allclose(out_repeat, out, rtol=0.0, atol=0.0)


def test_intersample_peak_signal_strictly_capped_at_negative_ceiling() -> None:
    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    # Quarter-sample-rate cosine shifted by pi/4 generates ~+3 dB inter-sample peaks
    tone = 0.85 * np.cos(2.0 * np.pi * (sr / 4.0) * t + np.pi / 4.0)
    env = np.zeros(n, dtype=np.float64)
    start_idx = int(0.2 * sr)
    end_idx = int(1.8 * sr)
    fade_len = int(0.02 * sr)
    env[start_idx:end_idx] = 1.0
    env[start_idx : start_idx + fade_len] = 0.5 * (
        1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len)
    )
    env[end_idx - fade_len : end_idx] = 0.5 * (
        1.0 + np.cos(np.pi * np.arange(fade_len) / fade_len)
    )
    sig = np.column_stack([tone * env, tone * env])

    ceiling = -2.0
    limiter = TransparentLimiter(
        sample_rate=sr,
        target_lufs=-6.0,
        true_peak_ceiling=ceiling,
    )
    out = limiter.process(sig)

    assert out.shape == sig.shape
    assert np.all(np.isfinite(out))
    measured_tp = _independent_true_peak_dbtp(out)
    assert measured_tp <= ceiling, (
        f"Inter-sample true peak {measured_tp:.3f} dBTP exceeded ceiling {ceiling:.2f} dBTP"
    )


def test_float32_overs_mono_and_96k_limiting() -> None:
    # float32_overs.wav (+3 dBFS overs at 48 kHz)
    overs, sr_overs = sf.read(str(WAV_DIR / "float32_overs.wav"), always_2d=True, dtype="float64")
    out_overs = TransparentLimiter(
        sample_rate=sr_overs, target_lufs=-14.0, true_peak_ceiling=-1.0
    ).process(overs)
    assert out_overs.shape == overs.shape
    assert np.all(np.isfinite(out_overs))
    assert _independent_true_peak_dbtp(out_overs) <= -1.0
    assert abs(_independent_lufs(out_overs, sr_overs) - (-14.0)) <= 0.5
    assert int(np.sum(np.abs(out_overs) > 1.0)) == 0

    # mono_44k.wav (both 1D and 2D (n, 1))
    mono_2d, sr_mono = sf.read(str(WAV_DIR / "mono_44k.wav"), always_2d=True, dtype="float64")
    mono_1d = mono_2d[:, 0]
    lim_mono = TransparentLimiter(sample_rate=sr_mono, target_lufs=-14.0, true_peak_ceiling=-1.0)
    out_mono_1d = lim_mono.process(mono_1d)
    out_mono_2d = lim_mono.process(mono_2d)
    assert out_mono_1d.shape == mono_1d.shape
    assert out_mono_2d.shape == mono_2d.shape
    assert _independent_true_peak_dbtp(out_mono_1d) <= -1.0
    assert _independent_true_peak_dbtp(out_mono_2d) <= -1.0
    assert abs(_independent_lufs(out_mono_2d, sr_mono) - (-14.0)) <= 0.5

    # stereo_96k_clean.wav
    s96, sr_96 = sf.read(str(WAV_DIR / "stereo_96k_clean.wav"), always_2d=True, dtype="float64")
    out_96 = TransparentLimiter(
        sample_rate=sr_96, target_lufs=-14.0, true_peak_ceiling=-1.0
    ).process(s96)
    assert out_96.shape == s96.shape
    assert _independent_true_peak_dbtp(out_96) <= -1.0
    assert abs(_independent_lufs(out_96, sr_96) - (-14.0)) <= 0.5


def test_multiband_limiter_enforces_lufs_and_ceiling_and_handles_edge_cases() -> None:
    audio, sr = sf.read(str(WAV_DIR / "stereo_44k_clean.wav"), always_2d=True, dtype="float64")
    limiter = TransparentLimiter(sample_rate=sr, target_lufs=-14.0, true_peak_ceiling=-1.0)

    out = limiter.process_with_multiband(audio, bands=3)
    assert out.shape == audio.shape
    assert np.all(np.isfinite(out))
    assert _independent_true_peak_dbtp(out) <= -1.0
    assert abs(_independent_lufs(out, sr) - (-14.0)) <= 0.5

    # Edge cases: silence and 200ms short audio
    silence, sr_sil = sf.read(str(WAV_DIR / "silence_3s.wav"), always_2d=True, dtype="float64")
    out_sil = TransparentLimiter(sample_rate=sr_sil).process_with_multiband(silence, bands=3)
    assert out_sil.shape == silence.shape
    assert np.all(np.isfinite(out_sil))
    assert float(np.max(np.abs(out_sil))) == 0.0

    short, sr_sh = sf.read(str(WAV_DIR / "short_200ms.wav"), always_2d=True, dtype="float64")
    out_sh = TransparentLimiter(
        sample_rate=sr_sh, target_lufs=-14.0, true_peak_ceiling=-1.0
    ).process_with_multiband(short, bands=3)
    assert out_sh.shape == short.shape
    assert np.all(np.isfinite(out_sh))
    assert _independent_true_peak_dbtp(out_sh) <= -1.0

    # Exercise 2-band, 4-band, and 5-band crossover paths
    for n_bands in (2, 4, 5):
        out_b = limiter.process_with_multiband(short, bands=n_bands)
        assert out_b.shape == short.shape
        assert np.all(np.isfinite(out_b))
        assert _independent_true_peak_dbtp(out_b) <= -1.0


def test_limiter_validation_empty_nonfinite_and_direct_ceiling_trim() -> None:
    with pytest.raises(ValueError, match="sample_rate"):
        TransparentLimiter(sample_rate=0)
    with pytest.raises(ValueError, match="true_peak_ceiling"):
        TransparentLimiter(sample_rate=44100, true_peak_ceiling=0.5)

    limiter = TransparentLimiter(sample_rate=44100, target_lufs=-14.0, true_peak_ceiling=-1.5)

    # Empty array
    empty = np.zeros((0, 2), dtype=np.float64)
    assert limiter.process(empty).shape == (0, 2)

    # Very short (32-sample) audio with NaN/Inf and hot overs > +3 dBTP
    tiny = np.full((32, 2), 1.5, dtype=np.float64)
    tiny[5, 0] = float("nan")
    tiny[6, 1] = float("inf")
    out_tiny = limiter.process(tiny)
    assert out_tiny.shape == tiny.shape
    assert np.all(np.isfinite(out_tiny))
    assert _independent_true_peak_dbtp(out_tiny) <= -1.5

    # Multiband on tiny (<64 sample) array exercises sosfilt fallback
    out_tiny_mb = limiter.process_with_multiband(np.ones((32, 2), dtype=np.float64) * 0.5, bands=2)
    assert out_tiny_mb.shape == (32, 2)
    assert np.all(np.isfinite(out_tiny_mb))
    assert _independent_true_peak_dbtp(out_tiny_mb) <= -1.5

