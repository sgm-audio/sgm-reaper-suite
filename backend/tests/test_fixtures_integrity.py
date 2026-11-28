"""Integrity, determinism, and contract verification tests for Step 0 fixtures & schemas."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from jsonschema import Draft202012Validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_PATH = REPO_ROOT / "contracts" / "schemas.json"
CONSTITUTION_PATH = REPO_ROOT / "CONSTITUTION.md"
WAV_DIR = Path(__file__).resolve().parent / "fixtures" / "wav"

EXPECTED_FIXTURES: dict[str, dict[str, object]] = {
    "stereo_44k_clean.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "stereo_48k_clean.wav": {
        "sr": 48000,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "stereo_96k_clean.wav": {
        "sr": 96000,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "mono_44k.wav": {
        "sr": 44100,
        "channels": 1,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "quad_48k.wav": {
        "sr": 48000,
        "channels": 4,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "float32_overs.wav": {
        "sr": 48000,
        "channels": 2,
        "subtype": "FLOAT",
        "duration": 4.0,
    },
    "clipped_24bit.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
    "short_200ms.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 0.20,
    },
    "silence_3s.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 3.0,
    },
    "dc_offset.wav": {
        "sr": 44100,
        "channels": 2,
        "subtype": "PCM_24",
        "duration": 4.0,
    },
}

EXPECTED_CLIP_EVENTS: list[tuple[float, int]] = [
    (0.500, 0),
    (1.100, 1),
    (1.800, 0),
    (2.500, 1),
    (3.200, 0),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_flat_top_runs(
    channel_data: np.ndarray,
    threshold: float = 0.999,
    min_run: int = 3,
    flat_tol: float = 1e-5,
) -> list[tuple[int, int]]:
    """Return (start_sample, run_length) for flat-top runs >= threshold."""
    runs: list[tuple[int, int]] = []
    n = len(channel_data)
    i = 0
    while i < n:
        if abs(channel_data[i]) >= threshold:
            start = i
            ref = channel_data[i]
            while (
                i + 1 < n
                and abs(channel_data[i + 1]) >= threshold
                and abs(channel_data[i + 1] - ref) <= flat_tol
            ):
                i += 1
            length = i - start + 1
            if length >= min_run:
                runs.append((start, length))
        i += 1
    return runs


def test_contracts_schema_valid_draft_2020_12() -> None:
    assert CONTRACTS_PATH.exists(), f"Missing {CONTRACTS_PATH}"
    schema = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)

    defs = schema["$defs"]
    for name in ("JobRequest", "JobStatus", "HardClipEvent", "AuditReceipt", "MasterReceipt"):
        assert name in defs, f"Missing $defs.{name}"

    constitution_text = CONSTITUTION_PATH.read_text(encoding="utf-8")
    for def_name in ("JobRequest", "JobStatus", "HardClipEvent", "AuditReceipt", "MasterReceipt"):
        for field_name in defs[def_name]["properties"]:
            assert field_name in constitution_text, (
                f"Schema field {def_name}.{field_name} missing from CONSTITUTION.md"
            )


@pytest.mark.parametrize("filename,spec", list(EXPECTED_FIXTURES.items()))
def test_fixture_exists_format_and_finite(filename: str, spec: dict[str, object]) -> None:
    wav_path = WAV_DIR / filename
    assert wav_path.exists(), f"Fixture not generated: {wav_path}"

    info = sf.info(str(wav_path))
    expected_sr = int(spec["sr"])
    expected_ch = int(spec["channels"])
    expected_dur = float(spec["duration"])

    assert info.samplerate == expected_sr
    assert info.channels == expected_ch
    assert info.subtype == spec["subtype"]
    expected_frames = round(expected_sr * expected_dur)
    assert info.frames == expected_frames

    audio, sr = sf.read(str(wav_path), always_2d=True, dtype="float64")
    assert sr == expected_sr
    assert audio.shape == (expected_frames, expected_ch)
    assert np.all(np.isfinite(audio)), f"NaN or Inf found in {filename}"


def test_stereo_44k_clean_musical_lufs_and_noise_floor() -> None:
    audio, sr = sf.read(str(WAV_DIR / "stereo_44k_clean.wav"), always_2d=True, dtype="float64")
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(audio))
    assert abs(lufs - (-18.0)) <= 0.15, f"Expected -18.0 LUFS ±0.15, got {lufs:.3f}"

    peak_db = 20.0 * np.log10(float(np.max(np.abs(audio))))
    assert peak_db < -1.0, f"Expected clean headroom < -1 dBFS, got {peak_db:.2f}"
    assert abs(float(np.mean(audio))) < 1e-3

    # Verify quiet edges give p10 noise floor well below -40 dBFS
    win = int(round(0.050 * sr))
    hop = win // 2
    rms_vals = []
    for start in range(0, len(audio) - win + 1, hop):
        frame = audio[start : start + win]
        rms = float(np.sqrt(np.mean(frame**2)))
        rms_vals.append(20.0 * np.log10(max(rms, 1e-6)))
    p10_db = float(np.percentile(rms_vals, 10))
    assert p10_db < -50.0, f"Expected quiet p10 floor < -50 dBFS, got {p10_db:.2f}"


def test_float32_overs_peaks_plus3_without_flattop() -> None:
    audio, _ = sf.read(str(WAV_DIR / "float32_overs.wav"), always_2d=True, dtype="float64")
    peak_linear = float(np.max(np.abs(audio)))
    peak_dbfs = 20.0 * np.log10(peak_linear)
    assert abs(peak_dbfs - 3.0) <= 0.05, f"Expected +3.0 dBFS ±0.05, got {peak_dbfs:.3f}"
    assert int(np.sum(np.abs(audio) > 1.0)) > 0

    for ch in range(audio.shape[1]):
        runs = _find_flat_top_runs(audio[:, ch])
        assert runs == [], f"Unexpected flat-top clipping in float32_overs.wav ch {ch}: {runs}"


def test_clipped_24bit_five_exact_bursts() -> None:
    audio, sr = sf.read(str(WAV_DIR / "clipped_24bit.wav"), always_2d=True, dtype="float64")
    detected: list[tuple[float, int]] = []
    for ch in range(audio.shape[1]):
        for start_idx, _length in _find_flat_top_runs(audio[:, ch]):
            detected.append((start_idx / sr, ch))
    detected.sort(key=lambda item: item[0])

    assert len(detected) == 5, f"Expected 5 clip bursts, found {len(detected)}: {detected}"
    for (det_t, det_ch), (exp_t, exp_ch) in zip(detected, EXPECTED_CLIP_EVENTS, strict=True):
        assert det_ch == exp_ch
        assert abs(det_t - exp_t) <= 0.002, f"Timestamp drift: {det_t:.4f}s vs {exp_t:.4f}s"


def test_silence_3s_exact_zeros() -> None:
    audio, _ = sf.read(str(WAV_DIR / "silence_3s.wav"), always_2d=True, dtype="float64")
    assert np.all(audio == 0.0)


def test_dc_offset_plus_0_15() -> None:
    audio, _ = sf.read(str(WAV_DIR / "dc_offset.wav"), always_2d=True, dtype="float64")
    for ch in range(audio.shape[1]):
        dc = float(np.mean(audio[:, ch]))
        assert abs(dc - 0.15) < 0.002, f"Ch {ch} DC offset {dc:.5f} != 0.15"
    assert float(np.max(np.abs(audio))) < 0.95


def test_short_200ms_and_multichannel_non_silent() -> None:
    for fname in ("short_200ms.wav", "mono_44k.wav", "quad_48k.wav"):
        audio, _ = sf.read(str(WAV_DIR / fname), always_2d=True, dtype="float64")
        for ch in range(audio.shape[1]):
            assert float(np.max(np.abs(audio[:, ch]))) > 0.05


def test_generator_is_byte_deterministic(tmp_path: Path) -> None:
    from tests.fixtures.generate_fixtures import generate_all_fixtures

    generated = generate_all_fixtures(tmp_path)
    assert set(generated.keys()) == set(EXPECTED_FIXTURES.keys())
    for fname in EXPECTED_FIXTURES:
        assert _sha256(tmp_path / fname) == _sha256(WAV_DIR / fname), (
            f"Non-deterministic output for {fname}"
        )
