"""TDD test suite for the SGM Luthier audio QC auditor (real WAV fixtures, zero mocks)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import pytest
import soundfile as sf
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from sgm_luthier.auditor import AudioAuditor, audit_file
from sgm_luthier.schemas import (
    AuditReceipt,
    HardClipEvent,
    JobRequest,
    JobStatus,
    MasterReceipt,
    validate_against_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_PATH = REPO_ROOT / "contracts" / "schemas.json"
WAV_DIR = Path(__file__).resolve().parent / "fixtures" / "wav"

ALL_FIXTURES: tuple[str, ...] = (
    "stereo_44k_clean.wav",
    "stereo_48k_clean.wav",
    "stereo_96k_clean.wav",
    "mono_44k.wav",
    "quad_48k.wav",
    "float32_overs.wav",
    "clipped_24bit.wav",
    "short_200ms.wav",
    "silence_3s.wav",
    "dc_offset.wav",
)

EXPECTED_CLIP_EVENTS: tuple[tuple[float, int], ...] = (
    (0.500, 0),
    (1.100, 1),
    (1.800, 0),
    (2.500, 1),
    (3.200, 0),
)


def _load_audit_receipt_validator() -> Draft202012Validator:
    root = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    subschema: dict[str, Any] = {
        "$schema": root["$schema"],
        "$defs": root["$defs"],
        "$ref": "#/$defs/AuditReceipt",
    }
    return Draft202012Validator(subschema)


def _load_root_validator() -> Draft202012Validator:
    root = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(root)


@pytest.mark.parametrize("filename", ALL_FIXTURES)
def test_all_ten_fixtures_conform_to_schema_and_are_deterministic(filename: str) -> None:
    wav_path = WAV_DIR / filename
    assert wav_path.exists(), f"Missing fixture: {wav_path}"

    receipt = audit_file(wav_path)
    assert isinstance(receipt, AuditReceipt)
    assert receipt.schema_version == "1.0.0"

    payload = receipt.model_dump(mode="json")
    # Must serialize cleanly without NaN or Inf
    serialized = json.dumps(payload, allow_nan=False)
    assert isinstance(serialized, str) and len(serialized) > 0

    # Strict validation against contracts/schemas.json
    _load_audit_receipt_validator().validate(payload)
    _load_root_validator().validate(payload)
    validate_against_contract(payload, "AuditReceipt")

    # Logical invariants
    assert receipt.acceptable == (len(receipt.rejection_reasons) == 0)
    assert math.isfinite(receipt.true_peak_dbtp)
    assert math.isfinite(receipt.sample_peak_dbfs)
    assert math.isfinite(receipt.dc_offset)
    assert math.isfinite(receipt.noise_floor_p10_db)
    assert receipt.true_peak_dbtp >= receipt.sample_peak_dbfs - 1e-6
    assert receipt.float_overs_count >= 0

    if receipt.lufs_i is not None:
        assert math.isfinite(receipt.lufs_i)
    if receipt.lufs_s_max is not None:
        assert math.isfinite(receipt.lufs_s_max)

    # Exact determinism across repeated invocations
    receipt_repeat = audit_file(wav_path)
    assert receipt_repeat == receipt


def test_stereo_44k_clean_acceptable_lufs_and_noise_floor() -> None:
    receipt = audit_file(WAV_DIR / "stereo_44k_clean.wav")

    assert receipt.acceptable is True
    assert receipt.rejection_reasons == []
    assert receipt.lufs_i is not None
    assert abs(receipt.lufs_i - (-18.0)) <= 0.3, f"Expected -18.0 ±0.3 LU, got {receipt.lufs_i}"
    assert receipt.lufs_s_max is not None
    assert receipt.lufs_s_max >= receipt.lufs_i - 1.5
    assert receipt.noise_floor_p10_db < -40.0, (
        f"Expected noise_floor_p10_db < -40 dB, got {receipt.noise_floor_p10_db}"
    )
    assert receipt.float_overs_count == 0
    assert receipt.hard_clip_events == []
    assert abs(receipt.dc_offset) < 0.01


@pytest.mark.parametrize("filename", ("stereo_48k_clean.wav", "stereo_96k_clean.wav"))
def test_stereo_48k_and_96k_clean_acceptable(filename: str) -> None:
    receipt = audit_file(WAV_DIR / filename)

    assert receipt.acceptable is True
    assert receipt.rejection_reasons == []
    assert receipt.lufs_i is not None
    assert abs(receipt.lufs_i - (-18.0)) <= 0.3
    assert receipt.lufs_s_max is not None
    assert receipt.noise_floor_p10_db < -40.0
    assert receipt.float_overs_count == 0
    assert receipt.hard_clip_events == []


@pytest.mark.parametrize("filename", ("mono_44k.wav", "quad_48k.wav"))
def test_mono_and_quad_handled_cleanly_without_shape_errors(filename: str) -> None:
    receipt = audit_file(WAV_DIR / filename)

    assert receipt.acceptable is True
    assert receipt.rejection_reasons == []
    assert receipt.lufs_i is not None
    assert abs(receipt.lufs_i - (-18.0)) <= 0.3
    assert receipt.lufs_s_max is not None
    assert receipt.noise_floor_p10_db < -40.0
    assert receipt.float_overs_count == 0
    assert receipt.hard_clip_events == []


def test_clipped_24bit_detects_all_five_bursts_within_5ms() -> None:
    receipt = audit_file(WAV_DIR / "clipped_24bit.wav")

    assert receipt.acceptable is False
    assert receipt.float_overs_count == 0
    assert len(receipt.hard_clip_events) == 5, (
        f"Expected 5 hard-clip events, got {receipt.hard_clip_events}"
    )

    events_sorted = sorted(receipt.hard_clip_events, key=lambda ev: ev.time_sec)
    for event, (expected_t, expected_ch) in zip(events_sorted, EXPECTED_CLIP_EVENTS, strict=True):
        assert event.channel == expected_ch
        assert abs(event.time_sec - expected_t) <= 0.005, (
            f"Clip event timestamp drift: {event.time_sec:.4f}s vs {expected_t:.4f}s"
        )
        assert 1.0 <= event.duration_ms <= 4.0

    assert any("clip" in reason.lower() for reason in receipt.rejection_reasons)


def test_float32_overs_distinguished_from_flat_top_clipping() -> None:
    receipt = audit_file(WAV_DIR / "float32_overs.wav")

    assert receipt.float_overs_count > 0
    assert receipt.hard_clip_events == []
    assert abs(receipt.sample_peak_dbfs - 3.0) <= 0.1
    assert receipt.true_peak_dbtp >= receipt.sample_peak_dbfs - 1e-6
    assert receipt.acceptable is False
    assert any(
        "over" in reason.lower() or "peak" in reason.lower()
        for reason in receipt.rejection_reasons
    )


def test_dc_offset_detected_and_rejected() -> None:
    receipt = audit_file(WAV_DIR / "dc_offset.wav")

    assert abs(receipt.dc_offset - 0.15) < 0.01, (
        f"Expected DC offset ~0.15, got {receipt.dc_offset}"
    )
    assert receipt.acceptable is False
    assert receipt.hard_clip_events == []
    assert any("dc" in reason.lower() for reason in receipt.rejection_reasons)


def test_short_200ms_guarded_no_crash_and_rejected() -> None:
    receipt = audit_file(WAV_DIR / "short_200ms.wav")

    assert receipt.lufs_i is None
    assert receipt.lufs_s_max is None
    assert receipt.acceptable is False
    assert len(receipt.rejection_reasons) >= 1
    assert any(
        "short" in reason.lower() or "0.4" in reason for reason in receipt.rejection_reasons
    )


def test_silence_3s_guarded_no_crash_and_rejected() -> None:
    receipt = audit_file(WAV_DIR / "silence_3s.wav")

    assert receipt.lufs_i is None
    assert receipt.lufs_s_max is None
    assert receipt.true_peak_dbtp == -120.0
    assert receipt.sample_peak_dbfs == -120.0
    assert receipt.noise_floor_p10_db == -120.0
    assert receipt.dc_offset == 0.0
    assert receipt.float_overs_count == 0
    assert receipt.hard_clip_events == []
    assert receipt.acceptable is False
    assert any("silen" in reason.lower() for reason in receipt.rejection_reasons)


def test_true_peak_4x_oversampling_detects_intersample_peak(tmp_path: Path) -> None:
    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    # Quarter-sample-rate cosine shifted by pi/4: samples hit +/-0.7071*amp, true peak is amp
    amp = 0.90
    tone = amp * np.cos(2.0 * np.pi * (sr / 4.0) * t + np.pi / 4.0)
    # Apply smooth 20 ms cosine fades to avoid rectangular step-edge Gibbs ringing
    env = np.zeros(n, dtype=np.float64)
    start_idx = int(0.3 * sr)
    end_idx = int(1.7 * sr)
    fade_len = int(0.02 * sr)
    env[start_idx:end_idx] = 1.0
    fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_len) / fade_len))
    fade_out = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_len) / fade_len))
    env[start_idx : start_idx + fade_len] = fade_in
    env[end_idx - fade_len : end_idx] = fade_out
    sig = np.column_stack([tone * env, tone * env])
    wav_path = tmp_path / "intersample_peak.wav"
    sf.write(str(wav_path), sig, sr, subtype="PCM_24")

    receipt = audit_file(wav_path)
    expected_sample_peak_db = 20.0 * math.log10(amp / math.sqrt(2.0))
    expected_true_peak_db = 20.0 * math.log10(amp)

    assert abs(receipt.sample_peak_dbfs - expected_sample_peak_db) < 0.05
    assert receipt.true_peak_dbtp > receipt.sample_peak_dbfs + 2.5
    assert abs(receipt.true_peak_dbtp - expected_true_peak_db) < 0.25


def test_normal_minus14_lufs_passes_while_noisy_recording_rejected(tmp_path: Path) -> None:
    sr = 44100
    rng = np.random.default_rng(101)
    n = sr * 4
    t = np.arange(n, dtype=np.float64) / sr

    # Clean -14 LUFS musical signal with quiet room-tone margins
    env = np.where((t >= 0.4) & (t <= 3.6), 1.0, 0.0)
    chord = (
        0.30 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.22 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.16 * np.sin(2.0 * np.pi * 440.0 * t)
    )
    clean = np.column_stack([chord * env, chord * env])
    clean += rng.standard_normal(clean.shape) * (10.0 ** (-70.0 / 20.0))
    clean -= np.mean(clean, axis=0, keepdims=True)
    meter = pyln.Meter(sr)
    cur_lufs = float(meter.integrated_loudness(clean))
    clean = clean * (10.0 ** ((-14.0 - cur_lufs) / 20.0))

    clean_path = tmp_path / "clean_minus14.wav"
    sf.write(str(clean_path), clean, sr, subtype="PCM_24")

    clean_receipt = audit_file(clean_path)
    assert clean_receipt.acceptable is True
    assert clean_receipt.lufs_i is not None
    assert abs(clean_receipt.lufs_i - (-14.0)) <= 0.3
    assert clean_receipt.noise_floor_p10_db < -40.0

    # Noisy recording with -28 dBFS broadband hiss floor
    noisy = clean * 0.5 + rng.standard_normal(clean.shape) * (10.0 ** (-28.0 / 20.0))
    noisy = np.clip(noisy, -0.95, 0.95)
    noisy -= np.mean(noisy, axis=0, keepdims=True)
    noisy_path = tmp_path / "noisy_hiss.wav"
    sf.write(str(noisy_path), noisy, sr, subtype="PCM_24")

    noisy_receipt = audit_file(noisy_path)
    assert noisy_receipt.noise_floor_p10_db > -40.0
    assert noisy_receipt.acceptable is False
    assert any("noise" in reason.lower() for reason in noisy_receipt.rejection_reasons)


def test_negative_polarity_hard_clip_and_edge_inputs(tmp_path: Path) -> None:
    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    sig = np.zeros((n, 1), dtype=np.float64)
    active = slice(int(0.3 * sr), int(1.7 * sr))
    sig[active, 0] = 0.2 * np.sin(2.0 * np.pi * 220.0 * t[active])
    # Inject a 2 ms negative flat-top clip at t = 1.000s
    start_idx = sr
    sig[start_idx : start_idx + 88, 0] = -1.0
    neg_path = tmp_path / "neg_clip.wav"
    sf.write(str(neg_path), sig, sr, subtype="PCM_24")

    receipt = audit_file(neg_path)
    assert receipt.acceptable is False
    assert len(receipt.hard_clip_events) == 1
    assert receipt.hard_clip_events[0].channel == 0
    assert abs(receipt.hard_clip_events[0].time_sec - 1.0) <= 0.002

    # Empty (0-frame) WAV file
    empty_path = tmp_path / "empty.wav"
    sf.write(str(empty_path), np.zeros((0, 2), dtype=np.float64), sr, subtype="PCM_24")
    empty_receipt = audit_file(empty_path)
    assert empty_receipt.acceptable is False
    assert empty_receipt.lufs_i is None
    assert empty_receipt.lufs_s_max is None
    assert empty_receipt.true_peak_dbtp == -120.0
    assert any("empty" in r.lower() or "zero" in r.lower() for r in empty_receipt.rejection_reasons)

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        audit_file(tmp_path / "does_not_exist.wav")


def test_auditor_class_and_strict_schema_models() -> None:
    auditor = AudioAuditor()
    receipt = auditor.audit(WAV_DIR / "stereo_44k_clean.wav")
    assert receipt == audit_file(WAV_DIR / "stereo_44k_clean.wav")

    # Strict Pydantic v2 validation: extra fields forbidden
    with pytest.raises(ValidationError):
        AuditReceipt(
            schema_version="1.0.0",
            lufs_i=-18.0,
            lufs_s_max=-16.0,
            true_peak_dbtp=-3.0,
            sample_peak_dbfs=-3.1,
            dc_offset=0.0,
            noise_floor_p10_db=-70.0,
            float_overs_count=0,
            hard_clip_events=[],
            acceptable=True,
            rejection_reasons=[],
            unexpected_field=123,  # type: ignore[call-arg]
        )

    # NaN / Inf forbidden
    with pytest.raises(ValidationError):
        AuditReceipt(
            schema_version="1.0.0",
            lufs_i=float("nan"),
            lufs_s_max=-16.0,
            true_peak_dbtp=-3.0,
            sample_peak_dbfs=-3.1,
            dc_offset=0.0,
            noise_floor_p10_db=-70.0,
            float_overs_count=0,
            hard_clip_events=[],
            acceptable=True,
            rejection_reasons=[],
        )

    # acceptable must match emptiness of rejection_reasons
    with pytest.raises(ValidationError):
        AuditReceipt(
            schema_version="1.0.0",
            lufs_i=-18.0,
            lufs_s_max=-16.0,
            true_peak_dbtp=-3.0,
            sample_peak_dbfs=-3.1,
            dc_offset=0.0,
            noise_floor_p10_db=-70.0,
            float_overs_count=0,
            hard_clip_events=[],
            acceptable=True,
            rejection_reasons=["Should fail invariant"],
        )

    # Verify other contract models instantiate & validate cleanly against schemas.json
    req = JobRequest(
        job_id="job-001",
        op="audit",
        input_wav="input.wav",
        output_dir="/tmp/out",
        profile=None,
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    )
    validate_against_contract(req.model_dump(mode="json"), "JobRequest")

    status = JobStatus(
        job_id="job-001",
        state="done",
        progress_pct=100.0,
        stage="completed",
        pid=1234,
        heartbeat_ts=1700000000.0,
        outputs={"audit_receipt": "audit.json"},
        error=None,
    )
    validate_against_contract(status.model_dump(mode="json"), "JobStatus")

    clip_ev = HardClipEvent(time_sec=0.5, duration_ms=2.0, channel=0)
    validate_against_contract(clip_ev.model_dump(mode="json"), "HardClipEvent")

    master = MasterReceipt(
        schema_version="1.0.0",
        profile="streaming_clean",
        input_metrics=receipt,
        output_metrics=receipt,
        stems_metrics={"drums": receipt},
        output_wav="out.wav",
        sample_count_match=True,
        sample_rate=44100,
    )
    validate_against_contract(master.model_dump(mode="json"), "MasterReceipt")


def test_non_editable_wheel_bundles_contract_schema(tmp_path: Path) -> None:
    """DRIFT-07: Non-editable wheels must resolve contracts/schemas.json via package data."""
    import shutil
    import subprocess
    import sys

    uv_bin = shutil.which("uv")
    assert uv_bin is not None, "uv must be available to build and verify non-editable wheels"

    wheel_site = tmp_path / "wheel_site"
    backend_dir = REPO_ROOT / "backend"

    install = subprocess.run(
        [
            uv_bin,
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(wheel_site),
            str(backend_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert install.returncode == 0, f"Wheel install failed:\n{install.stdout}\n{install.stderr}"

    probe_code = """
import json
import sys
from pathlib import Path

wheel_site = Path(sys.argv[1]).resolve()
repo_backend = Path(sys.argv[2]).resolve()
expected_schema = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))

def _is_repo_path(entry: str) -> bool:
    if not entry:
        return True
    try:
        return Path(entry).resolve().is_relative_to(repo_backend)
    except OSError:
        return False

sys.path[:] = [str(wheel_site), *[p for p in sys.path if not _is_repo_path(p)]]

import sgm_luthier.schemas as schemas

mod_path = Path(schemas.__file__).resolve()
assert mod_path.is_relative_to(wheel_site), f"Expected wheel module, got {mod_path}"
assert not schemas.CONTRACTS_SCHEMA_PATH.exists(), (
    f"Expected repo-relative path absent in wheel site: {schemas.CONTRACTS_SCHEMA_PATH}"
)

loaded = schemas._load_contracts_schema()
assert loaded == expected_schema, "Bundled wheel schema diverged from contracts/schemas.json"

payload = {
    "schema_version": "1.0.0",
    "lufs_i": -18.0,
    "lufs_s_max": -16.0,
    "true_peak_dbtp": -3.0,
    "sample_peak_dbfs": -3.1,
    "dc_offset": 0.0,
    "noise_floor_p10_db": -70.0,
    "float_overs_count": 0,
    "hard_clip_events": [],
    "acceptable": True,
    "rejection_reasons": [],
}
schemas.validate_against_contract(payload, "AuditReceipt")
print("WHEEL_CONTRACT_OK")
"""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            probe_code,
            str(wheel_site),
            str(backend_dir),
            str(CONTRACTS_PATH),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, (
        f"Non-editable wheel schema validation failed (rc={probe.returncode}):\n"
        f"STDOUT:\n{probe.stdout}\nSTDERR:\n{probe.stderr}"
    )
    assert "WHEEL_CONTRACT_OK" in probe.stdout

