"""TDD test suite for stem splitter, analyzer, rebalancer, profiles, and StemMaster."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from jsonschema import Draft202012Validator

from sgm_luthier.analyzer import StemAnalyzer
from sgm_luthier.profiles import TargetProfile, get_profile, list_profiles
from sgm_luthier.rebalancer import RebalanceConfig, StemRebalancer
from sgm_luthier.schemas import MasterReceipt, validate_against_contract
from sgm_luthier.splitter import (
    DEMUCS_SAMPLE_RATE,
    STEM_NAMES,
    StemSplitter,
    atomic_write_wav,
    select_device,
)
from sgm_luthier.stem_master import StemMaster

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_PATH = REPO_ROOT / "contracts" / "schemas.json"
WAV_DIR = Path(__file__).resolve().parent / "fixtures" / "wav"


def _load_master_receipt_validator() -> tuple[Draft202012Validator, set[str]]:
    root = json.loads(CONTRACTS_PATH.read_text(encoding="utf-8"))
    subschema: dict[str, Any] = {
        "$schema": root["$schema"],
        "$defs": root["$defs"],
        "$ref": "#/$defs/MasterReceipt",
    }
    expected_keys = set(root["$defs"]["MasterReceipt"]["properties"].keys())
    return Draft202012Validator(subschema), expected_keys


def test_profiles_registry_and_atomic_json_roundtrip(tmp_path: Path) -> None:
    names = list_profiles()
    assert "Modern_Metal" in names
    assert "Cinematic_Pop" in names
    assert "Streaming_Clean" in names

    metal = get_profile("Modern_Metal")
    assert metal.name == "Modern_Metal"
    assert metal.get_stem_target("drums").lufs_integrated == metal.drums.lufs_integrated

    out_json = tmp_path / "metal_profile.json"
    metal.to_json(out_json)
    reloaded = TargetProfile.from_json(out_json)
    assert reloaded == metal

    with pytest.raises(ValueError):
        get_profile("DoesNotExist")

    with pytest.raises(ValueError):
        metal.get_stem_target("invalid_stem")


def test_analyzer_and_rebalancer_handle_clean_silence_and_short_audio() -> None:
    clean, sr = sf.read(str(WAV_DIR / "stereo_44k_clean.wav"), always_2d=True, dtype="float64")
    silence, sr_sil = sf.read(str(WAV_DIR / "silence_3s.wav"), always_2d=True, dtype="float64")
    short, sr_sh = sf.read(str(WAV_DIR / "short_200ms.wav"), always_2d=True, dtype="float64")

    analyzer = StemAnalyzer(sample_rate=sr)
    a_clean = analyzer.analyze_stem(clean, "drums")
    assert a_clean.lufs_integrated is not None
    assert abs(a_clean.lufs_integrated - (-18.0)) <= 0.3
    assert a_clean.spectral_centroid > 0.0
    assert a_clean.spectral_rolloff > 0.0
    assert a_clean.spectral_bandwidth >= 0.0
    assert a_clean.dynamic_range >= 0.0
    assert a_clean.crest_factor > 0.0

    deltas = analyzer.compare_to_target(a_clean, target_lufs=-14.0, target_centroid=2000.0)
    assert np.isfinite(deltas["lufs_delta"])
    assert np.isfinite(deltas["centroid_delta"])

    a_sil = StemAnalyzer(sample_rate=sr_sil).analyze_stem(silence, "vocals")
    assert a_sil.lufs_integrated is None
    assert a_sil.lufs_short_term is None
    assert a_sil.lufs_momentary is None
    assert a_sil.spectral_centroid == 0.0
    assert a_sil.rms_energy == 0.0
    assert a_sil.peak_level == 0.0

    a_short = StemAnalyzer(sample_rate=sr_sh).analyze_stem(short, "other")
    assert a_short.lufs_integrated is None
    assert a_short.peak_level > 0.0
    assert np.isfinite(a_short.spectral_centroid)

    profile = get_profile("Streaming_Clean")
    rebalancer = StemRebalancer(sample_rate=sr, config=RebalanceConfig())
    rebalanced_clean = rebalancer.rebalance_stem(clean, a_clean, profile.drums, balance_gain_db=0.0)
    assert rebalanced_clean.shape == clean.shape
    assert np.all(np.isfinite(rebalanced_clean))

    rebalanced_sil = rebalancer.rebalance_stem(silence, a_sil, profile.vocals, balance_gain_db=2.0)
    assert rebalanced_sil.shape == silence.shape
    assert np.all(np.isfinite(rebalanced_sil))
    assert float(np.max(np.abs(rebalanced_sil))) == 0.0


def test_splitter_silence_produces_silent_stems_with_zero_nan(tmp_path: Path) -> None:
    wav_path = WAV_DIR / "silence_3s.wav"
    in_info = sf.info(str(wav_path))

    splitter = StemSplitter(separator="band_split_test")
    result = splitter.separate_file(wav_path, output_dir=tmp_path / "stems")

    assert result.sample_rate == in_info.samplerate
    assert set(result.stems.keys()) == set(STEM_NAMES)
    for name, stem in result.stems.items():
        assert len(stem) == in_info.frames, f"Stem {name} length mismatch"
        assert np.all(np.isfinite(stem)), f"Non-finite values in silent stem {name}"
        assert float(np.max(np.abs(stem))) == 0.0

        out_wav = result.stem_paths[name]
        assert out_wav.exists()
        out_info = sf.info(str(out_wav))
        assert out_info.samplerate == in_info.samplerate
        assert out_info.frames == in_info.frames


@pytest.mark.parametrize(
    "fixture_name",
    ["stereo_44k_clean.wav", "stereo_48k_clean.wav", "stereo_96k_clean.wav"],
)
def test_splitter_resamples_for_demucs_and_restores_exact_sr_and_sample_count(
    fixture_name: str,
    tmp_path: Path,
) -> None:
    wav_path = WAV_DIR / fixture_name
    in_info = sf.info(str(wav_path))

    splitter = StemSplitter(separator="band_split_test")
    result = splitter.separate_file(wav_path, output_dir=tmp_path / f"stems_{in_info.samplerate}")

    assert DEMUCS_SAMPLE_RATE == 44100
    assert result.sample_rate == in_info.samplerate
    assert result.input_frames == in_info.frames
    assert set(result.stems.keys()) == set(STEM_NAMES)

    for name in STEM_NAMES:
        stem = result.stems[name]
        assert len(stem) == in_info.frames, (
            f"{fixture_name}/{name}: len(stem)={len(stem)} != len(input)={in_info.frames}"
        )
        assert np.all(np.isfinite(stem))

        exported_path = result.stem_paths[name]
        assert exported_path.exists()
        out_info = sf.info(str(exported_path))
        assert out_info.samplerate == in_info.samplerate
        assert out_info.frames == in_info.frames

    # Atomic write guarantee: no leftover .tmp.wav files
    leftover_tmps = list((tmp_path / f"stems_{in_info.samplerate}").glob("*.tmp.wav"))
    assert leftover_tmps == []


def test_device_selection_sets_mps_fallback_and_atomic_write_wav(tmp_path: Path) -> None:
    device = select_device("auto")
    assert device in {"cuda", "mps", "cpu"}
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"

    wav_out = tmp_path / "atomic_test.wav"
    audio, sr = sf.read(str(WAV_DIR / "short_200ms.wav"), always_2d=True, dtype="float64")
    atomic_write_wav(wav_out, audio, sr, subtype="PCM_24")
    assert wav_out.exists()
    assert list(tmp_path.glob("*.tmp.wav")) == []

    # Overwriting atomically succeeds cleanly
    atomic_write_wav(wav_out, audio * 0.5, sr, subtype="PCM_24")
    out_info = sf.info(str(wav_out))
    assert out_info.frames == audio.shape[0]
    assert out_info.samplerate == sr
    assert list(tmp_path.glob("*.tmp.wav")) == []


@pytest.mark.parametrize(
    "fixture_name,profile_name",
    [
        ("mono_44k.wav", "Streaming_Clean"),
        ("stereo_44k_clean.wav", "Streaming_Clean"),
        ("stereo_48k_clean.wav", "Cinematic_Pop"),
        ("stereo_96k_clean.wav", "Streaming_Clean"),
        ("float32_overs.wav", "Streaming_Clean"),
    ],
)
def test_stem_master_edge_fixtures_and_master_receipt_contract(
    fixture_name: str,
    profile_name: str,
    tmp_path: Path,
) -> None:
    wav_path = WAV_DIR / fixture_name
    in_info = sf.info(str(wav_path))
    profile = get_profile(profile_name)

    output_wav = tmp_path / f"master_{fixture_name}"
    masterer = StemMaster(separator="band_split_test")
    receipt = masterer.process(
        input_path=wav_path,
        profile=profile_name,
        output_path=output_wav,
    )

    assert isinstance(receipt, MasterReceipt)
    payload = receipt.model_dump(mode="json")

    # Strict JSON Schema Draft 2020-12 validation + exact key set
    validator, expected_keys = _load_master_receipt_validator()
    validator.validate(payload)
    validate_against_contract(payload, "MasterReceipt")
    assert set(payload.keys()) == expected_keys
    json.dumps(payload, allow_nan=False)

    # Sample-count and sample-rate parity
    assert receipt.sample_count_match is True
    assert receipt.sample_rate == in_info.samplerate
    assert Path(receipt.output_wav).exists()
    out_info = sf.info(receipt.output_wav)
    assert out_info.frames == in_info.frames
    assert out_info.samplerate == in_info.samplerate

    # Mastering loudness & strict true-peak ceiling
    assert receipt.output_metrics.lufs_i is not None
    assert abs(receipt.output_metrics.lufs_i - profile.final_lufs_integrated) <= 0.5, (
        f"{fixture_name}: got {receipt.output_metrics.lufs_i:.2f} LUFS, "
        f"expected {profile.final_lufs_integrated:.2f} ±0.5"
    )
    assert receipt.output_metrics.true_peak_dbtp <= profile.final_true_peak, (
        f"{fixture_name}: true peak {receipt.output_metrics.true_peak_dbtp:.3f} dBTP "
        f"> ceiling {profile.final_true_peak:.2f} dBTP"
    )
    assert receipt.output_metrics.float_overs_count == 0
    assert set(receipt.stems_metrics.keys()) == set(STEM_NAMES)
    assert list(tmp_path.glob("*.tmp.wav")) == []


def test_stem_master_quad_48k_downmix_and_reject(tmp_path: Path) -> None:
    wav_path = WAV_DIR / "quad_48k.wav"
    in_info = sf.info(str(wav_path))

    # Default policy cleanly downmixes quad -> stereo and validates contract
    out_wav = tmp_path / "quad_master.wav"
    masterer = StemMaster(separator="band_split_test", multichannel_policy="downmix")
    receipt = masterer.process(
        input_path=wav_path,
        profile="Streaming_Clean",
        output_path=out_wav,
    )
    validate_against_contract(receipt.model_dump(mode="json"), "MasterReceipt")
    assert receipt.sample_count_match is True
    assert receipt.sample_rate == in_info.samplerate
    out_info = sf.info(receipt.output_wav)
    assert out_info.frames == in_info.frames
    assert out_info.channels == 2
    assert receipt.output_metrics.true_peak_dbtp <= -1.0

    # Reject policy explicitly rejects >2 channel inputs
    reject_masterer = StemMaster(separator="band_split_test", multichannel_policy="reject")
    with pytest.raises(ValueError, match="channel"):
        reject_masterer.process(
            input_path=wav_path,
            profile="Streaming_Clean",
            output_path=tmp_path / "quad_rejected.wav",
        )


def test_stem_master_slice_extraction_and_validation(tmp_path: Path) -> None:
    wav_path = WAV_DIR / "stereo_48k_clean.wav"
    out_wav = tmp_path / "sliced_master.wav"

    masterer = StemMaster(separator="band_split_test")
    receipt = masterer.process(
        input_path=wav_path,
        profile="Streaming_Clean",
        output_path=out_wav,
        slice_start_sec=0.5,
        slice_len_sec=2.0,
        target_lufs=-14.0,
        true_peak_ceiling_dbtp=-1.0,
    )

    validate_against_contract(receipt.model_dump(mode="json"), "MasterReceipt")
    expected_frames = round(2.0 * 48000)
    out_info = sf.info(receipt.output_wav)
    assert out_info.frames == expected_frames
    assert out_info.samplerate == 48000
    assert receipt.sample_count_match is True
    assert receipt.output_metrics.true_peak_dbtp <= -1.0
    assert receipt.output_metrics.lufs_i is not None
    assert abs(receipt.output_metrics.lufs_i - (-14.0)) <= 0.5

    with pytest.raises(ValueError):
        masterer.process(
            input_path=wav_path,
            profile="Streaming_Clean",
            output_path=tmp_path / "bad_slice.wav",
            slice_start_sec=99.0,
            slice_len_sec=1.0,
        )

    with pytest.raises(ValueError):
        masterer.process(
            input_path=wav_path,
            profile="Streaming_Clean",
            output_path=tmp_path / "bad_len.wav",
            slice_start_sec=0.0,
            slice_len_sec=0.0,
        )


def test_stem_master_silence_and_short_200ms_safe(tmp_path: Path) -> None:
    masterer = StemMaster(separator="band_split_test")

    for fixture_name in ("silence_3s.wav", "short_200ms.wav"):
        wav_path = WAV_DIR / fixture_name
        in_info = sf.info(str(wav_path))
        receipt = masterer.process(
            input_path=wav_path,
            profile="Streaming_Clean",
            output_path=tmp_path / f"master_{fixture_name}",
        )
        payload = receipt.model_dump(mode="json")
        validate_against_contract(payload, "MasterReceipt")
        json.dumps(payload, allow_nan=False)
        assert receipt.sample_count_match is True
        assert sf.info(receipt.output_wav).frames == in_info.frames
        assert receipt.output_metrics.true_peak_dbtp <= -1.0


def test_helpers_validation_and_multiband_stem_export(tmp_path: Path) -> None:
    from sgm_luthier.splitter import match_sample_count, prepare_stereo_input

    # match_sample_count trim and zero-pad
    arr = np.ones((10, 2), dtype=np.float64)
    assert match_sample_count(arr, 7).shape == (7, 2)
    padded = match_sample_count(arr, 13)
    assert padded.shape == (13, 2)
    assert float(np.max(np.abs(padded[10:]))) == 0.0

    # prepare_stereo_input 1D mono
    mono_1d = np.linspace(-0.2, 0.2, 64, dtype=np.float64)
    stereo = prepare_stereo_input(mono_1d)
    assert stereo.shape == (64, 2)

    # Validation checks across components
    assert select_device("cpu") == "cpu"
    assert get_profile("streaming_clean").name == "Streaming_Clean"
    with pytest.raises(ValueError, match="separator"):
        StemSplitter(separator="invalid_backend")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sample_rate"):
        StemAnalyzer(sample_rate=0)
    with pytest.raises(ValueError, match="sample_rate"):
        StemRebalancer(sample_rate=0)
    with pytest.raises(ValueError, match="multichannel_policy"):
        StemMaster(multichannel_policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        StemSplitter(separator="band_split_test").separate_file(tmp_path / "missing.wav")
    with pytest.raises(FileNotFoundError):
        StemMaster(separator="band_split_test").process(tmp_path / "missing.wav")

    # Empty array paths
    empty = np.zeros((0, 2), dtype=np.float64)
    empty_stems = StemSplitter(separator="band_split_test").separate_array(empty, 44100)
    assert all(s.shape == (0, 2) for s in empty_stems.values())
    empty_analysis = StemAnalyzer(44100).analyze_stem(empty, "drums")
    assert empty_analysis.lufs_integrated is None
    assert "LUFS-I=None" in repr(empty_analysis)

    # Rebalancer mono 1D, bypass config, and makeup gain heuristic
    profile = get_profile("Modern_Metal")
    clean, sr = sf.read(str(WAV_DIR / "stereo_44k_clean.wav"), always_2d=True, dtype="float64")
    mono_analysis = StemAnalyzer(sr).analyze_stem(clean[:, 0], "drums")
    reb_bypass = StemRebalancer(
        sample_rate=sr,
        config=RebalanceConfig(
            apply_eq=False, apply_compression=False, apply_gain_adjustment=False
        ),
    )
    out_bypass = reb_bypass.rebalance_stem(clean[:, 0], mono_analysis, profile.drums)
    assert out_bypass.shape == clean[:, 0].shape
    reb_active = StemRebalancer(sample_rate=sr)
    out_mono = reb_active.rebalance_stem(clean[:, 0], mono_analysis, profile.drums)
    assert out_mono.shape == clean[:, 0].shape
    assert reb_active.calculate_makeup_gain(mono_analysis, profile.drums) >= 0.0

    # StemMaster with multiband_limiting=True and stems_output_dir export
    stems_dir = tmp_path / "exported_stems"
    receipt = StemMaster(separator="band_split_test").process(
        input_path=WAV_DIR / "stereo_44k_clean.wav",
        profile="Streaming_Clean",
        output_path=tmp_path / "multiband_master.wav",
        multiband_limiting=True,
        stems_output_dir=stems_dir,
    )
    validate_against_contract(receipt.model_dump(mode="json"), "MasterReceipt")
    assert receipt.sample_count_match is True
    assert receipt.output_metrics.true_peak_dbtp <= -1.0
    for stem_name in STEM_NAMES:
        assert (stems_dir / f"stem_{stem_name}.wav").exists()


@pytest.mark.demucs
def test_real_demucs_htdemucs_on_stereo_44k_clean(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("demucs")
    wav_path = WAV_DIR / "stereo_44k_clean.wav"
    in_info = sf.info(str(wav_path))
    out_wav = tmp_path / "master_demucs_44k.wav"
    stems_dir = tmp_path / "demucs_stems"

    masterer = StemMaster(separator="demucs", demucs_model="htdemucs")
    receipt = masterer.process(
        input_path=wav_path,
        profile="Streaming_Clean",
        output_path=out_wav,
        stems_output_dir=stems_dir,
    )

    payload = receipt.model_dump(mode="json")
    validate_against_contract(payload, "MasterReceipt")
    assert receipt.sample_count_match is True
    assert receipt.sample_rate == in_info.samplerate
    assert sf.info(receipt.output_wav).frames == in_info.frames
    assert receipt.output_metrics.lufs_i is not None
    assert abs(receipt.output_metrics.lufs_i - (-14.0)) <= 0.5
    assert receipt.output_metrics.true_peak_dbtp <= -1.0
    for stem_name in STEM_NAMES:
        stem_path = stems_dir / f"stem_{stem_name}.wav"
        assert stem_path.exists()
        assert sf.info(str(stem_path)).frames == in_info.frames
