"""Deterministic, scientifically accurate audio QC auditor for sgm-reaper-suite."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly

from sgm_luthier.schemas import (
    SCHEMA_VERSION,
    AuditReceipt,
    HardClipEvent,
    validate_against_contract,
)

DB_FLOOR: float = -120.0
MIN_LUFS_DURATION_SEC: float = 0.4
MIN_SHORT_TERM_DURATION_SEC: float = 3.0


@dataclass(frozen=True)
class AuditConfig:
    """Configurable QC rejection thresholds and DSP parameters."""

    db_floor: float = DB_FLOOR
    min_lufs_duration_sec: float = MIN_LUFS_DURATION_SEC
    min_short_term_duration_sec: float = MIN_SHORT_TERM_DURATION_SEC
    silence_peak_dbfs: float = -90.0
    max_dc_offset: float = 0.01
    max_noise_floor_p10_db: float = -40.0
    hard_clip_threshold: float = 0.999
    hard_clip_max_abs: float = 1.0 + 1e-5
    hard_clip_min_samples: int = 3
    hard_clip_flat_tol_pcm: float = 1e-5
    hard_clip_flat_tol_float: float = 1e-6
    noise_floor_window_ms: float = 50.0
    noise_floor_overlap: float = 0.5


def _linear_to_db(amplitude: float, db_floor: float = DB_FLOOR) -> float:
    """Convert non-negative linear amplitude to dBFS floored deterministically at db_floor."""
    floor_linear = 10.0 ** (db_floor / 20.0)
    if not math.isfinite(amplitude) or amplitude <= floor_linear:
        return float(db_floor)
    return max(float(db_floor), 20.0 * math.log10(amplitude))


def _compute_sample_peak_dbfs(audio: np.ndarray, db_floor: float = DB_FLOOR) -> float:
    """Compute maximum absolute sample amplitude in dBFS."""
    peak_linear = float(np.max(np.abs(audio)))
    return _linear_to_db(peak_linear, db_floor)


def _compute_true_peak_dbtp(audio: np.ndarray, db_floor: float = DB_FLOOR) -> float:
    """Compute 4x polyphase oversampled true peak in dBTP."""
    sample_peak = float(np.max(np.abs(audio)))
    if sample_peak == 0.0:
        return float(db_floor)
    oversampled = resample_poly(audio, 4, 1, axis=0)
    tp_linear = max(sample_peak, float(np.max(np.abs(oversampled))))
    return _linear_to_db(tp_linear, db_floor)


def _compute_dc_offset(audio: np.ndarray) -> float:
    """Return signed linear DC offset of the channel with largest absolute mean."""
    channel_means = np.mean(audio, axis=0)
    worst_idx = int(np.argmax(np.abs(channel_means)))
    dc_value = float(channel_means[worst_idx])
    return 0.0 if dc_value == 0.0 else dc_value


def _compute_noise_floor_p10_db(
    audio: np.ndarray,
    sr: int,
    window_ms: float = 50.0,
    overlap: float = 0.5,
    db_floor: float = DB_FLOOR,
) -> float:
    """Compute 10th-percentile windowed frame RMS (50 ms window, 50% overlap) in dBFS."""
    n_samples = audio.shape[0]
    win = max(1, int(round((window_ms / 1000.0) * sr)))
    hop = max(1, int(round(win * (1.0 - overlap))))

    if n_samples < win:
        rms = float(np.sqrt(np.mean(np.square(audio))))
        return _linear_to_db(rms, db_floor)

    frame_dbs: list[float] = []
    for start in range(0, n_samples - win + 1, hop):
        frame = audio[start : start + win]
        rms = float(np.sqrt(np.mean(np.square(frame))))
        frame_dbs.append(_linear_to_db(rms, db_floor))

    p10 = float(np.percentile(frame_dbs, 10))
    return max(float(db_floor), p10)


def _compute_lufs(
    audio: np.ndarray,
    sr: int,
    min_lufs_duration_sec: float = MIN_LUFS_DURATION_SEC,
    min_short_term_duration_sec: float = MIN_SHORT_TERM_DURATION_SEC,
) -> tuple[float | None, float | None]:
    """Compute BS.1770 integrated LUFS and max 3-second short-term LUFS with explicit guards."""
    n_samples = audio.shape[0]
    duration_sec = n_samples / float(sr)

    if duration_sec < min_lufs_duration_sec or float(np.max(np.abs(audio))) == 0.0:
        return None, None

    if audio.shape[1] == 1:
        meter_input = audio[:, 0]
    elif audio.shape[1] <= 5:
        meter_input = audio
    else:
        meter_input = audio[:, :5]

    meter = pyln.Meter(sr)
    raw_lufs_i = float(meter.integrated_loudness(meter_input))
    lufs_i = raw_lufs_i if math.isfinite(raw_lufs_i) else None

    if lufs_i is None or duration_sec < min_short_term_duration_sec:
        return lufs_i, None

    meter_short = pyln.Meter(sr, block_size=3.0)
    meter_short.overlap = 2.9 / 3.0
    meter_short.integrated_loudness(meter_input)
    finite_blocks = [
        float(val) for val in meter_short.blockwise_loudness if math.isfinite(float(val))
    ]
    lufs_s_max = max(finite_blocks) if finite_blocks else None
    return lufs_i, lufs_s_max


def _detect_clipping(
    audio: np.ndarray,
    sr: int,
    is_floating_point: bool,
    config: AuditConfig,
) -> tuple[int, list[HardClipEvent]]:
    """Count floating-point overs (>1.0) and detect flat-top hard-clip bursts at >=0.999."""
    float_overs_count = int(np.sum(np.abs(audio) > 1.0))
    flat_tol = (
        config.hard_clip_flat_tol_float
        if is_floating_point
        else config.hard_clip_flat_tol_pcm
    )
    events: list[HardClipEvent] = []

    n_samples, n_channels = audio.shape
    for ch in range(n_channels):
        col = audio[:, ch]
        abs_col = np.abs(col)
        rail_mask = (abs_col >= config.hard_clip_threshold) & (abs_col <= config.hard_clip_max_abs)
        if not np.any(rail_mask):
            continue

        rail_indices = np.flatnonzero(rail_mask)
        idx_pos = 0
        n_rail = len(rail_indices)
        while idx_pos < n_rail:
            start_sample = int(rail_indices[idx_pos])
            ref_val = float(col[start_sample])
            end_sample = start_sample
            next_pos = idx_pos + 1

            while next_pos < n_rail:
                cand_sample = int(rail_indices[next_pos])
                if cand_sample != end_sample + 1:
                    break
                cand_val = float(col[cand_sample])
                if (cand_val >= 0.0) != (ref_val >= 0.0):
                    break
                if abs(cand_val - ref_val) > flat_tol:
                    break
                end_sample = cand_sample
                next_pos += 1

            run_length = end_sample - start_sample + 1
            if run_length >= config.hard_clip_min_samples:
                events.append(
                    HardClipEvent(
                        time_sec=start_sample / float(sr),
                        duration_ms=(run_length / float(sr)) * 1000.0,
                        channel=ch,
                    )
                )
            idx_pos = next_pos

    events.sort(key=lambda ev: (ev.time_sec, ev.channel))
    return float_overs_count, events


class AudioAuditor:
    """Deterministic audio QC auditor emitting contract-validated AuditReceipt payloads."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self._config = config or AuditConfig()

    def audit(self, audio_path: str | Path) -> AuditReceipt:
        """Analyze a WAV audio file and return a contract-validated AuditReceipt."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        info = sf.info(str(path))
        audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
        is_floating_point = info.subtype in {"FLOAT", "DOUBLE"}

        return self.audit_array(audio=audio, sr=sr, is_floating_point=is_floating_point)

    def audit_array(
        self,
        audio: np.ndarray,
        sr: int,
        is_floating_point: bool = False,
    ) -> AuditReceipt:
        """Analyze an in-memory 2D audio array (samples, channels) and return an AuditReceipt."""
        cfg = self._config
        if audio.ndim == 1:
            audio_2d = audio[:, np.newaxis]
        else:
            audio_2d = audio

        n_samples = int(audio_2d.shape[0])
        if n_samples == 0:
            receipt = AuditReceipt(
                schema_version=SCHEMA_VERSION,
                lufs_i=None,
                lufs_s_max=None,
                true_peak_dbtp=cfg.db_floor,
                sample_peak_dbfs=cfg.db_floor,
                dc_offset=0.0,
                noise_floor_p10_db=cfg.db_floor,
                float_overs_count=0,
                hard_clip_events=[],
                acceptable=False,
                rejection_reasons=["Audio file is empty (zero samples)"],
            )
            validate_against_contract(receipt.model_dump(mode="json"), "AuditReceipt")
            return receipt

        rejection_reasons: list[str] = []
        if not np.all(np.isfinite(audio_2d)):
            rejection_reasons.append("Audio contains non-finite (NaN/Inf) samples")
            audio_2d = np.nan_to_num(audio_2d, nan=0.0, posinf=1.0, neginf=-1.0)

        duration_sec = n_samples / float(sr)
        sample_peak_dbfs = _compute_sample_peak_dbfs(audio_2d, cfg.db_floor)
        true_peak_dbtp = _compute_true_peak_dbtp(audio_2d, cfg.db_floor)
        dc_offset = _compute_dc_offset(audio_2d)
        noise_floor_p10_db = _compute_noise_floor_p10_db(
            audio_2d,
            sr=sr,
            window_ms=cfg.noise_floor_window_ms,
            overlap=cfg.noise_floor_overlap,
            db_floor=cfg.db_floor,
        )
        lufs_i, lufs_s_max = _compute_lufs(
            audio_2d,
            sr=sr,
            min_lufs_duration_sec=cfg.min_lufs_duration_sec,
            min_short_term_duration_sec=cfg.min_short_term_duration_sec,
        )
        float_overs_count, hard_clip_events = _detect_clipping(
            audio_2d,
            sr=sr,
            is_floating_point=is_floating_point,
            config=cfg,
        )

        is_too_short = duration_sec < cfg.min_lufs_duration_sec
        is_silence = sample_peak_dbfs <= cfg.silence_peak_dbfs or (
            not is_too_short and lufs_i is None
        )

        if is_too_short:
            rejection_reasons.append(
                f"Audio too short for BS.1770 loudness measurement: "
                f"{duration_sec:.3f}s (< {cfg.min_lufs_duration_sec:.3f}s minimum)"
            )
        if is_silence:
            rejection_reasons.append(
                f"Audio is digital silence or below gating threshold "
                f"(sample peak {sample_peak_dbfs:.1f} dBFS)"
            )
        if hard_clip_events:
            rejection_reasons.append(
                f"Hard clipping detected: {len(hard_clip_events)} flat-top burst(s) >= "
                f"{cfg.hard_clip_threshold:.3f} FS"
            )
        if float_overs_count > 0:
            rejection_reasons.append(
                f"Floating-point overs detected: {float_overs_count} sample(s) exceed 0 dBFS "
                f"(sample peak {sample_peak_dbfs:+.2f} dBFS)"
            )
        if abs(dc_offset) >= cfg.max_dc_offset:
            rejection_reasons.append(
                f"Excessive DC offset detected: {dc_offset:+.4f} "
                f"(threshold +/-{cfg.max_dc_offset:.4f})"
            )
        if not is_too_short and not is_silence and noise_floor_p10_db > cfg.max_noise_floor_p10_db:
            rejection_reasons.append(
                f"High noise floor: p10 frame RMS {noise_floor_p10_db:.2f} dBFS "
                f"(threshold {cfg.max_noise_floor_p10_db:.1f} dBFS)"
            )

        receipt = AuditReceipt(
            schema_version=SCHEMA_VERSION,
            lufs_i=lufs_i,
            lufs_s_max=lufs_s_max,
            true_peak_dbtp=true_peak_dbtp,
            sample_peak_dbfs=sample_peak_dbfs,
            dc_offset=dc_offset,
            noise_floor_p10_db=noise_floor_p10_db,
            float_overs_count=float_overs_count,
            hard_clip_events=hard_clip_events,
            acceptable=len(rejection_reasons) == 0,
            rejection_reasons=rejection_reasons,
        )
        validate_against_contract(receipt.model_dump(mode="json"), "AuditReceipt")
        return receipt


def audit_file(audio_path: str | Path, config: AuditConfig | None = None) -> AuditReceipt:
    """Convenience entry point to audit a WAV file with default or custom AuditConfig."""
    return AudioAuditor(config=config).audit(audio_path)
