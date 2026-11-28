"""Transparent mastering true-peak limiter with iterative loudness and ceiling enforcement."""

from __future__ import annotations

import logging
import math

import numpy as np
import pyloudnorm as pyln
from pedalboard import Gain, Limiter, Pedalboard
from scipy import signal as sp_signal

logger = logging.getLogger(__name__)

DB_FLOOR: float = -120.0
MIN_LUFS_DURATION_SEC: float = 0.4
SILENCE_PEAK_EPS: float = 1e-12
CEILING_SAFETY_MARGIN_DB: float = 0.02


class TransparentLimiter:
    """True-peak limiter enforcing target BS.1770 LUFS and strict 4x oversampled ceiling."""

    def __init__(
        self,
        sample_rate: int = 44100,
        target_lufs: float = -14.0,
        true_peak_ceiling: float = -1.0,
        release_ms: float = 100.0,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if true_peak_ceiling > 0.0:
            raise ValueError(f"true_peak_ceiling must be <= 0.0 dBTP, got {true_peak_ceiling}")
        self.sample_rate = int(sample_rate)
        self.target_lufs = float(target_lufs)
        self.true_peak_ceiling = float(true_peak_ceiling)
        self.release_ms = float(release_ms)
        self.meter = pyln.Meter(self.sample_rate)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Apply loudness matching and strict 4x-oversampled true-peak ceiling limiting."""
        arr = np.asarray(audio, dtype=np.float64)
        original_shape = arr.shape
        if arr.size == 0:
            return np.zeros(original_shape, dtype=np.float64)

        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        was_1d = arr.ndim == 1
        audio_2d = arr[:, np.newaxis] if was_1d else arr

        if float(np.max(np.abs(audio_2d))) <= SILENCE_PEAK_EPS:
            return np.zeros(original_shape, dtype=np.float64)

        current_lufs = self._measure_lufs(audio_2d)

        if current_lufs is not None:
            processed = self._process_with_lufs_convergence(audio_2d, current_lufs)
        else:
            # Short (< 0.4s) or sub-gate audio: enforce ceiling cleanly without LUFS crash
            processed = self._run_pedalboard_stage(
                audio_2d,
                drive_db=0.0,
                limiter_threshold_db=self.true_peak_ceiling - 0.1,
            )

        # Final iterative 4x polyphase true-peak ceiling enforcement
        processed = self._enforce_true_peak_ceiling(processed)

        if not np.all(np.isfinite(processed)):
            processed = np.nan_to_num(processed, nan=0.0, posinf=0.0, neginf=0.0)

        if was_1d:
            return processed[:, 0]
        return processed

    def _process_with_lufs_convergence(
        self,
        audio_2d: np.ndarray,
        initial_lufs: float,
        max_iters: int = 8,
    ) -> np.ndarray:
        """Iteratively converge to target_lufs while strictly honoring true_peak_ceiling."""
        drive_db = float(np.clip(self.target_lufs - initial_lufs, -36.0, 36.0))
        limiter_threshold_db = self.true_peak_ceiling - 0.15
        candidate = audio_2d

        for _ in range(max_iters):
            candidate = self._run_pedalboard_stage(
                audio_2d,
                drive_db=drive_db,
                limiter_threshold_db=limiter_threshold_db,
            )

            true_peak_db = self._measure_true_peak(candidate)
            if true_peak_db > self.true_peak_ceiling:
                overshoot_db = true_peak_db - self.true_peak_ceiling
                trim_db = -(overshoot_db + CEILING_SAFETY_MARGIN_DB)
                candidate = candidate * (10.0 ** (trim_db / 20.0))
                limiter_threshold_db = max(
                    self.true_peak_ceiling - 6.0,
                    limiter_threshold_db - (overshoot_db + 0.05),
                )

            measured_lufs = self._measure_lufs(candidate)
            if measured_lufs is None:
                break

            error_db = self.target_lufs - measured_lufs
            within_lufs = abs(error_db) <= 0.1
            within_ceiling = self._measure_true_peak(candidate) <= self.true_peak_ceiling
            if within_lufs and within_ceiling:
                break

            step_db = float(np.clip(error_db, -12.0, 12.0))
            drive_db = float(np.clip(drive_db + step_db, -48.0, 48.0))

        return candidate

    def _run_pedalboard_stage(
        self,
        audio_2d: np.ndarray,
        drive_db: float,
        limiter_threshold_db: float,
    ) -> np.ndarray:
        """Execute Gain -> Limiter via Pedalboard on (samples, channels) float64 input."""
        board = Pedalboard()
        if abs(drive_db) > 0.01:
            board.append(Gain(gain_db=float(drive_db)))
        board.append(
            Limiter(
                threshold_db=float(limiter_threshold_db),
                release_ms=self.release_ms,
            )
        )
        board_in = np.ascontiguousarray(audio_2d.T, dtype=np.float32)
        out_f32 = board(board_in, sample_rate=float(self.sample_rate))
        return np.asarray(out_f32.T, dtype=np.float64)

    def _enforce_true_peak_ceiling(
        self,
        audio_2d: np.ndarray,
        max_passes: int = 5,
    ) -> np.ndarray:
        """Iteratively trim audio whenever 4x oversampled true peak exceeds true_peak_ceiling."""
        out = audio_2d
        for _ in range(max_passes):
            true_peak_db = self._measure_true_peak(out)
            if true_peak_db > self.true_peak_ceiling:
                logger.debug(
                    "True peak %.3f dBTP exceeded ceiling %.2f dBTP; trimming.",
                    true_peak_db,
                    self.true_peak_ceiling,
                )
                safety_gain_db = (
                    self.true_peak_ceiling - true_peak_db - CEILING_SAFETY_MARGIN_DB
                )
                out = out * (10.0 ** (safety_gain_db / 20.0))
            else:
                break
        return out

    def _measure_lufs(self, audio_2d: np.ndarray) -> float | None:
        """Measure BS.1770 integrated LUFS safely; returns None for < 0.4s or ungated audio."""
        n_samples = int(audio_2d.shape[0])
        if n_samples / float(self.sample_rate) < MIN_LUFS_DURATION_SEC:
            return None
        if float(np.max(np.abs(audio_2d))) <= SILENCE_PEAK_EPS:
            return None

        if audio_2d.shape[1] == 1:
            meter_in = audio_2d[:, 0]
        elif audio_2d.shape[1] <= 5:
            meter_in = audio_2d
        else:
            meter_in = audio_2d[:, :5]

        lufs = float(self.meter.integrated_loudness(meter_in))
        return lufs if math.isfinite(lufs) else None

    def _measure_true_peak(self, audio: np.ndarray) -> float:
        """Measure true peak level in dBTP using 4x polyphase oversampling."""
        arr = audio[:, np.newaxis] if audio.ndim == 1 else audio
        sample_peak = float(np.max(np.abs(arr)))
        if sample_peak <= SILENCE_PEAK_EPS:
            return DB_FLOOR

        oversampled = sp_signal.resample_poly(arr, 4, 1, axis=0)
        peak = max(sample_peak, float(np.max(np.abs(oversampled))))
        if peak <= SILENCE_PEAK_EPS:
            return DB_FLOOR
        return max(DB_FLOOR, 20.0 * math.log10(peak))

    def process_with_multiband(self, audio: np.ndarray, bands: int = 3) -> np.ndarray:
        """Apply multiband crossover limiting followed by final master loudness/ceiling polish."""
        arr = np.asarray(audio, dtype=np.float64)
        original_shape = arr.shape
        if arr.size == 0 or float(np.max(np.abs(arr))) <= SILENCE_PEAK_EPS:
            return np.zeros(original_shape, dtype=np.float64)

        was_1d = arr.ndim == 1
        audio_2d = arr[:, np.newaxis] if was_1d else arr

        band_audios = self._split_bands(audio_2d, bands)
        processed_bands: list[np.ndarray] = []
        for idx, band_audio in enumerate(band_audios):
            band_limiter = TransparentLimiter(
                sample_rate=self.sample_rate,
                target_lufs=self.target_lufs - 3.0,
                true_peak_ceiling=self.true_peak_ceiling,
                release_ms=self.release_ms * (1.0 + idx * 0.2),
            )
            processed_bands.append(band_limiter.process(band_audio))

        combined = self._combine_bands(processed_bands)
        final_master = self.process(combined)
        return final_master[:, 0] if was_1d else final_master

    def _split_bands(self, audio_2d: np.ndarray, num_bands: int) -> list[np.ndarray]:
        """Split audio into frequency bands using Nyquist-safe SOS Butterworth crossovers."""
        if num_bands <= 2:
            raw_freqs = [500.0]
        elif num_bands == 3:
            raw_freqs = [250.0, 2500.0]
        elif num_bands == 4:
            raw_freqs = [150.0, 800.0, 4000.0]
        else:
            raw_freqs = [100.0, 500.0, 2000.0, 8000.0]

        nyquist_cap = 0.45 * float(self.sample_rate)
        crossover_freqs = [f for f in raw_freqs if f < nyquist_cap]
        if not crossover_freqs:
            return [audio_2d.copy()]

        use_filtfilt = audio_2d.shape[0] > 64
        bands: list[np.ndarray] = []
        remaining = audio_2d.copy()

        for cutoff in crossover_freqs:
            sos_low = sp_signal.butter(
                4, cutoff, btype="low", fs=self.sample_rate, output="sos"
            )
            if use_filtfilt:
                low_part = sp_signal.sosfiltfilt(sos_low, remaining, axis=0)
            else:
                low_part = sp_signal.sosfilt(sos_low, remaining, axis=0)
            bands.append(low_part)
            remaining = remaining - low_part

        bands.append(remaining)
        return bands

    @staticmethod
    def _combine_bands(bands: list[np.ndarray]) -> np.ndarray:
        """Sum multiband signals back into a full-range mix."""
        return np.sum(bands, axis=0)
