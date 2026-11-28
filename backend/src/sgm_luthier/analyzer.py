"""Deterministic spectral and BS.1770 loudness analyzer for separated audio stems."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pyloudnorm as pyln
from scipy import signal

logger = logging.getLogger(__name__)

MIN_INTEGRATED_LUFS_SEC: float = 0.4
MIN_SHORT_TERM_LUFS_SEC: float = 3.0
SILENCE_PEAK_EPS: float = 1e-12


@dataclass(frozen=True)
class StemAnalysis:
    """Spectral, loudness, and time-domain metrics for a single stem."""

    name: str
    lufs_integrated: float | None
    lufs_short_term: float | None
    lufs_momentary: float | None
    dynamic_range: float
    spectral_centroid: float
    spectral_rolloff: float
    spectral_bandwidth: float
    rms_energy: float
    peak_level: float
    crest_factor: float
    zero_crossing_rate: float

    def __repr__(self) -> str:
        lufs_str = f"{self.lufs_integrated:.1f}" if self.lufs_integrated is not None else "None"
        return (
            f"StemAnalysis(name={self.name}, "
            f"LUFS-I={lufs_str}, "
            f"DR={self.dynamic_range:.1f}, "
            f"SpectralCentroid={self.spectral_centroid:.0f}Hz)"
        )


def _prepare_meter_input(audio: np.ndarray) -> np.ndarray:
    """Normalize shape for pyloudnorm (1D for mono, up to 5 channels for multichannel)."""
    if audio.ndim == 1:
        return audio
    if audio.shape[1] == 1:
        return audio[:, 0]
    if audio.shape[1] <= 5:
        return audio
    return audio[:, :5]


class StemAnalyzer:
    """Analyzes audio stems for BS.1770 loudness and STFT spectral characteristics."""

    def __init__(self, sample_rate: int = 44100) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self.meter = pyln.Meter(self.sample_rate)

    def analyze_stem(self, audio: np.ndarray, stem_name: str) -> StemAnalysis:
        """Analyze a single stem safely, guarding silence, short clips, and non-finite inputs."""
        logger.debug("Analyzing stem: %s", stem_name)
        arr = np.asarray(audio, dtype=np.float64)
        if arr.size == 0:
            return StemAnalysis(
                name=stem_name,
                lufs_integrated=None,
                lufs_short_term=None,
                lufs_momentary=None,
                dynamic_range=0.0,
                spectral_centroid=0.0,
                spectral_rolloff=0.0,
                spectral_bandwidth=0.0,
                rms_energy=0.0,
                peak_level=0.0,
                crest_factor=0.0,
                zero_crossing_rate=0.0,
            )

        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        audio_mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
        rms_energy = float(np.sqrt(np.mean(np.square(audio_mono))))
        peak_level = float(np.max(np.abs(arr)))
        crest_factor = float(peak_level / rms_energy) if rms_energy > SILENCE_PEAK_EPS else 0.0

        if peak_level <= SILENCE_PEAK_EPS:
            return StemAnalysis(
                name=stem_name,
                lufs_integrated=None,
                lufs_short_term=None,
                lufs_momentary=None,
                dynamic_range=0.0,
                spectral_centroid=0.0,
                spectral_rolloff=0.0,
                spectral_bandwidth=0.0,
                rms_energy=0.0,
                peak_level=0.0,
                crest_factor=0.0,
                zero_crossing_rate=0.0,
            )

        n_samples = int(arr.shape[0])
        duration_sec = n_samples / float(self.sample_rate)
        meter_input = _prepare_meter_input(arr)

        lufs_integrated = self._calculate_integrated_lufs(meter_input, duration_sec)
        lufs_short_term, dynamic_range = self._calculate_short_term_and_range(
            meter_input, duration_sec
        )
        lufs_momentary = self._calculate_momentary_lufs(meter_input, duration_sec)

        centroid, rolloff, bandwidth = self._calculate_spectral_features(audio_mono)
        zcr = self._calculate_zero_crossing_rate(audio_mono)

        return StemAnalysis(
            name=stem_name,
            lufs_integrated=lufs_integrated,
            lufs_short_term=lufs_short_term,
            lufs_momentary=lufs_momentary,
            dynamic_range=dynamic_range,
            spectral_centroid=centroid,
            spectral_rolloff=rolloff,
            spectral_bandwidth=bandwidth,
            rms_energy=rms_energy,
            peak_level=peak_level,
            crest_factor=crest_factor,
            zero_crossing_rate=zcr,
        )

    def analyze_all_stems(self, stems: dict[str, np.ndarray]) -> dict[str, StemAnalysis]:
        """Analyze every stem in a stem dictionary."""
        return {name: self.analyze_stem(audio, name) for name, audio in stems.items()}

    def _calculate_integrated_lufs(
        self, meter_input: np.ndarray, duration_sec: float
    ) -> float | None:
        if duration_sec < MIN_INTEGRATED_LUFS_SEC:
            return None
        val = float(self.meter.integrated_loudness(meter_input))
        return val if math.isfinite(val) else None

    def _calculate_short_term_and_range(
        self, meter_input: np.ndarray, duration_sec: float
    ) -> tuple[float | None, float]:
        if duration_sec < MIN_SHORT_TERM_LUFS_SEC:
            return None, 0.0

        meter_short = pyln.Meter(self.sample_rate, block_size=3.0)
        meter_short.overlap = 2.9 / 3.0
        meter_short.integrated_loudness(meter_input)
        finite_blocks = [
            float(val) for val in meter_short.blockwise_loudness if math.isfinite(float(val))
        ]
        if not finite_blocks:
            return None, 0.0

        max_short_term = max(finite_blocks)
        sorted_vals = sorted(finite_blocks)
        trim_count = int(len(sorted_vals) * 0.1)
        if trim_count > 0 and len(sorted_vals) > 2 * trim_count:
            trimmed = sorted_vals[trim_count:-trim_count]
        else:
            trimmed = sorted_vals
        dynamic_range = max(0.0, float(trimmed[-1] - trimmed[0]))
        return max_short_term, dynamic_range

    def _calculate_momentary_lufs(
        self, meter_input: np.ndarray, duration_sec: float
    ) -> float | None:
        if duration_sec < MIN_INTEGRATED_LUFS_SEC:
            return None

        meter_mom = pyln.Meter(self.sample_rate, block_size=0.4)
        meter_mom.overlap = 0.75
        meter_mom.integrated_loudness(meter_input)
        finite_blocks = [
            float(val) for val in meter_mom.blockwise_loudness if math.isfinite(float(val))
        ]
        return max(finite_blocks) if finite_blocks else None

    def _calculate_spectral_features(
        self, audio_mono: np.ndarray
    ) -> tuple[float, float, float]:
        """Compute mean STFT spectral centroid, 85% rolloff, and bandwidth in Hz."""
        n_samples = len(audio_mono)
        nperseg = min(2048, n_samples)
        if nperseg < 16:
            return 0.0, 0.0, 0.0

        freqs, _, zxx = signal.stft(
            audio_mono,
            fs=self.sample_rate,
            nperseg=nperseg,
            noverlap=nperseg // 2,
            boundary="zeros",
            padded=True,
        )
        mag = np.abs(zxx)
        mag_sum = np.sum(mag, axis=0)
        active_frames = mag_sum > 1e-12
        if not np.any(active_frames):
            return 0.0, 0.0, 0.0

        mag_active = mag[:, active_frames]
        sum_active = mag_sum[active_frames]

        centroids = np.sum(freqs[:, np.newaxis] * mag_active, axis=0) / sum_active
        mean_centroid = float(np.mean(centroids))

        # 85% spectral rolloff
        power = np.square(mag_active)
        cum_power = np.cumsum(power, axis=0)
        total_power = cum_power[-1, :]
        thresholds = 0.85 * total_power
        rolloff_indices = np.argmax(cum_power >= thresholds[np.newaxis, :], axis=0)
        mean_rolloff = float(np.mean(freqs[rolloff_indices]))

        # Spectral bandwidth around each frame's centroid
        freq_diff_sq = np.square(freqs[:, np.newaxis] - centroids[np.newaxis, :])
        bandwidths = np.sqrt(np.sum(freq_diff_sq * mag_active, axis=0) / sum_active)
        mean_bandwidth = float(np.mean(bandwidths))

        return mean_centroid, mean_rolloff, mean_bandwidth

    @staticmethod
    def _calculate_zero_crossing_rate(audio_mono: np.ndarray) -> float:
        if len(audio_mono) < 2:
            return 0.0
        signs = np.signbit(audio_mono)
        crossings = np.count_nonzero(signs[1:] != signs[:-1])
        return float(crossings / (len(audio_mono) - 1))

    def compare_to_target(
        self,
        analysis: StemAnalysis,
        target_lufs: float,
        target_centroid: float,
    ) -> dict[str, float]:
        """Return finite deltas (current - target) for loudness and spectral centroid."""
        lufs_delta = (
            float(analysis.lufs_integrated - target_lufs)
            if analysis.lufs_integrated is not None
            else 0.0
        )
        centroid_delta = float(analysis.spectral_centroid - target_centroid)
        return {
            "lufs_delta": lufs_delta,
            "centroid_delta": centroid_delta,
        }
