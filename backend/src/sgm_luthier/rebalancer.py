"""Corrective DSP stem rebalancer applying gain, compression, and Nyquist-safe EQ."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from pedalboard import (
    Compressor,
    Gain,
    HighShelfFilter,
    LowShelfFilter,
    PeakFilter,
    Pedalboard,
)

from sgm_luthier.analyzer import StemAnalysis
from sgm_luthier.profiles import StemTarget

logger = logging.getLogger(__name__)

SILENCE_PEAK_EPS: float = 1e-12


@dataclass(frozen=True)
class RebalanceConfig:
    """Configuration for per-stem corrective DSP processing."""

    apply_eq: bool = True
    eq_q_factor: float = 0.707

    apply_compression: bool = True
    compressor_attack_ms: float = 5.0
    compressor_release_ms: float = 50.0
    compressor_knee_db: float = 6.0

    apply_gain_adjustment: bool = True

    max_eq_gain: float = 12.0
    max_gain_adjustment: float = 12.0
    max_compression_ratio: float = 10.0


class StemRebalancer:
    """Applies bounded, deterministic corrective DSP to rebalance separated stems."""

    def __init__(
        self,
        sample_rate: int = 44100,
        config: RebalanceConfig | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.sample_rate = int(sample_rate)
        self.config = config or RebalanceConfig()

    def rebalance_stem(
        self,
        audio: np.ndarray,
        analysis: StemAnalysis,
        target: StemTarget,
        balance_gain_db: float = 0.0,
    ) -> np.ndarray:
        """Apply gain staging, compression, and EQ to a stem while preserving shape & finiteness."""
        arr = np.asarray(audio, dtype=np.float64)
        if arr.size == 0:
            return arr.copy()

        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        peak = float(np.max(np.abs(arr)))
        if peak <= SILENCE_PEAK_EPS or analysis.peak_level <= SILENCE_PEAK_EPS:
            return np.zeros_like(arr, dtype=np.float64)

        board = Pedalboard()

        # 1. Gain adjustment (only compute LUFS delta when LUFS is measurable)
        if self.config.apply_gain_adjustment:
            if analysis.lufs_integrated is not None and np.isfinite(analysis.lufs_integrated):
                lufs_delta = analysis.lufs_integrated - target.lufs_integrated
                raw_gain = -lufs_delta + balance_gain_db
            else:
                raw_gain = balance_gain_db

            gain_adjustment = float(
                np.clip(
                    raw_gain,
                    -self.config.max_gain_adjustment,
                    self.config.max_gain_adjustment,
                )
            )
            if abs(gain_adjustment) > 0.1:
                board.append(Gain(gain_db=gain_adjustment))

        # 2. Compression
        if (
            self.config.apply_compression
            and target.compression_ratio is not None
            and target.compression_ratio > 1.0
        ):
            ratio = float(min(target.compression_ratio, self.config.max_compression_ratio))
            threshold_db = float(
                target.compression_threshold if target.compression_threshold is not None else -20.0
            )
            board.append(
                Compressor(
                    threshold_db=threshold_db,
                    ratio=ratio,
                    attack_ms=self.config.compressor_attack_ms,
                    release_ms=self.config.compressor_release_ms,
                )
            )

        # 3. EQ (Nyquist-safe)
        if self.config.apply_eq and target.eq_curve:
            for eq_filter in self._build_eq_chain(target.eq_curve):
                board.append(eq_filter)

        if len(board) == 0:
            return arr.copy()

        was_1d = arr.ndim == 1
        if was_1d:
            board_in = np.ascontiguousarray(arr[np.newaxis, :], dtype=np.float32)
        else:
            board_in = np.ascontiguousarray(arr.T, dtype=np.float32)

        processed_f32 = board(board_in, sample_rate=float(self.sample_rate))
        if was_1d:
            processed = np.asarray(processed_f32[0], dtype=np.float64)
        else:
            processed = np.asarray(processed_f32.T, dtype=np.float64)

        if not np.all(np.isfinite(processed)):
            processed = np.nan_to_num(processed, nan=0.0, posinf=1.0, neginf=-1.0)

        return processed

    def rebalance_all_stems(
        self,
        stems: dict[str, np.ndarray],
        analyses: dict[str, StemAnalysis],
        targets: dict[str, StemTarget],
        balance_gains: dict[str, float],
    ) -> dict[str, np.ndarray]:
        """Apply corrective rebalancing across all stems."""
        processed_stems: dict[str, np.ndarray] = {}
        for stem_name, audio in stems.items():
            processed_stems[stem_name] = self.rebalance_stem(
                audio=audio,
                analysis=analyses[stem_name],
                target=targets[stem_name],
                balance_gain_db=balance_gains.get(stem_name, 0.0),
            )
        return processed_stems

    def _build_eq_chain(self, eq_curve: dict[str, float]) -> list[object]:
        """Build Nyquist-safe Pedalboard EQ filter chain sorted by frequency."""
        nyquist_limit = 0.45 * float(self.sample_rate)
        filters: list[object] = []

        sorted_curve = sorted((float(freq), float(gain)) for freq, gain in eq_curve.items())
        for freq_hz, raw_gain_db in sorted_curve:
            if freq_hz <= 10.0 or freq_hz >= nyquist_limit:
                continue

            gain_db = float(
                np.clip(raw_gain_db, -self.config.max_eq_gain, self.config.max_eq_gain)
            )
            if abs(gain_db) < 0.1:
                continue

            if freq_hz < 100.0:
                filters.append(
                    LowShelfFilter(
                        cutoff_frequency_hz=freq_hz,
                        gain_db=gain_db,
                        q=self.config.eq_q_factor,
                    )
                )
            elif freq_hz > 8000.0:
                filters.append(
                    HighShelfFilter(
                        cutoff_frequency_hz=freq_hz,
                        gain_db=gain_db,
                        q=self.config.eq_q_factor,
                    )
                )
            else:
                filters.append(
                    PeakFilter(
                        cutoff_frequency_hz=freq_hz,
                        gain_db=gain_db,
                        q=self.config.eq_q_factor,
                    )
                )
        return filters

    def calculate_makeup_gain(self, analysis: StemAnalysis, target: StemTarget) -> float:
        """Estimate conservative makeup gain after dynamic range compression."""
        if target.compression_ratio is not None and target.compression_ratio > 2.0:
            dynamic_diff = analysis.dynamic_range - target.dynamic_range
            if dynamic_diff > 0.0:
                return float(min(dynamic_diff * 0.5, 6.0))
        return 0.0
