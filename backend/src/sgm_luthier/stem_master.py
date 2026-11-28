"""Main orchestrator for deterministic stem-aware spectral mastering."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf

from sgm_luthier.analyzer import StemAnalyzer
from sgm_luthier.auditor import AudioAuditor
from sgm_luthier.limiter import TransparentLimiter
from sgm_luthier.profiles import TargetProfile, get_profile
from sgm_luthier.rebalancer import RebalanceConfig, StemRebalancer
from sgm_luthier.schemas import (
    SCHEMA_VERSION,
    AuditReceipt,
    MasterReceipt,
    validate_against_contract,
)
from sgm_luthier.splitter import (
    STEM_NAMES,
    SeparatorBackend,
    StemSplitter,
    atomic_write_wav,
    extract_audio_slice,
    match_sample_count,
    prepare_stereo_input,
)

logger = logging.getLogger(__name__)

MultichannelPolicy = Literal["downmix", "reject"]


class StemMaster:
    """Orchestrates stem separation, analysis, rebalancing, limiting, and receipt verification."""

    def __init__(
        self,
        device: str = "auto",
        demucs_model: str = "htdemucs",
        separator: SeparatorBackend = "demucs",
        multichannel_policy: MultichannelPolicy = "downmix",
        rebalance_config: RebalanceConfig | None = None,
    ) -> None:
        if multichannel_policy not in ("downmix", "reject"):
            raise ValueError(
                f"Invalid multichannel_policy '{multichannel_policy}'. "
                "Expected 'downmix' or 'reject'."
            )
        self.device = device
        self.demucs_model = demucs_model
        self.separator: SeparatorBackend = separator
        self.multichannel_policy: MultichannelPolicy = multichannel_policy
        self.rebalance_config = rebalance_config or RebalanceConfig()
        self.auditor = AudioAuditor()
        self.splitter = StemSplitter(
            model_name=demucs_model,
            device=device,
            separator=separator,
        )

    def process(
        self,
        input_path: str | Path,
        profile: str | TargetProfile = "Streaming_Clean",
        output_path: str | Path = "master.wav",
        *,
        slice_start_sec: float = 0.0,
        slice_len_sec: float | None = None,
        target_lufs: float | None = None,
        true_peak_ceiling_dbtp: float | None = None,
        multiband_limiting: bool = False,
        stems_output_dir: str | Path | None = None,
        subtype: str = "PCM_24",
    ) -> MasterReceipt:
        """Run full stem-aware mastering pipeline and return a contract-validated MasterReceipt."""
        in_path = Path(input_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input audio file not found: {in_path}")

        target_profile = get_profile(profile) if isinstance(profile, str) else profile
        effective_lufs = (
            float(target_lufs)
            if target_lufs is not None
            else float(target_profile.final_lufs_integrated)
        )
        effective_ceiling = (
            float(true_peak_ceiling_dbtp)
            if true_peak_ceiling_dbtp is not None
            else float(target_profile.final_true_peak)
        )

        # 1. Load audio & extract optional [slice_start_sec, slice_len_sec]
        in_info = sf.info(str(in_path))
        is_float_input = in_info.subtype in {"FLOAT", "DOUBLE"}
        raw_audio, sr = sf.read(str(in_path), always_2d=True, dtype="float64")
        audio_slice = extract_audio_slice(
            audio=raw_audio,
            sample_rate=sr,
            slice_start_sec=slice_start_sec,
            slice_len_sec=slice_len_sec,
        )
        expected_frames = int(audio_slice.shape[0])

        # 2. Audit input audio slice
        input_metrics = self.auditor.audit_array(
            audio_slice,
            sr=sr,
            is_floating_point=is_float_input,
        )

        # 3. Validate / normalize channel layout (mono -> stereo, quad -> downmix or reject)
        stereo_audio = prepare_stereo_input(
            audio_slice,
            multichannel_policy=self.multichannel_policy,
        )

        # 4. Separate stems (internally 44.1 kHz, restored to exact sr and exact expected_frames)
        stems = self.splitter.separate_array(
            stereo_audio,
            sample_rate=sr,
            multichannel_policy=self.multichannel_policy,
        )

        # 5. Analyze stems & compute AuditReceipt per stem
        analyzer = StemAnalyzer(sample_rate=sr)
        analyses = analyzer.analyze_all_stems(stems)
        stems_metrics: dict[str, AuditReceipt] = {
            name: self.auditor.audit_array(stems[name], sr=sr, is_floating_point=True)
            for name in STEM_NAMES
        }

        if stems_output_dir is not None:
            stems_dir = Path(stems_output_dir)
            stems_dir.mkdir(parents=True, exist_ok=True)
            for name in STEM_NAMES:
                atomic_write_wav(
                    stems_dir / f"stem_{name}.wav",
                    stems[name],
                    sample_rate=sr,
                    subtype=subtype,
                )

        # 6. Rebalance stems against target profile
        targets = {name: target_profile.get_stem_target(name) for name in STEM_NAMES}
        rebalancer = StemRebalancer(sample_rate=sr, config=self.rebalance_config)
        processed_stems = rebalancer.rebalance_all_stems(
            stems=stems,
            analyses=analyses,
            targets=targets,
            balance_gains=target_profile.stem_balance,
        )

        # 7. Remix stems
        master_mix = self._remix_stems(processed_stems, expected_frames)

        # 8. Apply transparent true-peak limiter
        limiter = TransparentLimiter(
            sample_rate=sr,
            target_lufs=effective_lufs,
            true_peak_ceiling=effective_ceiling,
        )
        if multiband_limiting:
            final_master = limiter.process_with_multiband(master_mix, bands=3)
        else:
            final_master = limiter.process(master_mix)

        final_master = match_sample_count(final_master, expected_frames)

        # 9. Atomic WAV export
        out_path = atomic_write_wav(output_path, final_master, sample_rate=sr, subtype=subtype)

        # 10. Re-audit written file and verify sample-count parity
        out_info = sf.info(str(out_path))
        output_metrics = self.auditor.audit(out_path)
        sample_count_match = int(out_info.frames) == expected_frames

        receipt = MasterReceipt(
            schema_version=SCHEMA_VERSION,
            profile=target_profile.name,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            stems_metrics=stems_metrics,
            output_wav=str(out_path),
            sample_count_match=sample_count_match,
            sample_rate=int(out_info.samplerate),
        )
        validate_against_contract(receipt.model_dump(mode="json"), "MasterReceipt")
        return receipt

    @staticmethod
    def _remix_stems(stems: dict[str, np.ndarray], expected_frames: int) -> np.ndarray:
        """Sum processed stems into a stereo mix of exact length expected_frames."""
        mixed = np.zeros((expected_frames, 2), dtype=np.float64)
        for name in STEM_NAMES:
            stem = stems[name]
            stem_2d = stem[:, np.newaxis] if stem.ndim == 1 else stem
            if stem_2d.shape[1] == 1:
                stem_2d = np.repeat(stem_2d, 2, axis=1)
            mixed += match_sample_count(stem_2d, expected_frames)
        return mixed
