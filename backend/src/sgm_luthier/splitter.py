"""Hardened stem separation with Demucs, silence guard, SR/length parity, and atomic IO."""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

# Ensure MPS fallback is enabled before any PyTorch MPS operation is invoked.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import soundfile as sf
from scipy import signal as sp_signal

logger = logging.getLogger(__name__)

DEMUCS_SAMPLE_RATE: int = 44100
STEM_NAMES: tuple[str, ...] = ("drums", "bass", "other", "vocals")
SILENCE_STD_EPS: float = 1e-12

SeparatorBackend = Literal["demucs", "band_split_test"]


@dataclass(frozen=True)
class SplitResult:
    """Result returned by StemSplitter.separate_file."""

    stems: dict[str, np.ndarray]
    sample_rate: int
    input_frames: int
    stem_paths: dict[str, Path]


def select_device(requested: str = "auto") -> str:
    """Select inference device with priority cuda > mps > cpu and MPS fallback enabled."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if requested != "auto":
        return requested

    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return "mps"
    return "cpu"


def atomic_write_wav(
    path: str | Path,
    audio: np.ndarray,
    sample_rate: int,
    subtype: str = "PCM_24",
) -> Path:
    """Write a WAV file atomically via a sibling .tmp.wav file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".{target.stem}.{os.getpid()}.tmp.wav"
    data = np.asarray(audio, dtype=np.float64)
    if not np.all(np.isfinite(data)):
        data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)

    try:
        sf.write(str(tmp_path), data, int(sample_rate), subtype=subtype, format="WAV")
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def match_sample_count(audio: np.ndarray, target_samples: int) -> np.ndarray:
    """Trim or zero-pad a 2D audio array along axis 0 to match target_samples exactly."""
    current = int(audio.shape[0])
    if current == target_samples:
        return audio
    if current > target_samples:
        return audio[:target_samples].copy()
    pad_len = target_samples - current
    pad_shape = (pad_len, audio.shape[1]) if audio.ndim == 2 else (pad_len,)
    return np.concatenate([audio, np.zeros(pad_shape, dtype=audio.dtype)], axis=0)


def resample_exact(
    audio: np.ndarray,
    orig_sr: int,
    target_sr: int,
    target_samples: int | None = None,
) -> np.ndarray:
    """Deterministically resample audio via polyphase filtering with optional exact frame parity."""
    arr = np.asarray(audio, dtype=np.float64)
    if orig_sr == target_sr:
        out = arr.copy()
    else:
        g = math.gcd(int(orig_sr), int(target_sr))
        up = int(target_sr) // g
        down = int(orig_sr) // g
        out = np.asarray(sp_signal.resample_poly(arr, up, down, axis=0), dtype=np.float64)

    if target_samples is not None:
        out = match_sample_count(out, int(target_samples))
    return out


def prepare_stereo_input(
    audio: np.ndarray,
    multichannel_policy: Literal["downmix", "reject"] = "downmix",
) -> np.ndarray:
    """Convert mono, stereo, or multichannel audio into finite 2D stereo (samples, 2)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]

    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

    n_channels = int(arr.shape[1])
    if n_channels == 1:
        return np.repeat(arr, 2, axis=1)
    if n_channels == 2:
        return arr.copy()

    if multichannel_policy == "reject":
        raise ValueError(
            f"Unsupported channel count {n_channels}: expected 1 (mono) or 2 (stereo) channels."
        )

    # Equal-power deterministic fold-down to stereo
    even_channels = arr[:, 0::2]
    odd_channels = arr[:, 1::2]
    left = np.sum(even_channels, axis=1) / math.sqrt(even_channels.shape[1])
    right = np.sum(odd_channels, axis=1) / math.sqrt(odd_channels.shape[1])
    return np.column_stack([left, right])


class StemSplitter:
    """Separates audio into 4 stems (drums, bass, other, vocals) with exact SR and frame parity."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: str = "auto",
        separator: SeparatorBackend = "demucs",
        shifts: int = 1,
        overlap: float = 0.25,
    ) -> None:
        if separator not in ("demucs", "band_split_test"):
            raise ValueError(
                f"Unknown separator '{separator}'. Expected 'demucs' or 'band_split_test'."
            )
        self.model_name = model_name
        self.separator: SeparatorBackend = separator
        self.shifts = int(shifts)
        self.overlap = float(overlap)
        self.device = select_device(device) if separator == "demucs" else "cpu"
        self._model: Any = None
        self._apply_model: Any = None

    def separate_array(
        self,
        audio: np.ndarray,
        sample_rate: int,
        multichannel_policy: Literal["downmix", "reject"] = "downmix",
    ) -> dict[str, np.ndarray]:
        """Separate an array at sample_rate, returning exact-length stems at sample_rate."""
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        stereo = prepare_stereo_input(audio, multichannel_policy=multichannel_policy)
        orig_n_samples = int(stereo.shape[0])

        if orig_n_samples == 0:
            return {name: np.zeros((0, 2), dtype=np.float64) for name in STEM_NAMES}

        # Guard against digital silence or constant DC (ref.std() == 0 -> division by zero -> NaN)
        ref = np.mean(stereo, axis=1)
        ref_std = float(np.std(ref))
        if ref_std <= SILENCE_STD_EPS or float(np.max(np.abs(stereo))) <= SILENCE_STD_EPS:
            return {
                name: np.zeros((orig_n_samples, 2), dtype=np.float64) for name in STEM_NAMES
            }

        # Resample to 44.1 kHz for Demucs separation
        audio_44k = resample_exact(stereo, orig_sr=sample_rate, target_sr=DEMUCS_SAMPLE_RATE)
        n_44k = int(audio_44k.shape[0])

        ref_44k = np.mean(audio_44k, axis=1)
        mean_44k = float(np.mean(ref_44k))
        std_44k = float(np.std(ref_44k))
        if std_44k <= SILENCE_STD_EPS:
            return {
                name: np.zeros((orig_n_samples, 2), dtype=np.float64) for name in STEM_NAMES
            }

        normalized_44k = (audio_44k - mean_44k) / std_44k

        if self.separator == "band_split_test":
            stems_norm_44k = self._separate_band_split_test(normalized_44k)
        else:
            stems_norm_44k = self._separate_demucs(normalized_44k)

        # De-normalize, restore exact input sample rate and exact input sample count
        stems_restored: dict[str, np.ndarray] = {}
        for name in STEM_NAMES:
            stem_44k = match_sample_count(stems_norm_44k[name], n_44k) * std_44k
            if name == "other":
                # Preserve original mean only once across stems so sum preserves DC
                stem_44k = stem_44k + mean_44k
            restored = resample_exact(
                stem_44k,
                orig_sr=DEMUCS_SAMPLE_RATE,
                target_sr=sample_rate,
                target_samples=orig_n_samples,
            )
            if not np.all(np.isfinite(restored)):
                restored = np.nan_to_num(restored, nan=0.0, posinf=1.0, neginf=-1.0)
            stems_restored[name] = restored

        return stems_restored

    def separate_file(
        self,
        input_wav: str | Path,
        output_dir: str | Path | None = None,
        prefix: str = "stem",
        slice_start_sec: float = 0.0,
        slice_len_sec: float | None = None,
        multichannel_policy: Literal["downmix", "reject"] = "downmix",
        subtype: str = "PCM_24",
    ) -> SplitResult:
        """Load WAV, optionally slice, separate stems, and atomically export stems if requested."""
        path = Path(input_wav)
        if not path.exists():
            raise FileNotFoundError(f"Input audio file not found: {path}")

        audio, sr = sf.read(str(path), always_2d=True, dtype="float64")
        sliced = extract_audio_slice(
            audio=audio,
            sample_rate=sr,
            slice_start_sec=slice_start_sec,
            slice_len_sec=slice_len_sec,
        )
        input_frames = int(sliced.shape[0])

        stems = self.separate_array(
            sliced,
            sample_rate=sr,
            multichannel_policy=multichannel_policy,
        )

        stem_paths: dict[str, Path] = {}
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for name in STEM_NAMES:
                out_path = out_dir / f"{prefix}_{name}.wav"
                atomic_write_wav(out_path, stems[name], sample_rate=sr, subtype=subtype)
                stem_paths[name] = out_path

        return SplitResult(
            stems=stems,
            sample_rate=sr,
            input_frames=input_frames,
            stem_paths=stem_paths,
        )

    def _separate_band_split_test(self, audio_44k: np.ndarray) -> dict[str, np.ndarray]:
        """Fast deterministic 4-band crossover splitter for CI tests (perfect reconstruction)."""
        use_filtfilt = audio_44k.shape[0] > 64

        def _lowpass(sig: np.ndarray, cutoff_hz: float) -> np.ndarray:
            sos = sp_signal.butter(
                4, cutoff_hz, btype="low", fs=DEMUCS_SAMPLE_RATE, output="sos"
            )
            if use_filtfilt:
                return np.asarray(sp_signal.sosfiltfilt(sos, sig, axis=0), dtype=np.float64)
            return np.asarray(sp_signal.sosfilt(sos, sig, axis=0), dtype=np.float64)

        bass = _lowpass(audio_44k, 180.0)
        rem_after_bass = audio_44k - bass

        drums = _lowpass(rem_after_bass, 900.0)
        rem_after_drums = rem_after_bass - drums

        vocals = _lowpass(rem_after_drums, 4000.0)
        other = rem_after_drums - vocals

        return {
            "drums": drums,
            "bass": bass,
            "other": other,
            "vocals": vocals,
        }

    def _load_demucs_model(self) -> None:
        """Lazy-load Demucs neural source separation model with MPS fallback enabled."""
        if self._model is not None:
            return

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        logger.info("Loading Demucs model '%s' on device '%s'", self.model_name, self.device)
        model = get_model(self.model_name)
        model.to(self.device)
        model.eval()
        self._model = model
        self._apply_model = apply_model

    def _separate_demucs(self, audio_44k: np.ndarray) -> dict[str, np.ndarray]:
        """Run real Demucs inference on normalized 44.1 kHz stereo audio."""
        import torch

        self._load_demucs_model()

        # Shape: (batch=1, channels=2, samples)
        audio_tensor = (
            torch.from_numpy(np.ascontiguousarray(audio_44k.T, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            sources = self._apply_model(
                self._model,
                audio_tensor,
                device=self.device,
                shifts=self.shifts,
                split=True,
                overlap=self.overlap,
                progress=False,
            )

        sources_np = sources[0].detach().cpu().numpy()  # (n_stems, 2, samples)
        model_sources = tuple(getattr(self._model, "sources", STEM_NAMES))
        raw_map: dict[str, np.ndarray] = {}
        for idx, stem_name in enumerate(model_sources):
            raw_map[stem_name] = np.asarray(sources_np[idx].T, dtype=np.float64)

        stems: dict[str, np.ndarray] = {}
        for name in STEM_NAMES:
            if name in raw_map:
                stems[name] = raw_map[name]
            else:
                stems[name] = np.zeros_like(audio_44k, dtype=np.float64)
        return stems


def extract_audio_slice(
    audio: np.ndarray,
    sample_rate: int,
    slice_start_sec: float = 0.0,
    slice_len_sec: float | None = None,
) -> np.ndarray:
    """Deterministically extract [slice_start_sec, slice_start_sec + slice_len_sec] from audio."""
    if slice_start_sec < 0.0:
        raise ValueError(f"slice_start_sec must be >= 0.0, got {slice_start_sec}")
    if slice_len_sec is not None and slice_len_sec <= 0.0:
        raise ValueError(f"slice_len_sec must be > 0.0 when provided, got {slice_len_sec}")

    n_samples = int(audio.shape[0])
    start_frame = int(round(slice_start_sec * sample_rate))
    if start_frame >= n_samples and not (n_samples == 0 and start_frame == 0):
        raise ValueError(
            f"slice_start_sec={slice_start_sec}s (frame {start_frame}) exceeds audio length "
            f"({n_samples} frames at {sample_rate} Hz)"
        )

    if slice_len_sec is None:
        return audio[start_frame:].copy()

    end_frame = min(n_samples, start_frame + int(round(slice_len_sec * sample_rate)))
    if end_frame <= start_frame:
        raise ValueError("Requested slice produces zero samples")
    return audio[start_frame:end_frame].copy()
