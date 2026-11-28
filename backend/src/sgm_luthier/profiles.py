"""Target mastering profiles defining spectral, dynamic, and loudness goals."""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

VALID_STEM_NAMES: tuple[str, ...] = ("drums", "bass", "other", "vocals")


class StemTarget(BaseModel):
    """Target loudness, spectral, and dynamics characteristics for a single stem."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    lufs_integrated: float = Field(description="Target LUFS-I (Integrated Loudness)")
    dynamic_range: float = Field(description="Target dynamic range in dB (PLR)")
    spectral_centroid: float = Field(description="Target spectral centroid in Hz")
    eq_curve: dict[str, float] = Field(
        default_factory=dict,
        description="Target EQ curve {freq_hz: gain_db}",
    )
    compression_ratio: float | None = Field(
        default=None,
        description="Target compression ratio (e.g., 3.0 for 3:1)",
    )
    compression_threshold: float | None = Field(
        default=None,
        description="Compression threshold in dBFS",
    )


class TargetProfile(BaseModel):
    """Complete stem-aware mastering target profile for a genre or delivery spec."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, description="Profile name (e.g., 'Modern_Metal')")
    description: str = Field(description="Human-readable profile description")

    final_lufs_integrated: float = Field(
        default=-14.0,
        ge=-60.0,
        le=0.0,
        description="Final master LUFS-I target",
    )
    final_lufs_short_term: float = Field(
        default=-11.0,
        ge=-60.0,
        le=0.0,
        description="Final master LUFS-S target",
    )
    final_true_peak: float = Field(
        default=-1.0,
        ge=-24.0,
        le=0.0,
        description="Final true-peak ceiling in dBTP",
    )

    drums: StemTarget
    bass: StemTarget
    vocals: StemTarget
    other: StemTarget

    stem_balance: dict[str, float] = Field(
        description="Relative stem levels in dB (0.0 = reference)"
    )

    @classmethod
    def from_json(cls, path: str | Path) -> TargetProfile:
        """Load and validate a profile from a JSON file."""
        file_path = Path(path)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_json(self, path: str | Path) -> None:
        """Atomically serialize this profile to a JSON file."""
        file_path = Path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = file_path.parent / f".{file_path.stem}.{os.getpid()}.tmp.json"
        payload = json.dumps(self.model_dump(mode="json"), indent=2, allow_nan=False)
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, file_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def get_stem_target(self, stem_name: str) -> StemTarget:
        """Return the StemTarget for a canonical stem name."""
        key = stem_name.lower()
        if key not in VALID_STEM_NAMES:
            raise ValueError(
                f"Unknown stem '{stem_name}'. Expected one of: {list(VALID_STEM_NAMES)}"
            )
        return getattr(self, key)


MODERN_METAL_PROFILE = TargetProfile(
    name="Modern_Metal",
    description="Aggressive, punchy metal mastering with tight low end",
    final_lufs_integrated=-8.0,
    final_lufs_short_term=-6.0,
    final_true_peak=-0.5,
    drums=StemTarget(
        lufs_integrated=-12.0,
        dynamic_range=6.0,
        spectral_centroid=3500.0,
        eq_curve={
            "60": 2.0,
            "200": -1.5,
            "3000": 3.0,
            "8000": 2.0,
        },
        compression_ratio=6.0,
        compression_threshold=-18.0,
    ),
    bass=StemTarget(
        lufs_integrated=-14.0,
        dynamic_range=5.0,
        spectral_centroid=200.0,
        eq_curve={
            "50": 1.0,
            "100": 2.0,
            "500": -2.0,
        },
        compression_ratio=4.0,
        compression_threshold=-20.0,
    ),
    vocals=StemTarget(
        lufs_integrated=-10.0,
        dynamic_range=8.0,
        spectral_centroid=2000.0,
        eq_curve={
            "200": -2.0,
            "1000": 1.0,
            "4000": 2.5,
            "10000": 1.5,
        },
        compression_ratio=5.0,
        compression_threshold=-15.0,
    ),
    other=StemTarget(
        lufs_integrated=-16.0,
        dynamic_range=7.0,
        spectral_centroid=1500.0,
        eq_curve={
            "250": -1.0,
            "2000": 1.0,
            "5000": 0.5,
        },
        compression_ratio=3.0,
        compression_threshold=-18.0,
    ),
    stem_balance={
        "drums": 0.0,
        "bass": -2.0,
        "vocals": 2.0,
        "other": -1.0,
    },
)


CINEMATIC_POP_PROFILE = TargetProfile(
    name="Cinematic_Pop",
    description="Wide, dynamic pop mastering with lush vocals",
    final_lufs_integrated=-11.0,
    final_lufs_short_term=-9.0,
    final_true_peak=-1.0,
    drums=StemTarget(
        lufs_integrated=-14.0,
        dynamic_range=10.0,
        spectral_centroid=2500.0,
        eq_curve={
            "80": 1.0,
            "200": -0.5,
            "3000": 1.5,
            "10000": 2.0,
        },
        compression_ratio=3.0,
        compression_threshold=-20.0,
    ),
    bass=StemTarget(
        lufs_integrated=-16.0,
        dynamic_range=8.0,
        spectral_centroid=150.0,
        eq_curve={
            "40": 0.5,
            "80": 1.5,
            "200": -1.0,
        },
        compression_ratio=3.0,
        compression_threshold=-22.0,
    ),
    vocals=StemTarget(
        lufs_integrated=-9.0,
        dynamic_range=12.0,
        spectral_centroid=2500.0,
        eq_curve={
            "150": -1.5,
            "1000": 0.5,
            "3000": 2.0,
            "8000": 1.5,
            "12000": 1.0,
        },
        compression_ratio=2.5,
        compression_threshold=-18.0,
    ),
    other=StemTarget(
        lufs_integrated=-18.0,
        dynamic_range=10.0,
        spectral_centroid=1000.0,
        eq_curve={
            "500": 0.5,
            "2000": 0.0,
            "8000": 1.0,
        },
        compression_ratio=2.0,
        compression_threshold=-20.0,
    ),
    stem_balance={
        "drums": -1.0,
        "bass": -3.0,
        "vocals": 3.0,
        "other": -2.0,
    },
)


STREAMING_CLEAN_PROFILE = TargetProfile(
    name="Streaming_Clean",
    description="Transparent streaming master (-14 LUFS, -1.0 dBTP) preserving dynamics",
    final_lufs_integrated=-14.0,
    final_lufs_short_term=-11.5,
    final_true_peak=-1.0,
    drums=StemTarget(
        lufs_integrated=-17.0,
        dynamic_range=10.0,
        spectral_centroid=2400.0,
        eq_curve={
            "65": 0.5,
            "250": -0.5,
            "3500": 0.8,
        },
        compression_ratio=2.2,
        compression_threshold=-20.0,
    ),
    bass=StemTarget(
        lufs_integrated=-18.0,
        dynamic_range=8.0,
        spectral_centroid=160.0,
        eq_curve={
            "55": 0.5,
            "350": -0.8,
        },
        compression_ratio=2.5,
        compression_threshold=-22.0,
    ),
    vocals=StemTarget(
        lufs_integrated=-15.0,
        dynamic_range=11.0,
        spectral_centroid=2200.0,
        eq_curve={
            "160": -0.8,
            "3000": 1.0,
            "10000": 0.8,
        },
        compression_ratio=2.0,
        compression_threshold=-19.0,
    ),
    other=StemTarget(
        lufs_integrated=-19.0,
        dynamic_range=10.0,
        spectral_centroid=1400.0,
        eq_curve={
            "300": -0.5,
            "5000": 0.5,
        },
        compression_ratio=1.8,
        compression_threshold=-20.0,
    ),
    stem_balance={
        "drums": 0.0,
        "bass": -0.5,
        "vocals": 1.0,
        "other": -0.5,
    },
)


PROFILE_REGISTRY: dict[str, TargetProfile] = {
    "Modern_Metal": MODERN_METAL_PROFILE,
    "Cinematic_Pop": CINEMATIC_POP_PROFILE,
    "Streaming_Clean": STREAMING_CLEAN_PROFILE,
}


def get_profile(name: str) -> TargetProfile:
    """Look up a predefined mastering profile by name."""
    if name in PROFILE_REGISTRY:
        return PROFILE_REGISTRY[name]
    lowered = name.lower()
    for reg_name, profile in PROFILE_REGISTRY.items():
        if reg_name.lower() == lowered:
            return profile
    raise ValueError(
        f"Profile '{name}' not found. Available profiles: {list(PROFILE_REGISTRY.keys())}"
    )


def list_profiles() -> list[str]:
    """List all predefined mastering profile names."""
    return list(PROFILE_REGISTRY.keys())
