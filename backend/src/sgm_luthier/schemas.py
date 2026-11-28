"""Strict Pydantic v2 schemas and JSON Schema Draft 2020-12 contract validation."""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION: Literal["1.0.0"] = "1.0.0"
CONTRACTS_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "contracts" / "schemas.json"


class _StrictContractModel(BaseModel):
    """Base model enforcing strict types, no extra properties, and finite numbers."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class JobRequest(_StrictContractModel):
    """Asynchronous job request dispatched from REAPER to the Python DSP worker."""

    job_id: str = Field(min_length=1)
    op: Literal["audit", "split", "master"]
    input_wav: str = Field(min_length=1)
    output_dir: str = Field(min_length=1)
    profile: str | None
    sample_rate: int = Field(ge=8000, le=384000)
    channels: int = Field(ge=1, le=64)
    slice_start_sec: float = Field(ge=0.0)
    slice_len_sec: float | None = Field(default=None, gt=0.0)
    true_peak_ceiling_dbtp: float = Field(ge=-24.0, le=0.0)
    target_lufs: float = Field(ge=-60.0, le=0.0)


class JobStatus(_StrictContractModel):
    """Atomic status heartbeat written by the worker and polled by REAPER."""

    job_id: str = Field(min_length=1)
    state: Literal["queued", "running", "done", "failed", "cancelled"]
    progress_pct: float = Field(ge=0.0, le=100.0)
    stage: str
    pid: int | None = Field(default=None, ge=1)
    heartbeat_ts: float = Field(ge=0.0)
    outputs: dict[str, Any]
    error: str | None


class HardClipEvent(_StrictContractModel):
    """Sample-accurate flat-top hard clipping burst event."""

    time_sec: float = Field(ge=0.0)
    duration_ms: float = Field(gt=0.0)
    channel: int = Field(ge=0)


class AuditReceipt(_StrictContractModel):
    """Deterministic audio QC audit receipt."""

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    lufs_i: float | None
    lufs_s_max: float | None
    true_peak_dbtp: float
    sample_peak_dbfs: float
    dc_offset: float
    noise_floor_p10_db: float
    float_overs_count: int = Field(ge=0)
    hard_clip_events: list[HardClipEvent]
    acceptable: bool
    rejection_reasons: list[str]

    @model_validator(mode="after")
    def _validate_acceptance_invariant(self) -> AuditReceipt:
        expected_acceptable = len(self.rejection_reasons) == 0
        if self.acceptable != expected_acceptable:
            raise ValueError(
                "acceptable must be True if and only if rejection_reasons is empty"
            )
        return self


class MasterReceipt(_StrictContractModel):
    """Deterministic mastering pipeline receipt."""

    schema_version: Literal["1.0.0"] = SCHEMA_VERSION
    profile: str = Field(min_length=1)
    input_metrics: AuditReceipt
    output_metrics: AuditReceipt
    stems_metrics: dict[str, AuditReceipt]
    output_wav: str = Field(min_length=1)
    sample_count_match: bool
    sample_rate: int = Field(ge=8000, le=384000)


@lru_cache(maxsize=1)
def _load_contracts_schema() -> dict[str, Any]:
    if CONTRACTS_SCHEMA_PATH.is_file():
        return json.loads(CONTRACTS_SCHEMA_PATH.read_text(encoding="utf-8"))
    bundled = resources.files("sgm_luthier").joinpath("_contracts", "schemas.json")
    return json.loads(bundled.read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def _get_contract_validator(def_name: str) -> Draft202012Validator:
    root = _load_contracts_schema()
    defs = root.get("$defs", {})
    if def_name not in defs:
        raise KeyError(f"Unknown contract definition: {def_name}")
    subschema: dict[str, Any] = {
        "$schema": root["$schema"],
        "$defs": defs,
        "$ref": f"#/$defs/{def_name}",
    }
    return Draft202012Validator(subschema)


def validate_against_contract(payload: dict[str, Any], def_name: str = "AuditReceipt") -> None:
    """Validate a JSON-serializable payload strictly against contracts/schemas.json."""
    validator = _get_contract_validator(def_name)
    validator.validate(payload)
