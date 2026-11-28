"""SGM Spectral Luthier & Audio QC backend package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sgm_luthier.auditor import AudioAuditor, AuditConfig, audit_file
    from sgm_luthier.schemas import (
        SCHEMA_VERSION,
        AuditReceipt,
        HardClipEvent,
        JobRequest,
        JobStatus,
        MasterReceipt,
        validate_against_contract,
    )

__version__ = "0.1.0"

__all__ = [
    "AuditConfig",
    "AuditReceipt",
    "AudioAuditor",
    "HardClipEvent",
    "JobRequest",
    "JobStatus",
    "MasterReceipt",
    "SCHEMA_VERSION",
    "__version__",
    "audit_file",
    "validate_against_contract",
]

_AUDITOR_EXPORTS = frozenset({"AudioAuditor", "AuditConfig", "audit_file"})
_SCHEMA_EXPORTS = frozenset(
    {
        "AuditReceipt",
        "HardClipEvent",
        "JobRequest",
        "JobStatus",
        "MasterReceipt",
        "SCHEMA_VERSION",
        "validate_against_contract",
    }
)


def __getattr__(name: str) -> Any:
    """Lazy-load submodules to avoid eager C-extension imports during package inspection."""
    if name in _AUDITOR_EXPORTS:
        from sgm_luthier import auditor

        return getattr(auditor, name)
    if name in _SCHEMA_EXPORTS:
        from sgm_luthier import schemas

        return getattr(schemas, name)
    raise AttributeError(f"module 'sgm_luthier' has no attribute {name!r}")
