"""Command-line interface for sgm-luthier (non-blocking REAPER Lua job execution)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

from sgm_luthier import __version__
from sgm_luthier.job_runner import (
    DEFAULT_HEARTBEAT_INTERVAL_SEC,
    JobRunner,
    build_job_request,
    configure_logging,
    load_job_request,
)
from sgm_luthier.profiles import list_profiles
from sgm_luthier.schemas import JobRequest
from sgm_luthier.splitter import SeparatorBackend, select_device
from sgm_luthier.stem_master import MultichannelPolicy


def _ensure_utf8_stdio() -> None:
    """Ensure stdout and stderr handle Unicode paths cleanly across Windows, macOS, and Linux."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue


def _collect_health() -> dict[str, Any]:
    """Gather local runtime diagnostics without loading heavy ML weights."""
    modules = (
        "numpy",
        "scipy",
        "soundfile",
        "pyloudnorm",
        "pedalboard",
        "pydantic",
        "jsonschema",
        "torch",
        "demucs",
        "fastapi",
    )
    dependencies = {mod: importlib.util.find_spec(mod) is not None for mod in modules}
    return {
        "status": "ok",
        "version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": select_device("auto"),
        "profiles": list_profiles(),
        "dependencies": dependencies,
    }


def _add_common_job_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--job-dir",
        type=str,
        default=None,
        help="Job directory for atomic status.json, cancel.flag, and receipt.json",
    )
    parser.add_argument(
        "--job-request",
        type=str,
        default=None,
        help="Path to a JobRequest JSON file matching contracts/schemas.json",
    )
    parser.add_argument(
        "--input",
        dest="input_wav",
        type=str,
        default=None,
        help="Path to input WAV audio file (when not using --job-request)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for rendered audio artifacts (defaults to --job-dir)",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="Optional explicit job identifier",
    )
    parser.add_argument(
        "--slice-start",
        type=float,
        default=0.0,
        help="Start offset in seconds (default: 0.0)",
    )
    parser.add_argument(
        "--slice-len",
        type=float,
        default=None,
        help="Optional slice length in seconds (default: full file)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Directory for rotating sgm_luthier.log diagnostics",
    )
    parser.add_argument(
        "--heartbeat-sec",
        type=float,
        default=DEFAULT_HEARTBEAT_INTERVAL_SEC,
        help="Background heartbeat interval in seconds (clamped to <=2.0s)",
    )


def _add_separation_args(parser: argparse.ArgumentParser) -> None:
    default_sep = os.environ.get("SGM_SEPARATOR", "demucs").strip() or "demucs"
    if default_sep not in ("demucs", "band_split_test"):
        default_sep = "demucs"
    parser.add_argument(
        "--separator",
        choices=("demucs", "band_split_test"),
        default=default_sep,
        help="Stem separation backend (default: demucs or SGM_SEPARATOR env var)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, mps, or cpu",
    )
    parser.add_argument(
        "--demucs-model",
        type=str,
        default="htdemucs",
        help="Demucs model name (default: htdemucs)",
    )
    parser.add_argument(
        "--multichannel-policy",
        choices=("downmix", "reject"),
        default="downmix",
        help="Policy for >2 channel inputs (default: downmix)",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level sgm-luthier CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="sgm-luthier",
        description="SGM Spectral Luthier & Audio QC CLI for REAPER Lua workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # health
    health_parser = subparsers.add_parser(
        "health",
        help="Print runtime health, device selection, profiles, and dependency status.",
    )
    health_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit compact/formatted JSON health payload to stdout",
    )
    health_parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Optional directory for rotating sgm_luthier.log diagnostics",
    )

    # audit
    audit_parser = subparsers.add_parser(
        "audit",
        help="Run deterministic BS.1770/true-peak/clipping QC audit and write receipt.json.",
    )
    _add_common_job_args(audit_parser)

    # split
    split_parser = subparsers.add_parser(
        "split",
        help="Separate audio into 4 stems (drums, bass, other, vocals) with exact SR parity.",
    )
    _add_common_job_args(split_parser)
    _add_separation_args(split_parser)

    # master
    master_parser = subparsers.add_parser(
        "master",
        help="Run full stem-aware spectral mastering pipeline and emit MasterReceipt.",
    )
    _add_common_job_args(master_parser)
    _add_separation_args(master_parser)
    master_parser.add_argument(
        "--profile",
        type=str,
        default="Streaming_Clean",
        help="Mastering profile name (e.g., Streaming_Clean, Cinematic_Pop, Modern_Metal)",
    )
    master_parser.add_argument(
        "--target-lufs",
        type=float,
        default=None,
        help="Override integrated loudness target in LUFS",
    )
    master_parser.add_argument(
        "--true-peak-ceiling",
        type=float,
        default=None,
        help="Override true-peak ceiling in dBTP (<= 0.0)",
    )
    master_parser.add_argument(
        "--multiband-limiting",
        action="store_true",
        help="Enable 3-band transparent limiting stage",
    )
    master_parser.add_argument(
        "--export-stems",
        action="store_true",
        help="Export separated stem WAV files alongside master.wav",
    )

    return parser


def _resolve_job_and_dir(
    args: argparse.Namespace,
    op: Literal["audit", "split", "master"],
) -> tuple[JobRequest, Path]:
    job_dir_arg = Path(args.job_dir) if args.job_dir else None
    request_arg = Path(args.job_request) if args.job_request else None

    if request_arg is not None:
        request = load_job_request(request_arg)
        if request.op != op:
            raise ValueError(
                f"JobRequest op='{request.op}' does not match CLI subcommand '{op}'"
            )
        effective_job_dir = job_dir_arg or Path(request.output_dir)
        return request, effective_job_dir

    if job_dir_arg is not None and not args.input_wav:
        candidate = job_dir_arg / "request.json"
        if candidate.exists():
            request = load_job_request(candidate)
            if request.op != op:
                raise ValueError(
                    f"JobRequest op='{request.op}' in {candidate} does not match '{op}'"
                )
            return request, job_dir_arg

    if not args.input_wav:
        raise ValueError(
            "Provide --job-request <request.json>, a --job-dir containing request.json, "
            "or --input <wav>."
        )

    effective_job_dir = job_dir_arg or (Path(args.output_dir) if args.output_dir else Path.cwd())
    effective_out_dir = Path(args.output_dir) if args.output_dir else effective_job_dir

    request = build_job_request(
        op=op,
        input_wav=args.input_wav,
        output_dir=effective_out_dir,
        job_id=args.job_id,
        profile=getattr(args, "profile", None) if op == "master" else None,
        slice_start_sec=args.slice_start,
        slice_len_sec=args.slice_len,
        true_peak_ceiling_dbtp=getattr(args, "true_peak_ceiling", None),
        target_lufs=getattr(args, "target_lufs", None),
    )
    return request, effective_job_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Primary console script entrypoint for `sgm-luthier`."""
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "health":
        if args.log_dir:
            configure_logging(log_dir=args.log_dir)
        payload = _collect_health()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    op = cast(Literal["audit", "split", "master"], args.command)
    try:
        request, job_dir = _resolve_job_and_dir(args, op)
    except Exception as exc:
        print(f"sgm-luthier error: {exc}", file=sys.stderr)
        return 2

    separator = cast(SeparatorBackend, getattr(args, "separator", "demucs"))
    multichannel_policy = cast(MultichannelPolicy, getattr(args, "multichannel_policy", "downmix"))
    runner = JobRunner(
        job_dir=job_dir,
        log_dir=args.log_dir,
        separator=separator,
        device=getattr(args, "device", "auto"),
        demucs_model=getattr(args, "demucs_model", "htdemucs"),
        multichannel_policy=multichannel_policy,
        multiband_limiting=bool(getattr(args, "multiband_limiting", False)),
        export_stems=bool(getattr(args, "export_stems", False)),
        heartbeat_interval_sec=float(args.heartbeat_sec),
    )
    result = runner.execute(request)
    print(json.dumps(result.status.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
