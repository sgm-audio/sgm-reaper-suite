"""Non-blocking job runner with atomic status heartbeats, cancellation, and redacted logs."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import signal
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Literal

import soundfile as sf

from sgm_luthier.analyzer import StemAnalyzer
from sgm_luthier.auditor import AudioAuditor
from sgm_luthier.limiter import TransparentLimiter
from sgm_luthier.profiles import get_profile
from sgm_luthier.rebalancer import RebalanceConfig, StemRebalancer
from sgm_luthier.schemas import (
    SCHEMA_VERSION,
    AuditReceipt,
    JobRequest,
    JobStatus,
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
from sgm_luthier.stem_master import MultichannelPolicy, StemMaster

DEFAULT_HEARTBEAT_INTERVAL_SEC: float = 1.0
MAX_HEARTBEAT_INTERVAL_SEC: float = 2.0
MIN_HEARTBEAT_INTERVAL_SEC: float = 0.05
LOG_FILENAME: str = "sgm_luthier.log"
LOG_MAX_BYTES: int = 5 * 1024 * 1024
LOG_BACKUP_COUNT: int = 3

_BEARER_PATTERN = re.compile(r"(?i)\b(Bearer)\s+([A-Za-z0-9._~+/=-]+)")
_KV_SECRET_PATTERN = re.compile(
    r'(?i)(["\']?(?:SGM_API_KEY|api[_-]?key|access[_-]?token|auth[_-]?token|'
    r'secret[_-]?key|token|secret|password)["\']?\s*[:=]\s*["\']?)([^"\'\s,;}\]]+)(["\']?)'
)


class JobCancelledError(RuntimeError):
    """Raised when a job is cancelled via cancel.flag or OS termination signal."""


def redact_secrets(text: str) -> str:
    """Redact API keys, Bearer tokens, and configured SGM_API_KEY values from log strings."""
    redacted = _BEARER_PATTERN.sub(r"\1 [REDACTED]", text)
    redacted = _KV_SECRET_PATTERN.sub(r"\1[REDACTED]\3", redacted)
    env_key = os.environ.get("SGM_API_KEY", "").strip()
    if len(env_key) >= 4 and env_key in redacted:
        redacted = redacted.replace(env_key, "[REDACTED]")
    return redacted


class SecretRedactingFilter(logging.Filter):
    """Logging filter that strips API keys and Bearer tokens before writing diagnostics."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered)
        record.args = ()
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        return True


def resolve_log_dir(log_dir: str | Path | None = None, job_dir: str | Path | None = None) -> Path:
    """Resolve the diagnostics log directory cleanly across Linux, macOS, and Windows."""
    if log_dir is not None:
        return Path(log_dir)
    env_dir = os.environ.get("SGM_LOG_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if job_dir is not None:
        return Path(job_dir) / "logs"
    return Path(tempfile.gettempdir()) / "sgm_luthier_logs"


def configure_logging(
    log_dir: str | Path | None = None,
    *,
    job_dir: str | Path | None = None,
    logger_name: str = "sgm_luthier",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure rotating UTF-8 file diagnostics with automatic secret redaction."""
    target_dir = resolve_log_dir(log_dir=log_dir, job_dir=job_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = (target_dir / LOG_FILENAME).resolve()

    target_logger = logging.getLogger(logger_name)
    target_logger.setLevel(level)

    redactor = SecretRedactingFilter()
    has_redactor = any(isinstance(f, SecretRedactingFilter) for f in target_logger.filters)
    if not has_redactor:
        target_logger.addFilter(redactor)

    for existing in target_logger.handlers:
        if isinstance(existing, RotatingFileHandler):
            existing_path = Path(existing.baseFilename).resolve()
            if existing_path == log_file:
                return target_logger

    handler = RotatingFileHandler(
        filename=str(log_file),
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | pid=%(process)d | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    handler.addFilter(SecretRedactingFilter())
    target_logger.addHandler(handler)
    return target_logger


def close_logging_for_dir(
    log_dir: str | Path,
    *,
    logger_name: str = "sgm_luthier",
) -> None:
    """Detach and close any RotatingFileHandler bound to log_dir/sgm_luthier.log."""
    target_file = (Path(log_dir) / LOG_FILENAME).resolve()
    target_logger = logging.getLogger(logger_name)
    for handler in list(target_logger.handlers):
        if isinstance(handler, RotatingFileHandler):
            if Path(handler.baseFilename).resolve() == target_file:
                target_logger.removeHandler(handler)
                handler.flush()
                handler.close()


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write UTF-8 JSON to disk via sibling .tmp file, fsync, and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    tmp_path = target.parent / f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


class CancellationToken:
    """Coordinates cancellation via <job-dir>/cancel.flag and OS SIGTERM/SIGINT signals."""

    def __init__(self, job_dir: str | Path) -> None:
        self._job_dir = Path(job_dir)
        self._flag_path = self._job_dir / "cancel.flag"
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str | None = None

    @property
    def flag_path(self) -> Path:
        return self._flag_path

    @property
    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        if self._flag_path.exists():
            self.request_cancel("cancel.flag detected")
            return True
        return False

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def request_cancel(self, reason: str = "Cancellation requested") -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
            self._event.set()

    def check(self) -> None:
        """Raise JobCancelledError immediately if cancellation has been requested."""
        if self.is_cancelled:
            raise JobCancelledError(self.reason or "Job cancelled")

    @contextlib.contextmanager
    def install_signal_handlers(self) -> Iterator[None]:
        """Install SIGTERM/SIGINT handlers when running on the main thread."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return

        def _handle_signal(signum: int, _frame: Any) -> None:
            sig_name = (
                signal.Signals(signum).name
                if signum in signal.Signals._value2member_map_
                else str(signum)
            )
            self.request_cancel(f"Received signal {sig_name}")

        prev_handlers: dict[int, Any] = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (OSError, ValueError):
                continue

        try:
            yield
        finally:
            for sig, prev in prev_handlers.items():
                try:
                    signal.signal(sig, prev)
                except (OSError, ValueError):
                    continue


class StatusReporter:
    """Thread-safe atomic JobStatus writer with background heartbeat thread (<=2s cadence)."""

    def __init__(
        self,
        job_id: str,
        job_dir: str | Path,
        *,
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        on_status: Callable[[JobStatus], None] | None = None,
    ) -> None:
        if not job_id:
            raise ValueError("job_id must be non-empty")
        clamped = min(
            MAX_HEARTBEAT_INTERVAL_SEC,
            max(MIN_HEARTBEAT_INTERVAL_SEC, float(heartbeat_interval_sec)),
        )
        self._job_id = job_id
        self._job_dir = Path(job_dir)
        self._job_dir.mkdir(parents=True, exist_ok=True)
        self._status_path = self._job_dir / "status.json"
        self._heartbeat_interval_sec = clamped
        self._on_status = on_status

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._pid = os.getpid()
        self._state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
        self._progress_pct: float = 0.0
        self._stage: str = "queued"
        self._outputs: dict[str, Any] = {}
        self._error: str | None = None
        self._last_status: JobStatus | None = None

    @property
    def status_path(self) -> Path:
        return self._status_path

    @property
    def last_status(self) -> JobStatus | None:
        with self._lock:
            return self._last_status

    def _emit_locked(self) -> JobStatus:
        status = JobStatus(
            job_id=self._job_id,
            state=self._state,
            progress_pct=float(self._progress_pct),
            stage=self._stage,
            pid=self._pid,
            heartbeat_ts=float(time.time()),
            outputs=dict(self._outputs),
            error=self._error,
        )
        payload = status.model_dump(mode="json")
        validate_against_contract(payload, "JobStatus")
        atomic_write_json(self._status_path, payload)
        self._last_status = status
        return status

    def update(
        self,
        *,
        state: Literal["queued", "running", "done", "failed", "cancelled"] | None = None,
        progress_pct: float | None = None,
        stage: str | None = None,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> JobStatus:
        """Update job state fields and atomically write status.json."""
        with self._lock:
            if state is not None:
                self._state = state
            if progress_pct is not None:
                self._progress_pct = max(0.0, min(100.0, float(progress_pct)))
            if stage is not None:
                self._stage = stage
            if outputs is not None:
                self._outputs = dict(outputs)
            if state is not None and state != "failed" and error is None:
                self._error = None
            elif error is not None:
                self._error = redact_secrets(error)
            status = self._emit_locked()

        if self._on_status is not None:
            self._on_status(status)
        return status

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._heartbeat_interval_sec):
            with self._lock:
                if self._state not in ("queued", "running"):
                    return
                self._emit_locked()

    def start_heartbeat(self) -> None:
        """Start the background heartbeat daemon thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"sgm-heartbeat-{self._job_id}",
                daemon=True,
            )
            self._thread.start()

    def stop_heartbeat(self) -> None:
        """Stop the background heartbeat thread cleanly before writing terminal status."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=self._heartbeat_interval_sec + 1.0)
        self._thread = None


@dataclass(frozen=True)
class JobRunResult:
    """Final outcome returned by JobRunner.execute."""

    status: JobStatus
    status_path: Path
    receipt_path: Path | None
    exit_code: int


def load_job_request(request_path: str | Path) -> JobRequest:
    """Load and strictly contract-validate a JobRequest from UTF-8 JSON."""
    path = Path(request_path)
    if not path.exists():
        raise FileNotFoundError(f"Job request file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("JobRequest JSON must be an object")

    normalized = dict(raw)
    for float_field in (
        "slice_start_sec",
        "slice_len_sec",
        "true_peak_ceiling_dbtp",
        "target_lufs",
    ):
        val = normalized.get(float_field)
        if isinstance(val, int) and not isinstance(val, bool):
            normalized[float_field] = float(val)

    request = JobRequest.model_validate(normalized)
    validate_against_contract(request.model_dump(mode="json"), "JobRequest")
    return request


def build_job_request(
    *,
    op: Literal["audit", "split", "master"],
    input_wav: str | Path,
    output_dir: str | Path,
    job_id: str | None = None,
    profile: str | None = None,
    slice_start_sec: float = 0.0,
    slice_len_sec: float | None = None,
    true_peak_ceiling_dbtp: float | None = None,
    target_lufs: float | None = None,
) -> JobRequest:
    """Construct a contract-validated JobRequest by inspecting the real input WAV metadata."""
    in_path = Path(input_wav)
    if not in_path.exists():
        raise FileNotFoundError(f"Input WAV file not found: {in_path}")

    info = sf.info(str(in_path))
    resolved_profile: str | None = profile
    default_lufs = -14.0
    default_ceiling = -1.0

    if op == "master":
        resolved_profile = profile or "Streaming_Clean"
        prof_obj = get_profile(resolved_profile)
        resolved_profile = prof_obj.name
        default_lufs = float(prof_obj.final_lufs_integrated)
        default_ceiling = float(prof_obj.final_true_peak)

    request = JobRequest(
        job_id=job_id or f"{op}-{uuid.uuid4().hex[:12]}",
        op=op,
        input_wav=str(in_path),
        output_dir=str(Path(output_dir)),
        profile=resolved_profile,
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        slice_start_sec=float(slice_start_sec),
        slice_len_sec=float(slice_len_sec) if slice_len_sec is not None else None,
        true_peak_ceiling_dbtp=float(
            true_peak_ceiling_dbtp if true_peak_ceiling_dbtp is not None else default_ceiling
        ),
        target_lufs=float(target_lufs if target_lufs is not None else default_lufs),
    )
    validate_against_contract(request.model_dump(mode="json"), "JobRequest")
    return request


class JobRunner:
    """Executes audit, split, and master jobs with atomic status updates and cancellation."""

    def __init__(
        self,
        job_dir: str | Path,
        *,
        log_dir: str | Path | None = None,
        separator: SeparatorBackend = "demucs",
        device: str = "auto",
        demucs_model: str = "htdemucs",
        multichannel_policy: MultichannelPolicy = "downmix",
        multiband_limiting: bool = False,
        export_stems: bool = False,
        subtype: str = "PCM_24",
        heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
        on_status: Callable[[JobStatus], None] | None = None,
    ) -> None:
        self.job_dir = Path(job_dir)
        self.log_dir = log_dir
        self.separator: SeparatorBackend = separator
        self.device = device
        self.demucs_model = demucs_model
        self.multichannel_policy: MultichannelPolicy = multichannel_policy
        self.multiband_limiting = multiband_limiting
        self.export_stems = export_stems
        self.subtype = subtype
        self.heartbeat_interval_sec = heartbeat_interval_sec
        self.on_status = on_status

    def execute(self, request: JobRequest) -> JobRunResult:
        """Run a validated JobRequest to completion, cancellation, or error."""
        validate_against_contract(request.model_dump(mode="json"), "JobRequest")
        self.job_dir.mkdir(parents=True, exist_ok=True)
        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        resolved_log_dir = resolve_log_dir(log_dir=self.log_dir, job_dir=self.job_dir)
        is_per_job_log = resolved_log_dir.resolve().is_relative_to(self.job_dir.resolve())
        logger = configure_logging(log_dir=resolved_log_dir, job_dir=self.job_dir)
        logger.info(
            "Starting job_id=%s op=%s input=%s job_dir=%s",
            request.job_id,
            request.op,
            request.input_wav,
            str(self.job_dir),
        )

        cancel_token = CancellationToken(self.job_dir)
        reporter = StatusReporter(
            job_id=request.job_id,
            job_dir=self.job_dir,
            heartbeat_interval_sec=self.heartbeat_interval_sec,
            on_status=self.on_status,
        )
        reporter.update(state="queued", progress_pct=0.0, stage="queued", outputs={}, error=None)
        reporter.start_heartbeat()

        receipt_path: Path | None = None
        try:
            with cancel_token.install_signal_handlers():
                cancel_token.check()
                if request.op == "audit":
                    outputs, receipt_path = self._run_audit(request, reporter, cancel_token)
                elif request.op == "split":
                    outputs, receipt_path = self._run_split(request, reporter, cancel_token)
                elif request.op == "master":
                    outputs, receipt_path = self._run_master(request, reporter, cancel_token)
                else:
                    raise ValueError(f"Unsupported operation: {request.op}")

            reporter.stop_heartbeat()
            logger.info("Completed job_id=%s op=%s state=done", request.job_id, request.op)
            if is_per_job_log:
                close_logging_for_dir(resolved_log_dir)
            final_status = reporter.update(
                state="done",
                progress_pct=100.0,
                stage="done",
                outputs=outputs,
                error=None,
            )
            return JobRunResult(
                status=final_status,
                status_path=reporter.status_path,
                receipt_path=receipt_path,
                exit_code=0,
            )
        except JobCancelledError as exc:
            reporter.stop_heartbeat()
            logger.warning("Cancelled job_id=%s reason=%s", request.job_id, str(exc))
            if is_per_job_log:
                close_logging_for_dir(resolved_log_dir)
            cancelled_status = reporter.update(
                state="cancelled",
                stage="cancelled",
                error=None,
            )
            return JobRunResult(
                status=cancelled_status,
                status_path=reporter.status_path,
                receipt_path=None,
                exit_code=130,
            )
        except Exception as exc:
            reporter.stop_heartbeat()
            safe_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
            logger.exception(
                "Failed job_id=%s op=%s error=%s",
                request.job_id,
                request.op,
                safe_msg,
            )
            if is_per_job_log:
                close_logging_for_dir(resolved_log_dir)
            failed_status = reporter.update(
                state="failed",
                stage="failed",
                error=safe_msg,
            )
            return JobRunResult(
                status=failed_status,
                status_path=reporter.status_path,
                receipt_path=None,
                exit_code=1,
            )
        finally:
            if is_per_job_log:
                close_logging_for_dir(resolved_log_dir)

    def _run_audit(
        self,
        request: JobRequest,
        reporter: StatusReporter,
        cancel_token: CancellationToken,
    ) -> tuple[dict[str, Any], Path]:
        cancel_token.check()
        reporter.update(state="running", progress_pct=10.0, stage="loading_audio")

        in_path = Path(request.input_wav)
        if not in_path.exists():
            raise FileNotFoundError(f"Input WAV file not found: {in_path}")

        in_info = sf.info(str(in_path))
        is_float_input = in_info.subtype in {"FLOAT", "DOUBLE"}
        raw_audio, sr = sf.read(str(in_path), always_2d=True, dtype="float64")
        audio_slice = extract_audio_slice(
            audio=raw_audio,
            sample_rate=sr,
            slice_start_sec=request.slice_start_sec,
            slice_len_sec=request.slice_len_sec,
        )

        cancel_token.check()
        reporter.update(progress_pct=50.0, stage="auditing_audio")
        auditor = AudioAuditor()
        receipt: AuditReceipt = auditor.audit_array(
            audio=audio_slice,
            sr=sr,
            is_floating_point=is_float_input,
        )

        cancel_token.check()
        reporter.update(progress_pct=90.0, stage="writing_receipt")
        receipt_payload = receipt.model_dump(mode="json")
        validate_against_contract(receipt_payload, "AuditReceipt")
        receipt_path = atomic_write_json(self.job_dir / "receipt.json", receipt_payload)

        outputs: dict[str, Any] = {
            "receipt_json": str(receipt_path),
            "acceptable": receipt.acceptable,
            "files": [receipt_path.name],
        }
        return outputs, receipt_path

    def _run_split(
        self,
        request: JobRequest,
        reporter: StatusReporter,
        cancel_token: CancellationToken,
    ) -> tuple[dict[str, Any], Path]:
        cancel_token.check()
        reporter.update(state="running", progress_pct=10.0, stage="loading_audio")

        in_path = Path(request.input_wav)
        if not in_path.exists():
            raise FileNotFoundError(f"Input WAV file not found: {in_path}")

        raw_audio, sr = sf.read(str(in_path), always_2d=True, dtype="float64")
        audio_slice = extract_audio_slice(
            audio=raw_audio,
            sample_rate=sr,
            slice_start_sec=request.slice_start_sec,
            slice_len_sec=request.slice_len_sec,
        )
        input_frames = int(audio_slice.shape[0])

        cancel_token.check()
        reporter.update(progress_pct=30.0, stage="separating_stems")
        splitter = StemSplitter(
            model_name=self.demucs_model,
            device=self.device,
            separator=self.separator,
        )
        stems = splitter.separate_array(
            audio_slice,
            sample_rate=sr,
            multichannel_policy=self.multichannel_policy,
        )

        cancel_token.check()
        reporter.update(progress_pct=70.0, stage="exporting_stems")
        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        auditor = AudioAuditor()
        stem_paths: dict[str, str] = {}
        stems_metrics: dict[str, dict[str, Any]] = {}
        exported_files: list[str] = []

        for idx, name in enumerate(STEM_NAMES):
            cancel_token.check()
            stem_out = atomic_write_wav(
                out_dir / f"stem_{name}.wav",
                stems[name],
                sample_rate=sr,
                subtype=self.subtype,
            )
            stem_paths[name] = str(stem_out)
            exported_files.append(stem_out.name)
            stem_audit = auditor.audit(stem_out).model_dump(mode="json")
            validate_against_contract(stem_audit, "AuditReceipt")
            stems_metrics[name] = stem_audit
            reporter.update(progress_pct=70.0 + (idx + 1) * 5.0, stage=f"exported_{name}")

        cancel_token.check()
        reporter.update(progress_pct=92.0, stage="writing_receipt")
        split_receipt: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "op": "split",
            "sample_rate": int(sr),
            "input_frames": input_frames,
            "stems": stem_paths,
            "stems_metrics": stems_metrics,
        }
        receipt_path = atomic_write_json(self.job_dir / "receipt.json", split_receipt)
        exported_files.append(receipt_path.name)

        outputs: dict[str, Any] = {
            "receipt_json": str(receipt_path),
            "stems": stem_paths,
            "sample_rate": int(sr),
            "input_frames": input_frames,
            "files": exported_files,
        }
        return outputs, receipt_path

    def _run_master(
        self,
        request: JobRequest,
        reporter: StatusReporter,
        cancel_token: CancellationToken,
    ) -> tuple[dict[str, Any], Path]:
        cancel_token.check()
        reporter.update(state="running", progress_pct=5.0, stage="loading_audio")

        in_path = Path(request.input_wav)
        if not in_path.exists():
            raise FileNotFoundError(f"Input WAV file not found: {in_path}")

        target_profile = get_profile(request.profile or "Streaming_Clean")
        in_info = sf.info(str(in_path))
        is_float_input = in_info.subtype in {"FLOAT", "DOUBLE"}
        raw_audio, sr = sf.read(str(in_path), always_2d=True, dtype="float64")
        audio_slice = extract_audio_slice(
            audio=raw_audio,
            sample_rate=sr,
            slice_start_sec=request.slice_start_sec,
            slice_len_sec=request.slice_len_sec,
        )
        expected_frames = int(audio_slice.shape[0])

        cancel_token.check()
        reporter.update(progress_pct=15.0, stage="auditing_input")
        auditor = AudioAuditor()
        input_metrics = auditor.audit_array(
            audio_slice,
            sr=sr,
            is_floating_point=is_float_input,
        )

        cancel_token.check()
        reporter.update(progress_pct=25.0, stage="separating_stems")
        stereo_audio = prepare_stereo_input(
            audio_slice,
            multichannel_policy=self.multichannel_policy,
        )
        splitter = StemSplitter(
            model_name=self.demucs_model,
            device=self.device,
            separator=self.separator,
        )
        stems = splitter.separate_array(
            stereo_audio,
            sample_rate=sr,
            multichannel_policy=self.multichannel_policy,
        )

        cancel_token.check()
        reporter.update(progress_pct=55.0, stage="analyzing_stems")
        analyzer = StemAnalyzer(sample_rate=sr)
        analyses = analyzer.analyze_all_stems(stems)
        stems_metrics: dict[str, AuditReceipt] = {
            name: auditor.audit_array(stems[name], sr=sr, is_floating_point=True)
            for name in STEM_NAMES
        }

        out_dir = Path(request.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exported_files: list[str] = []
        stem_paths: dict[str, str] = {}
        if self.export_stems:
            for name in STEM_NAMES:
                cancel_token.check()
                stem_out = atomic_write_wav(
                    out_dir / f"stem_{name}.wav",
                    stems[name],
                    sample_rate=sr,
                    subtype=self.subtype,
                )
                stem_paths[name] = str(stem_out)
                exported_files.append(stem_out.name)

        cancel_token.check()
        reporter.update(progress_pct=70.0, stage="rebalancing_stems")
        targets = {name: target_profile.get_stem_target(name) for name in STEM_NAMES}
        rebalancer = StemRebalancer(sample_rate=sr, config=RebalanceConfig())
        processed_stems = rebalancer.rebalance_all_stems(
            stems=stems,
            analyses=analyses,
            targets=targets,
            balance_gains=target_profile.stem_balance,
        )
        master_mix = StemMaster._remix_stems(processed_stems, expected_frames)

        cancel_token.check()
        reporter.update(progress_pct=85.0, stage="limiting_master")
        limiter = TransparentLimiter(
            sample_rate=sr,
            target_lufs=float(request.target_lufs),
            true_peak_ceiling=float(request.true_peak_ceiling_dbtp),
        )
        if self.multiband_limiting:
            final_master = limiter.process_with_multiband(master_mix, bands=3)
        else:
            final_master = limiter.process(master_mix)
        final_master = match_sample_count(final_master, expected_frames)

        cancel_token.check()
        reporter.update(progress_pct=92.0, stage="exporting_master")
        out_wav_path = atomic_write_wav(
            out_dir / "master.wav",
            final_master,
            sample_rate=sr,
            subtype=self.subtype,
        )
        exported_files.append(out_wav_path.name)

        out_info = sf.info(str(out_wav_path))
        output_metrics = auditor.audit(out_wav_path)
        sample_count_match = int(out_info.frames) == expected_frames

        receipt = MasterReceipt(
            schema_version=SCHEMA_VERSION,
            profile=target_profile.name,
            input_metrics=input_metrics,
            output_metrics=output_metrics,
            stems_metrics=stems_metrics,
            output_wav=str(out_wav_path),
            sample_count_match=sample_count_match,
            sample_rate=int(out_info.samplerate),
        )
        receipt_payload = receipt.model_dump(mode="json")
        validate_against_contract(receipt_payload, "MasterReceipt")

        cancel_token.check()
        reporter.update(progress_pct=96.0, stage="writing_receipt")
        receipt_path = atomic_write_json(self.job_dir / "receipt.json", receipt_payload)
        exported_files.append(receipt_path.name)

        outputs: dict[str, Any] = {
            "output_wav": str(out_wav_path),
            "receipt_json": str(receipt_path),
            "sample_count_match": sample_count_match,
            "sample_rate": int(out_info.samplerate),
            "files": exported_files,
        }
        if stem_paths:
            outputs["stems"] = stem_paths
        return outputs, receipt_path


def run_job(
    request: JobRequest,
    *,
    job_dir: str | Path | None = None,
    log_dir: str | Path | None = None,
    separator: SeparatorBackend = "demucs",
    device: str = "auto",
    demucs_model: str = "htdemucs",
    multichannel_policy: MultichannelPolicy = "downmix",
    multiband_limiting: bool = False,
    export_stems: bool = False,
    subtype: str = "PCM_24",
    heartbeat_interval_sec: float = DEFAULT_HEARTBEAT_INTERVAL_SEC,
    on_status: Callable[[JobStatus], None] | None = None,
) -> JobRunResult:
    """Convenience entry point to run a validated JobRequest in a JobRunner."""
    effective_job_dir = Path(job_dir) if job_dir is not None else Path(request.output_dir)
    runner = JobRunner(
        job_dir=effective_job_dir,
        log_dir=log_dir,
        separator=separator,
        device=device,
        demucs_model=demucs_model,
        multichannel_policy=multichannel_policy,
        multiband_limiting=multiband_limiting,
        export_stems=export_stems,
        subtype=subtype,
        heartbeat_interval_sec=heartbeat_interval_sec,
        on_status=on_status,
    )
    return runner.execute(request)
