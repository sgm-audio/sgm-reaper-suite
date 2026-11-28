"""Hardened FastAPI remote GPU worker for optional audio job offloading."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import unquote

import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from sgm_luthier import __version__
from sgm_luthier.job_runner import (
    JobRunner,
    JobRunResult,
    StatusReporter,
    build_job_request,
    configure_logging,
)
from sgm_luthier.profiles import get_profile
from sgm_luthier.schemas import JobStatus, validate_against_contract
from sgm_luthier.splitter import SeparatorBackend, select_device

DEFAULT_MAX_UPLOAD_BYTES: int = 250 * 1024 * 1024  # 250 MB
DEFAULT_TTL_SECONDS: float = 24.0 * 3600.0  # 24 hours
DEFAULT_SWEEP_INTERVAL_SECONDS: float = 300.0
UPLOAD_CHUNK_SIZE: int = 64 * 1024

ALLOWED_AUDIO_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "audio/wav",
        "audio/x-wav",
        "audio/wave",
        "audio/vnd.wave",
        "application/octet-stream",
    }
)

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_WAV_MAGIC_HEADERS = (b"RIFF", b"RF64")


def _validate_job_id(job_id: str) -> str:
    """Validate job_id strictly against safe characters and reject traversal attempts."""
    if not job_id or ".." in job_id or "/" in job_id or "\\" in job_id or "\x00" in job_id:
        raise HTTPException(status_code=400, detail="Invalid job_id: path traversal forbidden")
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format")
    return job_id


def _validate_safe_filename(name: str) -> str:
    """Validate a single artifact or upload filename with strict path-traversal prevention."""
    if not name or "\x00" in name or ".." in name or "/" in name or "\\" in name:
        raise HTTPException(status_code=400, detail="Invalid filename: path traversal forbidden")
    if name.startswith(".") or Path(name).name != name:
        raise HTTPException(status_code=400, detail="Invalid filename: path traversal forbidden")
    return name


def _resolve_within_dir(base_dir: Path, filename: str) -> Path:
    """Resolve filename strictly inside base_dir, rejecting any symlink or traversal escape."""
    safe_name = _validate_safe_filename(filename)
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / safe_name).resolve()
    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise HTTPException(status_code=400, detail="Path traversal detected")
    return candidate


def _extract_bearer_token(headers: list[tuple[bytes, bytes]]) -> str | None:
    """Extract Bearer token from raw ASGI headers."""
    for key, val in headers:
        if key.lower() == b"authorization":
            try:
                decoded = val.decode("ascii").strip()
            except UnicodeDecodeError:
                return None
            parts = decoded.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
            return None
    return None


def _has_raw_path_traversal(scope: Scope) -> bool:
    """Detect raw or percent-encoded path traversal sequences in incoming ASGI URLs."""
    raw_bytes: bytes = scope.get("raw_path") or b""
    raw_str = raw_bytes.decode("utf-8", errors="ignore")
    path_str = str(scope.get("path", ""))
    lowered_raw = raw_str.lower()
    decoded_raw = unquote(raw_str)

    if any(tok in lowered_raw for tok in ("%2e%2e", "%5c", "%00")):
        return True
    if ".." in raw_str or ".." in decoded_raw or ".." in path_str:
        return True
    if "\\" in raw_str or "\\" in decoded_raw or "\\" in path_str or "\x00" in decoded_raw:
        return True

    # Reject encoded slashes inside /jobs/... path segments
    if path_str.startswith("/jobs/") and "%2f" in lowered_raw:
        return True
    return False


class _HardenedSecurityMiddleware:
    """Fail-closed Bearer token authentication and raw path-traversal guard."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))

        # Only GET /health is accessible without Bearer authentication.
        if method == "GET" and path == "/health" and not _has_raw_path_traversal(scope):
            await self.app(scope, receive, send)
            return

        configured_key = os.environ.get("SGM_API_KEY", "").strip()
        if not configured_key:
            response = JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: SGM_API_KEY is not configured"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        provided_token = _extract_bearer_token(scope.get("headers", []))
        if provided_token is None or not hmac.compare_digest(provided_token, configured_key):
            response = JSONResponse(
                status_code=401,
                content={"detail": "Unauthorized: invalid or missing Bearer token"},
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        if _has_raw_path_traversal(scope):
            response = JSONResponse(
                status_code=400,
                content={"detail": "Path traversal forbidden"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)


def sweep_expired_jobs(
    jobs_root: str | Path,
    *,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
    now: float | None = None,
) -> list[str]:
    """Delete job directories whose latest file/directory mtime exceeds ttl_seconds."""
    root = Path(jobs_root)
    if not root.exists():
        return []

    current_ts = float(now) if now is not None else time.time()
    deleted: list[str] = []

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        newest_mtime = entry.stat().st_mtime
        for child in entry.rglob("*"):
            try:
                child_mtime = child.stat().st_mtime
            except OSError:
                continue
            if child_mtime > newest_mtime:
                newest_mtime = child_mtime

        if (current_ts - newest_mtime) > ttl_seconds:
            shutil.rmtree(entry)
            deleted.append(entry.name)

    return deleted


def _detect_gpu_status() -> tuple[bool, str]:
    """Detect GPU availability cleanly without requiring torch."""
    device = select_device("auto")
    if device == "cuda":
        try:
            import torch

            return True, str(torch.cuda.get_device_name(0))
        except Exception:
            return True, "cuda"
    if device == "mps":
        return True, "mps"
    return False, "cpu"


def _validate_content_type(upload: UploadFile) -> None:
    raw_ct = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if raw_ct not in ALLOWED_AUDIO_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type '{raw_ct}'. Expected WAV audio.",
        )


async def _stream_upload_wav(
    request: Request,
    upload: UploadFile,
    dest_dir: Path,
    max_upload_bytes: int,
) -> Path:
    """Validate and stream an uploaded WAV file to disk while enforcing max_upload_bytes."""
    _validate_content_type(upload)
    raw_filename = upload.filename or "input.wav"
    safe_filename = _validate_safe_filename(raw_filename)
    if Path(safe_filename).suffix.lower() != ".wav":
        raise HTTPException(status_code=400, detail="Only .wav files are accepted")

    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            declared_len = int(content_length_hdr)
        except ValueError:
            declared_len = 0
        # Allow modest multipart envelope overhead while fast-rejecting oversized requests.
        if declared_len > max_upload_bytes + 65536:
            raise HTTPException(
                status_code=413,
                detail=f"Upload exceeds maximum allowed size of {max_upload_bytes} bytes",
            )

    dest_dir.mkdir(parents=True, exist_ok=True)
    target = _resolve_within_dir(dest_dir, safe_filename)
    tmp_path = dest_dir / f".{uuid.uuid4().hex}.upload.tmp"

    total_bytes = 0
    header_bytes = bytearray()
    try:
        with open(tmp_path, "wb") as fh:
            while True:
                chunk = await upload.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds maximum allowed size of {max_upload_bytes} bytes",
                    )
                if len(header_bytes) < 12:
                    header_bytes.extend(chunk[: 12 - len(header_bytes)])
                fh.write(chunk)

        if (
            len(header_bytes) < 12
            or bytes(header_bytes[:4]) not in _WAV_MAGIC_HEADERS
            or bytes(header_bytes[8:12]) != b"WAVE"
        ):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid WAV container",
            )

        try:
            info = sf.info(str(tmp_path))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid WAV audio file: {exc}") from exc

        if info.frames <= 0 or info.samplerate < 8000 or info.samplerate > 384000:
            raise HTTPException(
                status_code=400,
                detail="WAV file has invalid sample rate or zero frames",
            )

        os.replace(tmp_path, target)
        return target
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()


def create_app(
    *,
    jobs_root: str | Path | None = None,
    max_upload_bytes: int | None = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
    sweep_interval_seconds: float = DEFAULT_SWEEP_INTERVAL_SECONDS,
    default_separator: SeparatorBackend | None = None,
    log_dir: str | Path | None = None,
) -> FastAPI:
    """Create the hardened SGM Luthier FastAPI GPU worker application."""
    resolved_jobs_root = Path(
        jobs_root
        or os.environ.get("SGM_JOBS_ROOT")
        or (Path(tempfile.gettempdir()) / "sgm_luthier_jobs")
    )
    resolved_jobs_root.mkdir(parents=True, exist_ok=True)

    env_max_bytes = os.environ.get("SGM_MAX_UPLOAD_BYTES", "").strip()
    effective_max_upload = (
        int(max_upload_bytes)
        if max_upload_bytes is not None
        else (int(env_max_bytes) if env_max_bytes.isdigit() else DEFAULT_MAX_UPLOAD_BYTES)
    )

    env_sep = os.environ.get("SGM_SEPARATOR", "demucs").strip()
    if default_separator is not None:
        effective_separator: SeparatorBackend = default_separator
    elif env_sep in ("demucs", "band_split_test"):
        effective_separator = cast(SeparatorBackend, env_sep)
    else:
        effective_separator = "demucs"

    logger = configure_logging(log_dir=log_dir, job_dir=resolved_jobs_root)
    executor_holder: dict[str, ThreadPoolExecutor | None] = {"executor": None}
    active_futures: dict[str, Future[JobRunResult]] = {}
    futures_lock = threading.Lock()

    def _get_executor() -> ThreadPoolExecutor:
        with futures_lock:
            current = executor_holder["executor"]
            if current is None:
                current = ThreadPoolExecutor(max_workers=2, thread_name_prefix="sgm-worker")
                executor_holder["executor"] = current
            return current

    async def _sweeper_loop(stop_event: asyncio.Event) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=sweep_interval_seconds)
                break
            except TimeoutError:
                try:
                    deleted = sweep_expired_jobs(resolved_jobs_root, ttl_seconds=ttl_seconds)
                    if deleted:
                        logger.info("TTL sweeper removed %d expired job(s)", len(deleted))
                except Exception as exc:
                    logger.error("TTL sweeper encountered an error: %s", exc)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _get_executor()
        stop_event = asyncio.Event()
        sweeper_task = asyncio.create_task(_sweeper_loop(stop_event))
        try:
            yield
        finally:
            stop_event.set()
            sweeper_task.cancel()
            try:
                await sweeper_task
            except asyncio.CancelledError:
                logger.debug("TTL sweeper task stopped cleanly")
            with futures_lock:
                pool = executor_holder["executor"]
                executor_holder["executor"] = None
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=False)

    app = FastAPI(
        title="SGM Spectral Luthier Remote Worker",
        version=__version__,
        lifespan=_lifespan,
    )
    app.add_middleware(_HardenedSecurityMiddleware)

    def _submit_job(
        *,
        job_id: str,
        job_dir: Path,
        op: Literal["audit", "split", "master"],
        input_wav: Path,
        profile: str | None = None,
        slice_start_sec: float = 0.0,
        slice_len_sec: float | None = None,
        target_lufs: float | None = None,
        true_peak_ceiling_dbtp: float | None = None,
        separator: SeparatorBackend | None = None,
        demucs_model: str = "htdemucs",
        export_stems: bool = False,
    ) -> dict[str, Any]:
        job_request = build_job_request(
            op=op,
            input_wav=input_wav,
            output_dir=job_dir,
            job_id=job_id,
            profile=profile,
            slice_start_sec=slice_start_sec,
            slice_len_sec=slice_len_sec,
            true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
            target_lufs=target_lufs,
        )

        # Write initial queued status atomically before returning 202 so polling never 404s.
        initial_reporter = StatusReporter(job_id=job_id, job_dir=job_dir)
        initial_status = initial_reporter.update(
            state="queued",
            progress_pct=0.0,
            stage="queued",
            outputs={},
            error=None,
        )

        chosen_sep = separator or effective_separator
        runner = JobRunner(
            job_dir=job_dir,
            log_dir=log_dir,
            separator=chosen_sep,
            demucs_model=demucs_model,
            export_stems=export_stems,
        )

        future = _get_executor().submit(runner.execute, job_request)
        with futures_lock:
            active_futures[job_id] = future

        def _cleanup_future(_fut: Future[JobRunResult]) -> None:
            with futures_lock:
                active_futures.pop(job_id, None)

        future.add_done_callback(_cleanup_future)
        return initial_status.model_dump(mode="json")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        gpu_available, device_name = _detect_gpu_status()
        return {
            "status": "healthy",
            "version": __version__,
            "gpu_available": gpu_available,
            "device": device_name,
            "auth_configured": bool(os.environ.get("SGM_API_KEY", "").strip()),
        }

    @app.post("/jobs/audit", status_code=202)
    async def create_audit_job(
        request: Request,
        file: UploadFile = File(...),
        slice_start_sec: float = Form(0.0),
        slice_len_sec: float | None = Form(None),
    ) -> dict[str, Any]:
        job_id = f"audit-{uuid.uuid4().hex[:12]}"
        job_dir = resolved_jobs_root / job_id
        input_dir = job_dir / "input"
        try:
            saved_wav = await _stream_upload_wav(request, file, input_dir, effective_max_upload)
            return _submit_job(
                job_id=job_id,
                job_dir=job_dir,
                op="audit",
                input_wav=saved_wav,
                slice_start_sec=slice_start_sec,
                slice_len_sec=slice_len_sec,
            )
        except Exception:
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise

    @app.post("/jobs/split", status_code=202)
    async def create_split_job(
        request: Request,
        file: UploadFile = File(...),
        slice_start_sec: float = Form(0.0),
        slice_len_sec: float | None = Form(None),
        separator: str | None = Form(None),
        demucs_model: str = Form("htdemucs"),
    ) -> dict[str, Any]:
        chosen_sep: SeparatorBackend | None = None
        if separator is not None:
            if separator not in ("demucs", "band_split_test"):
                raise HTTPException(status_code=400, detail=f"Invalid separator '{separator}'")
            chosen_sep = cast(SeparatorBackend, separator)

        job_id = f"split-{uuid.uuid4().hex[:12]}"
        job_dir = resolved_jobs_root / job_id
        input_dir = job_dir / "input"
        try:
            saved_wav = await _stream_upload_wav(request, file, input_dir, effective_max_upload)
            return _submit_job(
                job_id=job_id,
                job_dir=job_dir,
                op="split",
                input_wav=saved_wav,
                slice_start_sec=slice_start_sec,
                slice_len_sec=slice_len_sec,
                separator=chosen_sep,
                demucs_model=demucs_model,
            )
        except Exception:
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise

    @app.post("/jobs/master", status_code=202)
    async def create_master_job(
        request: Request,
        file: UploadFile = File(...),
        profile: str = Form("Streaming_Clean"),
        target_lufs: float | None = Form(None),
        true_peak_ceiling_dbtp: float | None = Form(None),
        slice_start_sec: float = Form(0.0),
        slice_len_sec: float | None = Form(None),
        separator: str | None = Form(None),
        demucs_model: str = Form("htdemucs"),
        export_stems: bool = Form(False),
    ) -> dict[str, Any]:
        try:
            resolved_profile = get_profile(profile).name
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        chosen_sep: SeparatorBackend | None = None
        if separator is not None:
            if separator not in ("demucs", "band_split_test"):
                raise HTTPException(status_code=400, detail=f"Invalid separator '{separator}'")
            chosen_sep = cast(SeparatorBackend, separator)

        job_id = f"master-{uuid.uuid4().hex[:12]}"
        job_dir = resolved_jobs_root / job_id
        input_dir = job_dir / "input"
        try:
            saved_wav = await _stream_upload_wav(request, file, input_dir, effective_max_upload)
            return _submit_job(
                job_id=job_id,
                job_dir=job_dir,
                op="master",
                input_wav=saved_wav,
                profile=resolved_profile,
                slice_start_sec=slice_start_sec,
                slice_len_sec=slice_len_sec,
                target_lufs=target_lufs,
                true_peak_ceiling_dbtp=true_peak_ceiling_dbtp,
                separator=chosen_sep,
                demucs_model=demucs_model,
                export_stems=export_stems,
            )
        except Exception:
            if job_dir.exists():
                shutil.rmtree(job_dir, ignore_errors=True)
            raise

    @app.get("/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        job_dir = _resolve_within_dir(resolved_jobs_root, safe_id)
        status_file = job_dir / "status.json"
        if not status_file.exists():
            raise HTTPException(status_code=404, detail=f"Job '{safe_id}' not found")
        data = json.loads(status_file.read_text(encoding="utf-8"))
        status = JobStatus.model_validate(data)
        payload = status.model_dump(mode="json")
        validate_against_contract(payload, "JobStatus")
        return payload

    @app.get("/jobs/{job_id}/files/{name}")
    async def download_job_file(job_id: str, name: str) -> FileResponse:
        safe_id = _validate_job_id(job_id)
        job_dir = _resolve_within_dir(resolved_jobs_root, safe_id)
        if not job_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"Job '{safe_id}' not found")

        file_path = _resolve_within_dir(job_dir, name)
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"Artifact '{name}' not found")

        media_type = "application/json" if file_path.suffix.lower() == ".json" else "audio/wav"
        return FileResponse(path=str(file_path), filename=file_path.name, media_type=media_type)

    @app.delete("/jobs/{job_id}")
    async def delete_job(job_id: str) -> dict[str, Any]:
        safe_id = _validate_job_id(job_id)
        job_dir = _resolve_within_dir(resolved_jobs_root, safe_id)
        if not job_dir.exists():
            raise HTTPException(status_code=404, detail=f"Job '{safe_id}' not found")

        # Signal cancellation if the job is currently executing.
        with futures_lock:
            running = active_futures.get(safe_id)
        if running is not None and not running.done():
            (job_dir / "cancel.flag").write_text("deleted", encoding="utf-8")
            try:
                running.result(timeout=10.0)
            except Exception as exc:
                logger.warning("Interrupted running job %s during delete: %s", safe_id, exc)

        shutil.rmtree(job_dir)
        return {"job_id": safe_id, "deleted": True}

    return app


app = create_app()
