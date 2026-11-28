"""TDD test suite for sgm-luthier CLI and atomic job runner (real WAV audio, zero mocks)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

from sgm_luthier.job_runner import (
    CancellationToken,
    JobRunner,
    StatusReporter,
    configure_logging,
    run_job,
)
from sgm_luthier.schemas import JobRequest, validate_against_contract

UNICODE_WAV_NAME = "Test Mix — Café (48k).wav"


def _write_deterministic_wav(
    target: Path,
    *,
    sr: int = 48000,
    duration_sec: float = 4.0,
    channels: int = 2,
    target_lufs: float = -18.0,
    seed: int = 42,
) -> Path:
    """Create a deterministic real musical PCM_24 WAV file at target (seed=42)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_samples = round(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / sr
    out = np.zeros((n_samples, channels), dtype=np.float64)

    active_start = 0.40
    active_end = max(duration_sec - 0.40, active_start + 0.1)
    fade_sec = 0.08
    env = np.zeros(n_samples, dtype=np.float64)
    in_active = (t >= active_start) & (t <= active_end)
    env[in_active] = 1.0
    in_fade_in = (t >= active_start) & (t < active_start + fade_sec)
    env[in_fade_in] = 0.5 * (1.0 - np.cos(np.pi * (t[in_fade_in] - active_start) / fade_sec))
    in_fade_out = (t > active_end - fade_sec) & (t <= active_end)
    fade_out_phase = (t[in_fade_out] - (active_end - fade_sec)) / fade_sec
    env[in_fade_out] = 0.5 * (1.0 + np.cos(np.pi * fade_out_phase))

    freqs = (110.0, 220.0, 329.63, 440.0, 880.0)
    amps = (0.35, 0.25, 0.20, 0.15, 0.08)
    noise_amp = 10.0 ** (-72.0 / 20.0)

    for ch in range(channels):
        sig = np.zeros(n_samples, dtype=np.float64)
        for idx, (freq, amp) in enumerate(zip(freqs, amps, strict=True)):
            phase = rng.uniform(0.0, 2.0 * np.pi) + 0.17 * ch + 0.05 * idx
            sig += amp * np.sin(2.0 * np.pi * freq * t + phase)
        sig *= env
        sig += rng.normal(0.0, noise_amp, size=n_samples)
        out[:, ch] = sig

    meter = pyln.Meter(sr)
    measured = float(meter.integrated_loudness(out))
    gain = 10.0 ** ((target_lufs - measured) / 20.0)
    out = np.clip(out * gain, -0.95, 0.95)
    sf.write(str(target), out, sr, subtype="PCM_24", format="WAV")
    return target


def _cli_executable() -> Path:
    """Resolve the installed sgm-luthier console script beside the active Python executable."""
    bin_dir = Path(sys.executable).parent
    for candidate_name in ("sgm-luthier", "sgm-luthier.exe"):
        candidate = bin_dir / candidate_name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"sgm-luthier entrypoint not found in {bin_dir}")


def _run_cli(
    args: list[str],
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke the installed sgm-luthier CLI in a real subprocess with UTF-8 stdio."""
    proc_env = os.environ.copy()
    proc_env["PYTHONIOENCODING"] = "utf-8"
    if env:
        proc_env.update(env)
    return subprocess.run(
        [str(_cli_executable()), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=proc_env,
        timeout=60,
        check=False,
    )


def test_cli_help_and_health_subprocess() -> None:
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["sgm-luthier"] == "sgm_luthier.cli:main"

    help_proc = _run_cli(["--help"])
    assert help_proc.returncode == 0, help_proc.stderr
    for subcmd in ("audit", "split", "master", "health"):
        assert subcmd in help_proc.stdout

    health_proc = _run_cli(["health", "--json"])
    assert health_proc.returncode == 0, health_proc.stderr
    payload = json.loads(health_proc.stdout)
    assert payload["status"] == "ok"
    assert "version" in payload
    assert "profiles" in payload
    assert "Streaming_Clean" in payload["profiles"]


def test_cli_audit_subprocess_unicode_spaces_and_quotes(tmp_path: Path) -> None:
    audio_dir = tmp_path / "Session 'Live' — Café"
    wav_path = _write_deterministic_wav(audio_dir / UNICODE_WAV_NAME, sr=48000, duration_sec=4.0)
    job_dir = tmp_path / "Job Dir — 'Audit'"
    log_dir = tmp_path / "Logs — UTF8"

    proc = _run_cli(
        [
            "audit",
            "--input",
            str(wav_path),
            "--job-dir",
            str(job_dir),
            "--log-dir",
            str(log_dir),
        ]
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    status_path = job_dir / "status.json"
    receipt_path = job_dir / "receipt.json"
    log_path = log_dir / "sgm_luthier.log"
    assert status_path.exists()
    assert receipt_path.exists()
    assert log_path.exists()

    status_data = json.loads(status_path.read_text(encoding="utf-8"))
    validate_against_contract(status_data, "JobStatus")
    assert status_data["state"] == "done"
    assert status_data["progress_pct"] == 100.0
    assert status_data["pid"] >= 1
    assert status_data["heartbeat_ts"] > 0.0
    assert status_data["error"] is None
    assert status_data["outputs"]["receipt_json"] == str(receipt_path)

    receipt_data = json.loads(receipt_path.read_text(encoding="utf-8"))
    validate_against_contract(receipt_data, "AuditReceipt")
    assert receipt_data["acceptable"] is True
    assert receipt_data["lufs_i"] is not None
    assert abs(receipt_data["lufs_i"] - (-18.0)) <= 0.5
    assert list(job_dir.glob("*.tmp")) == []


def test_cli_master_subprocess_unicode_via_job_request(tmp_path: Path) -> None:
    audio_dir = tmp_path / "Masters — Café"
    wav_path = _write_deterministic_wav(audio_dir / UNICODE_WAV_NAME, sr=48000, duration_sec=4.0)
    in_info = sf.info(str(wav_path))

    job_dir = tmp_path / "Master Job — '48k'"
    job_dir.mkdir(parents=True, exist_ok=True)
    request_path = job_dir / "request.json"
    request_payload = JobRequest(
        job_id="master-unicode-001",
        op="master",
        input_wav=str(wav_path),
        output_dir=str(job_dir),
        profile="Streaming_Clean",
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    ).model_dump(mode="json")
    request_path.write_text(
        json.dumps(request_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    proc = _run_cli(
        [
            "master",
            "--job-request",
            str(request_path),
            "--job-dir",
            str(job_dir),
            "--separator",
            "band_split_test",
        ]
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    status_data = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    validate_against_contract(status_data, "JobStatus")
    assert status_data["job_id"] == "master-unicode-001"
    assert status_data["state"] == "done"
    assert status_data["progress_pct"] == 100.0
    assert status_data["error"] is None

    receipt_data = json.loads((job_dir / "receipt.json").read_text(encoding="utf-8"))
    validate_against_contract(receipt_data, "MasterReceipt")
    assert receipt_data["profile"] == "Streaming_Clean"
    assert receipt_data["sample_count_match"] is True
    assert receipt_data["sample_rate"] == 48000
    assert receipt_data["output_metrics"]["true_peak_dbtp"] <= -1.0 + 1e-6

    out_wav = Path(receipt_data["output_wav"])
    assert out_wav.exists()
    out_info = sf.info(str(out_wav))
    assert out_info.frames == in_info.frames
    assert out_info.samplerate == in_info.samplerate


def test_cli_split_subprocess_exports_four_stems(tmp_path: Path) -> None:
    wav_path = _write_deterministic_wav(tmp_path / UNICODE_WAV_NAME, sr=48000, duration_sec=2.0)
    job_dir = tmp_path / "split_job"

    proc = _run_cli(
        [
            "split",
            "--input",
            str(wav_path),
            "--job-dir",
            str(job_dir),
            "--separator",
            "band_split_test",
        ]
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    status_data = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    validate_against_contract(status_data, "JobStatus")
    assert status_data["state"] == "done"
    stems = status_data["outputs"]["stems"]
    assert set(stems.keys()) == {"drums", "bass", "other", "vocals"}
    for stem_path_str in stems.values():
        assert Path(stem_path_str).exists()


def test_status_reporter_atomic_updates_and_heartbeat_thread(tmp_path: Path) -> None:
    job_dir = tmp_path / "heartbeat_job"
    reporter = StatusReporter(
        job_id="hb-001",
        job_dir=job_dir,
        heartbeat_interval_sec=0.15,
    )
    reporter.update(state="running", progress_pct=15.0, stage="loading_audio")
    reporter.start_heartbeat()
    try:
        first = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
        validate_against_contract(first, "JobStatus")
        time.sleep(0.45)
        second = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
        validate_against_contract(second, "JobStatus")
        assert second["heartbeat_ts"] > first["heartbeat_ts"]
        assert second["pid"] == os.getpid()
    finally:
        reporter.stop_heartbeat()

    reporter.update(state="done", progress_pct=100.0, stage="done")
    final_data = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    validate_against_contract(final_data, "JobStatus")
    assert final_data["state"] == "done"
    assert list(job_dir.glob("*.tmp")) == []


def test_cancel_flag_before_and_mid_pipeline_marks_cancelled(tmp_path: Path) -> None:
    wav_path = _write_deterministic_wav(tmp_path / "cancel_input.wav", sr=48000, duration_sec=2.0)

    # Case 1: cancel.flag already present before job starts
    job_dir_pre = tmp_path / "job_pre_cancel"
    job_dir_pre.mkdir(parents=True, exist_ok=True)
    (job_dir_pre / "cancel.flag").write_text("cancel", encoding="utf-8")

    req_pre = JobRequest(
        job_id="cancel-pre-001",
        op="audit",
        input_wav=str(wav_path),
        output_dir=str(job_dir_pre),
        profile=None,
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    )
    res_pre = run_job(req_pre, job_dir=job_dir_pre)
    assert res_pre.status.state == "cancelled"
    assert res_pre.status.error is None
    assert not (job_dir_pre / "receipt.json").exists()
    validate_against_contract(
        json.loads((job_dir_pre / "status.json").read_text(encoding="utf-8")),
        "JobStatus",
    )

    # Case 2: cancel.flag written mid-pipeline during mastering stage transition
    job_dir_mid = tmp_path / "job_mid_cancel"
    observed_stages: list[str] = []

    def _on_status(status: Any) -> None:
        observed_stages.append(status.stage)
        if status.stage == "auditing_input":
            (job_dir_mid / "cancel.flag").write_text("stop", encoding="utf-8")

    req_mid = JobRequest(
        job_id="cancel-mid-002",
        op="master",
        input_wav=str(wav_path),
        output_dir=str(job_dir_mid),
        profile="Streaming_Clean",
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    )
    runner = JobRunner(
        job_dir=job_dir_mid,
        separator="band_split_test",
        heartbeat_interval_sec=0.2,
        on_status=_on_status,
    )
    res_mid = runner.execute(req_mid)
    assert "auditing_input" in observed_stages
    assert res_mid.status.state == "cancelled"
    assert res_mid.status.error is None
    assert not (job_dir_mid / "receipt.json").exists()


def test_sigterm_signal_handler_cancels_running_job_cleanly(tmp_path: Path) -> None:
    wav_path = _write_deterministic_wav(tmp_path / "sigterm_input.wav", sr=48000, duration_sec=2.0)
    job_dir = tmp_path / "sigterm_job"
    token = CancellationToken(tmp_path)
    assert not token.is_cancelled
    token.request_cancel(f"signal {signal.SIGTERM}")
    assert token.is_cancelled

    sent_sigterm = False

    def _on_status(status: Any) -> None:
        nonlocal sent_sigterm
        if not sent_sigterm and status.stage == "loading_audio":
            sent_sigterm = True
            signal.raise_signal(signal.SIGTERM)

    req = JobRequest(
        job_id="sigterm-001",
        op="audit",
        input_wav=str(wav_path),
        output_dir=str(job_dir),
        profile=None,
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    )
    runner = JobRunner(job_dir=job_dir, on_status=_on_status)
    result = runner.execute(req)
    assert sent_sigterm is True
    assert result.status.state == "cancelled"
    assert result.status.error is None
    assert result.exit_code == 130
    validate_against_contract(
        json.loads((job_dir / "status.json").read_text(encoding="utf-8")),
        "JobStatus",
    )


def test_cli_main_in_process_request_discovery_and_errors(tmp_path: Path) -> None:
    from sgm_luthier.cli import main as cli_main

    assert cli_main(["health", "--json"]) == 0

    # Missing required --input / request.json returns exit code 2
    assert cli_main(["audit", "--job-dir", str(tmp_path / "empty_job")]) == 2

    # Auto-discovers <job-dir>/request.json cleanly
    wav_path = _write_deterministic_wav(tmp_path / "inproc.wav", sr=48000, duration_sec=2.0)
    job_dir = tmp_path / "auto_req_job"
    job_dir.mkdir(parents=True, exist_ok=True)
    req_payload = JobRequest(
        job_id="auto-req-001",
        op="audit",
        input_wav=str(wav_path),
        output_dir=str(job_dir),
        profile=None,
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    ).model_dump(mode="json")
    (job_dir / "request.json").write_text(json.dumps(req_payload), encoding="utf-8")

    # Mismatched subcommand op returns exit code 2
    assert cli_main(["master", "--job-dir", str(job_dir)]) == 2

    # Matching subcommand executes cleanly and exits 0
    assert cli_main(["audit", "--job-dir", str(job_dir)]) == 0
    status_data = json.loads((job_dir / "status.json").read_text(encoding="utf-8"))
    validate_against_contract(status_data, "JobStatus")
    assert status_data["state"] == "done"


def test_rotating_log_redacts_secrets_and_api_keys(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    secret_env_key = "sgm_live_998877665544332211"
    old_val = os.environ.get("SGM_API_KEY")
    os.environ["SGM_API_KEY"] = secret_env_key
    try:
        logger = configure_logging(log_dir=log_dir, logger_name="sgm_luthier.test_redact")
        logger.info("Header Authorization: Bearer tok_abc123XYZ987")
        logger.info("Configured SGM_API_KEY=%s for worker", secret_env_key)
        logger.info('Payload {"api_key": "my_secret_key_value", "token": "tok_secret_456"}')
        for handler in logger.handlers:
            handler.flush()
    finally:
        if old_val is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = old_val

    log_text = (log_dir / "sgm_luthier.log").read_text(encoding="utf-8")
    assert "tok_abc123XYZ987" not in log_text
    assert secret_env_key not in log_text
    assert "my_secret_key_value" not in log_text
    assert "tok_secret_456" not in log_text
    assert "[REDACTED]" in log_text


def test_pyproject_declares_runtime_server_dev_deps_and_demucs_marker() -> None:
    import re
    import tomllib

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    def _pkg_names(reqs: list[str]) -> set[str]:
        names: set[str] = set()
        for req in reqs:
            match = re.match(r"^\s*([A-Za-z0-9_.-]+)", req)
            if match:
                names.add(match.group(1).lower())
        return names

    core_deps = _pkg_names(data["project"]["dependencies"])
    assert "pedalboard" in core_deps

    optional = data["project"]["optional-dependencies"]
    assert "server" in optional
    server_deps = _pkg_names(optional["server"])
    assert {"fastapi", "python-multipart", "uvicorn"}.issubset(server_deps)

    assert "dev" in optional
    dev_raw = [r.strip().lower() for r in optional["dev"]]
    dev_deps = _pkg_names(optional["dev"])
    assert {"httpx", "pytest", "pytest-cov", "ruff"}.issubset(dev_deps)
    has_server_extra = any(r.startswith("sgm-luthier[") and "server" in r for r in dev_raw)
    assert has_server_extra or {"fastapi", "python-multipart", "uvicorn"}.issubset(dev_deps)

    pytest_opts = data["tool"]["pytest"]["ini_options"]
    markers = pytest_opts.get("markers", [])
    assert any(str(m).startswith("demucs:") for m in markers)
    pythonpath = pytest_opts.get("pythonpath", [])
    assert "src" in pythonpath and "." in pythonpath


def test_job_runner_closes_per_job_log_handler_on_completion(tmp_path: Path) -> None:
    import logging
    import shutil
    from logging.handlers import RotatingFileHandler

    wav_path = _write_deterministic_wav(tmp_path / "cleanup.wav", sr=48000, duration_sec=1.0)
    job_dir = tmp_path / "cleanup_job"
    req = JobRequest(
        job_id="cleanup-001",
        op="audit",
        input_wav=str(wav_path),
        output_dir=str(job_dir),
        profile=None,
        sample_rate=48000,
        channels=2,
        slice_start_sec=0.0,
        slice_len_sec=None,
        true_peak_ceiling_dbtp=-1.0,
        target_lufs=-14.0,
    )
    result = JobRunner(job_dir=job_dir).execute(req)
    assert result.exit_code == 0

    log_file = (job_dir / "logs" / "sgm_luthier.log").resolve()
    assert log_file.exists()
    active_handlers = [
        h
        for h in logging.getLogger("sgm_luthier").handlers
        if isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_file
    ]
    assert active_handlers == [], "Per-job RotatingFileHandler leaked after JobRunner.execute()"

    shutil.rmtree(job_dir)
    assert not job_dir.exists()


