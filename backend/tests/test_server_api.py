"""TDD test suite for the hardened FastAPI remote GPU worker (real WAV audio, zero mocks)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from fastapi.testclient import TestClient

from sgm_luthier.schemas import validate_against_contract
from sgm_luthier.server import create_app, sweep_expired_jobs

TEST_API_KEY = "sgm-test-secret-key-2026"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_API_KEY}"}
UNICODE_WAV_NAME = "Test Mix — Café (48k).wav"


def _make_wav_bytes(
    tmp_path: Path,
    filename: str = UNICODE_WAV_NAME,
    *,
    sr: int = 48000,
    duration_sec: float = 2.0,
    target_lufs: float = -18.0,
) -> tuple[Path, bytes]:
    """Generate a deterministic PCM_24 WAV file and return its path and raw bytes."""
    path = tmp_path / filename
    rng = np.random.default_rng(42)
    n_samples = round(sr * duration_sec)
    t = np.arange(n_samples, dtype=np.float64) / sr
    out = np.zeros((n_samples, 2), dtype=np.float64)

    active_start = 0.25
    active_end = max(duration_sec - 0.25, active_start + 0.1)
    env = np.where((t >= active_start) & (t <= active_end), 1.0, 0.0)
    noise_amp = 10.0 ** (-72.0 / 20.0)

    for ch in range(2):
        sig = (
            0.30 * np.sin(2.0 * np.pi * 220.0 * t + 0.1 * ch)
            + 0.20 * np.sin(2.0 * np.pi * 440.0 * t + 0.3 * ch)
            + 0.12 * np.sin(2.0 * np.pi * 880.0 * t + 0.5 * ch)
        ) * env
        sig += rng.normal(0.0, noise_amp, size=n_samples)
        out[:, ch] = sig

    meter = pyln.Meter(sr)
    measured = float(meter.integrated_loudness(out))
    gain = 10.0 ** ((target_lufs - measured) / 20.0)
    out = np.clip(out * gain, -0.95, 0.95)
    sf.write(str(path), out, sr, subtype="PCM_24", format="WAV")
    return path, path.read_bytes()


def _poll_until_terminal(
    client: TestClient,
    job_id: str,
    headers: dict[str, str],
    timeout_sec: float = 30.0,
) -> dict:
    """Poll GET /jobs/{job_id} until state reaches done/failed/cancelled."""
    deadline = time.monotonic() + timeout_sec
    last_payload: dict = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/jobs/{job_id}", headers=headers)
        assert resp.status_code == 200, resp.text
        last_payload = resp.json()
        validate_against_contract(last_payload, "JobStatus")
        if last_payload["state"] in {"done", "failed", "cancelled"}:
            return last_payload
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last_payload}")


def test_health_and_strict_endpoint_allowlist(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs", default_separator="band_split_test")
    docs_paths = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    app_routes = {
        (method, route.path)
        for route in app.routes
        if hasattr(route, "methods") and route.path not in docs_paths
        for method in (route.methods - {"HEAD", "OPTIONS"})
    }
    expected_routes = {
        ("GET", "/health"),
        ("POST", "/jobs/audit"),
        ("POST", "/jobs/split"),
        ("POST", "/jobs/master"),
        ("GET", "/jobs/{job_id}"),
        ("GET", "/jobs/{job_id}/files/{name}"),
        ("DELETE", "/jobs/{job_id}"),
    }
    assert app_routes == expected_routes

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert "gpu_available" in data


def test_auth_fails_closed_when_api_key_unset_and_without_bearer(tmp_path: Path) -> None:
    _, wav_bytes = _make_wav_bytes(tmp_path, "auth_check.wav")
    app = create_app(jobs_root=tmp_path / "jobs", default_separator="band_split_test")

    prev_key = os.environ.pop("SGM_API_KEY", None)
    try:
        with TestClient(app) as client:
            # Fail closed when SGM_API_KEY is unset, even if a Bearer token is supplied
            r_no_env = client.post(
                "/jobs/audit",
                files={"file": ("auth_check.wav", wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert r_no_env.status_code == 401

            r_get_no_env = client.get("/jobs/some-job", headers=AUTH_HEADERS)
            assert r_get_no_env.status_code == 401

        os.environ["SGM_API_KEY"] = TEST_API_KEY
        with TestClient(app) as client:
            # Missing Authorization header -> 401
            r_missing = client.post(
                "/jobs/audit",
                files={"file": ("auth_check.wav", wav_bytes, "audio/wav")},
            )
            assert r_missing.status_code == 401

            # Wrong token -> 401
            r_wrong = client.post(
                "/jobs/audit",
                files={"file": ("auth_check.wav", wav_bytes, "audio/wav")},
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert r_wrong.status_code == 401

            # Non-Bearer scheme -> 401
            r_basic = client.get(
                "/jobs/some-job",
                headers={"Authorization": "Basic dXNlcjpwYXNz"},
            )
            assert r_basic.status_code == 401
    finally:
        if prev_key is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = prev_key


def test_oversized_upload_returns_413(tmp_path: Path) -> None:
    _, wav_bytes = _make_wav_bytes(tmp_path, "oversized.wav", duration_sec=0.5)
    assert len(wav_bytes) > 2048

    app = create_app(
        jobs_root=tmp_path / "jobs",
        max_upload_bytes=1024,
        default_separator="band_split_test",
    )
    prev_key = os.environ.get("SGM_API_KEY")
    os.environ["SGM_API_KEY"] = TEST_API_KEY
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/jobs/audit",
                files={"file": ("oversized.wav", wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert resp.status_code == 413
    finally:
        if prev_key is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = prev_key


def test_content_type_validation_and_corrupt_wav_rejection(tmp_path: Path) -> None:
    app = create_app(jobs_root=tmp_path / "jobs", default_separator="band_split_test")
    prev_key = os.environ.get("SGM_API_KEY")
    os.environ["SGM_API_KEY"] = TEST_API_KEY
    try:
        with TestClient(app) as client:
            r_bad_ct = client.post(
                "/jobs/audit",
                files={"file": ("notes.txt", b"hello world", "text/plain")},
                headers=AUTH_HEADERS,
            )
            assert r_bad_ct.status_code == 415

            r_bad_wav = client.post(
                "/jobs/audit",
                files={"file": ("fake.wav", b"not-a-riff-wave-file", "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert r_bad_wav.status_code == 400
    finally:
        if prev_key is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = prev_key


def test_path_traversal_returns_400(tmp_path: Path) -> None:
    _, wav_bytes = _make_wav_bytes(tmp_path, "traversal_base.wav")
    app = create_app(jobs_root=tmp_path / "jobs", default_separator="band_split_test")
    prev_key = os.environ.get("SGM_API_KEY")
    os.environ["SGM_API_KEY"] = TEST_API_KEY
    try:
        with TestClient(app) as client:
            submit = client.post(
                "/jobs/audit",
                files={"file": ("traversal_base.wav", wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert submit.status_code == 202
            job_id = submit.json()["job_id"]
            _poll_until_terminal(client, job_id, AUTH_HEADERS)

            # Encoded ../ in file name
            r1 = client.get(f"/jobs/{job_id}/files/..%2Fsecret.txt", headers=AUTH_HEADERS)
            assert r1.status_code == 400

            # Double-dot traversal in nested path
            r2 = client.get(f"/jobs/{job_id}/files/subdir/%2e%2e/status.json", headers=AUTH_HEADERS)
            assert r2.status_code == 400

            # Backslash traversal
            r3 = client.get(f"/jobs/{job_id}/files/..%5Csecret.txt", headers=AUTH_HEADERS)
            assert r3.status_code == 400

            # Path traversal in job_id
            r4 = client.get("/jobs/..%2Fetc", headers=AUTH_HEADERS)
            assert r4.status_code == 400

            # Path traversal in uploaded filename
            r5 = client.post(
                "/jobs/audit",
                files={"file": ("../escape.wav", wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert r5.status_code == 400
    finally:
        if prev_key is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = prev_key


def test_full_upload_poll_download_delete_lifecycle_audit_master_split(tmp_path: Path) -> None:
    wav_path, wav_bytes = _make_wav_bytes(tmp_path, UNICODE_WAV_NAME, sr=48000, duration_sec=2.0)
    in_info = sf.info(str(wav_path))
    jobs_root = tmp_path / "jobs"
    app = create_app(jobs_root=jobs_root, default_separator="band_split_test")

    prev_key = os.environ.get("SGM_API_KEY")
    os.environ["SGM_API_KEY"] = TEST_API_KEY
    try:
        with TestClient(app) as client:
            # 1. Audit lifecycle
            r_audit = client.post(
                "/jobs/audit",
                files={"file": (UNICODE_WAV_NAME, wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert r_audit.status_code == 202, r_audit.text
            audit_job_id = r_audit.json()["job_id"]
            audit_status = _poll_until_terminal(client, audit_job_id, AUTH_HEADERS)
            assert audit_status["state"] == "done"

            r_receipt = client.get(
                f"/jobs/{audit_job_id}/files/receipt.json",
                headers=AUTH_HEADERS,
            )
            assert r_receipt.status_code == 200
            audit_receipt = r_receipt.json()
            validate_against_contract(audit_receipt, "AuditReceipt")
            assert audit_receipt["acceptable"] is True

            r_del = client.delete(f"/jobs/{audit_job_id}", headers=AUTH_HEADERS)
            assert r_del.status_code == 200
            assert r_del.json()["deleted"] is True
            assert not (jobs_root / audit_job_id).exists()
            assert client.get(f"/jobs/{audit_job_id}", headers=AUTH_HEADERS).status_code == 404

            # 2. Master lifecycle
            r_master = client.post(
                "/jobs/master",
                files={"file": (UNICODE_WAV_NAME, wav_bytes, "audio/wav")},
                data={
                    "profile": "Streaming_Clean",
                    "target_lufs": "-14.0",
                    "true_peak_ceiling_dbtp": "-1.0",
                },
                headers=AUTH_HEADERS,
            )
            assert r_master.status_code == 202, r_master.text
            master_job_id = r_master.json()["job_id"]
            master_status = _poll_until_terminal(client, master_job_id, AUTH_HEADERS)
            assert master_status["state"] == "done"

            r_m_receipt = client.get(
                f"/jobs/{master_job_id}/files/receipt.json",
                headers=AUTH_HEADERS,
            )
            assert r_m_receipt.status_code == 200
            master_receipt = r_m_receipt.json()
            validate_against_contract(master_receipt, "MasterReceipt")
            assert master_receipt["sample_count_match"] is True
            assert master_receipt["sample_rate"] == 48000

            r_m_wav = client.get(
                f"/jobs/{master_job_id}/files/master.wav",
                headers=AUTH_HEADERS,
            )
            assert r_m_wav.status_code == 200
            downloaded_wav = tmp_path / "downloaded_master.wav"
            downloaded_wav.write_bytes(r_m_wav.content)
            dl_info = sf.info(str(downloaded_wav))
            assert dl_info.frames == in_info.frames
            assert dl_info.samplerate == in_info.samplerate

            assert client.delete(f"/jobs/{master_job_id}", headers=AUTH_HEADERS).status_code == 200
            assert not (jobs_root / master_job_id).exists()

            # 3. Split lifecycle
            r_split = client.post(
                "/jobs/split",
                files={"file": (UNICODE_WAV_NAME, wav_bytes, "audio/wav")},
                headers=AUTH_HEADERS,
            )
            assert r_split.status_code == 202, r_split.text
            split_job_id = r_split.json()["job_id"]
            split_status = _poll_until_terminal(client, split_job_id, AUTH_HEADERS)
            assert split_status["state"] == "done"

            r_drum = client.get(
                f"/jobs/{split_job_id}/files/stem_drums.wav",
                headers=AUTH_HEADERS,
            )
            assert r_drum.status_code == 200
            assert r_drum.content[:4] == b"RIFF"

            assert client.delete(f"/jobs/{split_job_id}", headers=AUTH_HEADERS).status_code == 200
    finally:
        if prev_key is None:
            os.environ.pop("SGM_API_KEY", None)
        else:
            os.environ["SGM_API_KEY"] = prev_key


def test_24h_ttl_sweeper_deletes_expired_jobs_and_keeps_fresh(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    old_job = jobs_root / "job_expired_25h"
    fresh_job = jobs_root / "job_fresh_1h"
    old_job.mkdir(parents=True, exist_ok=True)
    fresh_job.mkdir(parents=True, exist_ok=True)

    old_file = old_job / "master.wav"
    fresh_file = fresh_job / "master.wav"
    old_file.write_bytes(b"RIFF0000WAVE")
    fresh_file.write_bytes(b"RIFF0000WAVE")

    now = 1_760_000_000.0
    expired_ts = now - (24 * 3600 + 300)
    fresh_ts = now - 3600
    os.utime(old_file, (expired_ts, expired_ts))
    os.utime(old_job, (expired_ts, expired_ts))
    os.utime(fresh_file, (fresh_ts, fresh_ts))
    os.utime(fresh_job, (fresh_ts, fresh_ts))

    deleted = sweep_expired_jobs(jobs_root, ttl_seconds=24 * 3600, now=now)
    assert deleted == ["job_expired_25h"]
    assert not old_job.exists()
    assert fresh_job.exists()
    assert fresh_file.exists()


def test_server_contains_no_forbidden_references_or_dev_bypass() -> None:
    server_path = Path(__file__).resolve().parents[1] / "src" / "sgm_luthier" / "server.py"
    source = server_path.read_text(encoding="utf-8")
    lowered = source.lower()
    for forbidden in ("rvc", "heartmula", "suno", "outbound", "scraper", "mock_url", "maaps_env"):
        assert forbidden not in lowered, f"Forbidden token found in server.py: {forbidden}"


def test_docs_match_unconfigured_api_key_401_status() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    index_xml = (repo_root / "index.xml").read_text(encoding="utf-8")
    changelog = (repo_root / "CHANGELOG.md").read_text(encoding="utf-8")
    ci_yml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "503" not in readme, "README.md must not claim HTTP 503 for unconfigured SGM_API_KEY"
    assert "503" not in index_xml, "index.xml must not claim HTTP 503 for unconfigured SGM_API_KEY"
    assert "SGM_API_KEY" in readme and "401" in readme
    assert "pedalboard fastapi python-multipart httpx uvicorn" not in readme
    if "macos-latest" in ci_yml:
        assert "macos-14" not in changelog, "CHANGELOG.md still references stale macos-14 runner"


def test_index_xml_sources_match_working_tree_blobs() -> None:
    import re
    import subprocess
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote

    repo_root = Path(__file__).resolve().parents[2]
    tree = ET.parse(repo_root / "index.xml")
    root = tree.getroot()
    raw_url_re = re.compile(
        r"^https://github\.com/sgm-audio/sgm-reaper-suite/raw/([0-9a-f]{40})/(.+)$"
    )
    sources = [(src.text or "").strip() for src in root.findall(".//source")]
    assert len(sources) == 7, f"Expected 7 indexed source URLs, found {len(sources)}"

    is_shallow = (repo_root / ".git" / "shallow").exists()
    mismatches: list[str] = []
    for url in sources:
        match = raw_url_re.match(url)
        assert match is not None, f"Unexpected ReaPack source URL format: {url}"
        commit_sha, encoded_rel = match.group(1), match.group(2)
        rel_path = unquote(encoded_rel)
        local_file = repo_root / rel_path
        assert local_file.is_file(), f"Indexed file missing from repo: {rel_path}"

        if not is_shallow and (repo_root / ".git").exists():
            indexed_blob = subprocess.run(
                ["git", "rev-parse", f"{commit_sha}:{rel_path}"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            assert indexed_blob.returncode == 0, (
                f"Indexed commit/path not found in git: {commit_sha}:{rel_path}"
            )
            working_blob = subprocess.run(
                ["git", "hash-object", rel_path],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            if indexed_blob.stdout.strip() != working_blob.stdout.strip():
                mismatches.append(
                    f"{rel_path} (index.xml commit {commit_sha[:7]} != working tree)"
                )

    assert not mismatches, (
        "Stale index.xml <source> commits do not match current files: " + ", ".join(mismatches)
    )



