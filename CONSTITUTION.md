# `sgm-reaper-suite` Architectural Constitution

This document is immutable for the duration of the build. Any required contract or runtime change must halt with `status="BLOCKED"` and explicit rationale before modification.

## 1. Platform & Runtime Locks

- **DAW Host**: REAPER `>= 7.0` (embedded Lua 5.4 runtime).
- **Backend Runtime**: Python `>= 3.11`, managed via `uv` (`backend/pyproject.toml`).
- **Packaging Compliance**: ReaPack `--strict` header compliance on all distributed ReaScripts.
- **Determinism**: All DSP pipelines, QC audits, and test fixtures must be deterministic and free of `NaN`, `Inf`, or non-finite JSON values.

## 2. REAPER Main-Thread & Project Mutation Guarantees

- **Zero Blocking Calls on REAPER Main Thread**:
  - Background job execution MUST invoke `reaper.ExecProcess(cmd, -1)` (timeout `-1` = asynchronous detached launch, never blocking UI/audio).
  - Progress and completion MUST be observed exclusively by polling an atomically replaced `status.json` file (written via temp file + atomic rename) inside a `reaper.defer` loop.
- **Zero `InsertMedia()` Calls**:
  - `reaper.InsertMedia()` is strictly forbidden due to cursor/selection side effects and nondeterministic placement.
  - All audio items MUST be created deterministically via explicit track creation (`InsertTrackAtIndex`), item creation (`AddMediaItemToTrack`), take/PCM source assignment (`AddTakeToMediaItem`, `PCM_Source_CreateFromFile`, `SetMediaItemTake_Source`), explicit position/length assignment, and `C_BEATATTACHMODE = 0` (time-based positioning, immune to tempo-map drift).

## 3. Machine-Readable IPC & Receipt Contracts (`contracts/schemas.json`)

Schema dialect: **JSON Schema Draft 2020-12** (`schema_version = "1.0.0"`). All field names below are locked verbatim against `contracts/schemas.json`.

### 3.1 `JobRequest`
- `job_id`: unique non-empty string identifier.
- `op`: `"audit" | "split" | "master"`.
- `input_wav`: path to input WAV file.
- `output_dir`: path to job output directory.
- `profile`: mastering/processing profile name (string or `null` when unused).
- `sample_rate`: integer sample rate in Hz (`8000..384000`).
- `channels`: integer channel count (`1..64`).
- `slice_start_sec`: non-negative start offset in seconds.
- `slice_len_sec`: positive slice length in seconds, or `null` for full file.
- `true_peak_ceiling_dbtp`: true-peak ceiling in dBTP (`-24.0..0.0`).
- `target_lufs`: target integrated loudness in LUFS (`-60.0..0.0`).

### 3.2 `JobStatus`
- `job_id`: unique non-empty string identifier matching `JobRequest.job_id`.
- `state`: `"queued" | "running" | "done" | "failed" | "cancelled"`.
- `progress_pct`: completion percentage (`0.0..100.0`).
- `stage`: current human-readable pipeline stage string.
- `pid`: worker OS process ID (positive integer) or `null`.
- `heartbeat_ts`: Unix epoch timestamp in seconds (float `>= 0.0`).
- `outputs`: object mapping logical artifact keys to output paths/metadata.
- `error`: error message string when `state == "failed"`, otherwise `null`.

### 3.3 `AuditReceipt`
- `schema_version`: `"1.0.0"`.
- `lufs_i`: BS.1770 integrated loudness in LUFS, or `null` when unmeasurable (duration `< 0.4s` or pure silence / ungated).
- `lufs_s_max`: maximum 3-second short-term BS.1770 loudness in LUFS, or `null` when unmeasurable (duration `< 3.0s` or pure silence).
- `true_peak_dbtp`: true peak in dBTP via 4x polyphase oversampling (`scipy.signal.resample_poly(audio, 4, 1, axis=0)`), floored at `-120.0` for digital silence.
- `sample_peak_dbfs`: maximum absolute sample amplitude in dBFS, floored at `-120.0` for digital silence.
- `dc_offset`: signed linear DC offset (channel with largest absolute mean), in `[-1.0, 1.0]` for integer PCM.
- `noise_floor_p10_db`: 10th-percentile windowed frame RMS (50 ms window, 50% overlap) in dBFS, floored at `-120.0` for digital silence. Never estimated as `RMS_dB - 20`.
- `float_overs_count`: integer count of floating-point samples strictly exceeding full scale (`abs(sample) > 1.0`).
- `hard_clip_events`: array of `{time_sec, duration_ms, channel}` objects identifying flat-top hard-clipped runs (`>= 3` consecutive samples at `>= 0.999` on clipped/integer PCM). Floating-point unclipped overs must NOT be misclassified as `hard_clip_events`.
- `acceptable`: boolean QC verdict (`true` iff `rejection_reasons` is empty).
- `rejection_reasons`: array of deterministic human-readable rejection reason strings.

### 3.4 `MasterReceipt`
- `schema_version`: `"1.0.0"`.
- `profile`: mastering profile name.
- `input_metrics`: `AuditReceipt` of input audio.
- `output_metrics`: `AuditReceipt` of mastered output audio.
- `stems_metrics`: object mapping stem name to `AuditReceipt`.
- `output_wav`: path to rendered mastered WAV file.
- `sample_count_match`: boolean confirming output sample count equals input sample count.
- `sample_rate`: integer output sample rate in Hz.

## 4. Verification & Anti-Drift Invariants

- **No Mocks for Audio DSP**: All fixture and QC tests operate on real deterministic WAV files generated from fixed RNG seed `42`.
- **No Stubs / No Fake Greens**: Production modules may never contain `TODO`, `FIXME`, `NotImplementedError`, `placeholder`, `mock_url`, simulated sleeps, synthetic telemetry, or bare `except Exception: pass`.
- **Contract Lock**: Every emitted IPC payload and receipt must validate strictly against `contracts/schemas.json`.
