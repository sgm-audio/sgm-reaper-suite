# SGM REAPER Suite

Deterministic audio quality control, non-blocking 4-stem neural separation, and stem-aware spectral mastering for **REAPER >= 7.0** (Lua 5.4) with an optional Python `>= 3.11` DSP worker (`sgm-luthier`).

## ReaPack Installation

1. In REAPER, open **Extensions -> ReaPack -> Import repositories...**
2. Paste the repository index URL and click **OK**:
   ```text
   https://raw.githubusercontent.com/sgm-audio/sgm-reaper-suite/main/index.xml
   ```
3. Open **Extensions -> ReaPack -> Browse packages...**, search for **SGM**, and install:
   - **SGM Spectral Luthier Core Library** (`Libraries/SGM_Luthier_Core.lua` — required shared runtime; bundles `lib/dkjson.lua` and `lib/worker_client.lua`)
   - **SGM Audio QC Auditor** (`Quality Control/SGM_Audio_QC_Auditor.lua`)
   - **SGM Neural Stem Split** (`Stem Processing/SGM_Neural_Stem_Split.lua`)
   - **SGM Spectral Luthier Master** (`Mastering/SGM_Spectral_Luthier_Master.lua`)
   - **SGM Spectral Luthier Settings & Diagnostics UI** (`Mastering/SGM_Luthier_Settings.lua`)
4. *(Optional)* Install **ReaImGui** from the ReaTeam Extensions ReaPack repository for dockable settings, progress/cancel UI, and Before/After report tables. Every script gracefully falls back to REAPER native dialogs and console output when `ReaImGui` is not installed.

## Included Packages

| Category | Script | Purpose |
| :--- | :--- | :--- |
| `Libraries` | `SGM_Luthier_Core.lua` | Shared Lua 5.4 runtime (`[nomain]`): REAPER `>= 7.0` guard, forward-slash path utilities anchored to `reaper.GetResourcePath()`, `SGM_Luthier` ExtState/ProjExtState config, secret-redacting diagnostics logger, atomic undo/UI-refresh helper, bundled RFC 8259 JSON codec (`lib/dkjson.lua`), and non-blocking worker client (`lib/worker_client.lua`). |
| `Quality Control` | `SGM_Audio_QC_Auditor.lua` | Offline, zero-dependency pure-Lua audio QC auditor using REAPER `CalculateNormalization` (BS.1770 LUFS-I, LUFS-S max, True Peak) and chunked `defer()` `AudioAccessor` reads (DC offset, 10th-percentile 50 ms / 50% overlap windowed RMS noise floor, floating-point overs `> 1.0`, and flat-top hard-clip bursts `>= 3` consecutive samples at `>= 0.999` FS). Applies track pass/fail color, drops clip markers, and saves schema-validated `AuditReceipt` JSON via `SetProjExtState` inside one atomic undo block. Optional deep mode delegates to `sgm-luthier audit`. |
| `Stem Processing` | `SGM_Neural_Stem_Split.lua` | Non-blocking 4-stem separator (`Drums`, `Bass`, `Vocals`, `Other`). Non-destructive extraction guard exports stretched, pitch-shifted, looped, Take-FX, or compressed takes to a 32-bit float temp WAV via `AudioAccessor`, or passes `[D_STARTOFFS, D_LENGTH]` slice offsets directly. Places 4 stems in a balanced parent folder track (`1 + 0 + 0 + 0 + (-1) == 0`) with explicit `InsertTrackAtIndex`, `AddMediaItemToTrack`, `AddTakeToMediaItem`, `PCM_Source_CreateFromFile`, `C_BEATATTACHMODE = 0`, and `D_PLAYRATE = 1.0` inside one atomic undo block. |
| `Mastering` | `SGM_Spectral_Luthier_Master.lua` | Non-blocking stem-aware mastering workflow supporting verified backend profiles (`Streaming_Clean`, `Cinematic_Pop`, `Modern_Metal`) and custom true-peak ceiling / target LUFS settings. Imports the mastered WAV onto a loudness-matched A/B reference track aligned to source `D_POSITION` (`C_BEATATTACHMODE = 0`, `D_PLAYRATE = 1.0`), saves `MasterReceipt` JSON via `SetProjExtState`, and displays a Before/After report table (LUFS, PLR, Spectral Centroid, True Peak). |
| `Mastering` | `SGM_Luthier_Settings.lua` | Dockable ReaImGui settings and diagnostics panel (with native fallback if `ReaImGui` is absent). Configures Local CLI vs Remote GPU API mode, masked API key storage in REAPER ExtState, non-blocking Test Connection / Health Check, and **Copy Diagnostics** (REAPER version, OS, mode, and last 50 secret-redacted log lines). |

## Verified Backend Profiles

| Profile | Target LUFS-I | True-Peak Ceiling |
| :--- | :---: | :---: |
| `Streaming_Clean` | `-14.0 LUFS` | `-1.0 dBTP` |
| `Cinematic_Pop` | `-11.0 LUFS` | `-1.0 dBTP` |
| `Modern_Metal` | `-8.0 LUFS` | `-0.5 dBTP` |

True-peak limiting is enforced by a 4x polyphase oversampled lookahead limiter (`TransparentLimiter`) verified across 44.1 kHz, 48 kHz, and 96 kHz with exact input-to-output sample-count parity.

## Backend Setup

> **Note**: `Quality Control/SGM_Audio_QC_Auditor.lua` runs offline in pure Lua with no Python installation required. Install the Python backend only if you want neural stem splitting, stem-aware mastering, or deep Python QC audits.

### Option A: Local Worker via `uv` (Recommended)

Requires Python `>= 3.11` and [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/sgm-audio/sgm-reaper-suite.git
cd sgm-reaper-suite

uv venv .venv --python 3.12
# Local CLI worker (includes pedalboard DSP runtime)
uv pip install --python .venv/bin/python -e "./backend"
# Or include the FastAPI server + dev/test extras:
# uv pip install --python .venv/bin/python -e "./backend[dev]"
```

To enable neural 4-stem separation with Demucs (`htdemucs`):

```bash
uv pip install --python .venv/bin/python torch torchaudio demucs
```

Verify the CLI entrypoint:

```bash
# macOS / Linux
.venv/bin/sgm-luthier health --json

# Windows (PowerShell)
.venv\Scripts\sgm-luthier.exe health --json
```

In REAPER, run **SGM Spectral Luthier Settings & Diagnostics UI**, select **Local CLI** mode, set the `sgm-luthier` executable path (or add it to `PATH`), and click **Test Connection**.

### Option B: Remote GPU Worker (FastAPI)

Run the hardened FastAPI worker on a GPU host (`cuda > mps > cpu` auto-selected; `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically on Apple Silicon):

```bash
uv pip install --python .venv/bin/python -e "./backend[server]"
export SGM_API_KEY="replace-with-strong-random-secret"
.venv/bin/uvicorn sgm_luthier.server:app --host 0.0.0.0 --port 8000
```

Verified security and transport guarantees:

- **Fail-closed Bearer auth**: Unconfigured `SGM_API_KEY`, as well as missing or invalid `Authorization: Bearer <token>`, rejects all protected routes with `401` (`WWW-Authenticate: Bearer`).
- **Strict route allowlist** (7 endpoints only):
  - `GET /health`
  - `POST /jobs/audit`
  - `POST /jobs/split`
  - `POST /jobs/master`
  - `GET /jobs/{job_id}`
  - `GET /jobs/{job_id}/files/{name}`
  - `DELETE /jobs/{job_id}`
- **Upload & storage hardening**: Streaming upload size cap (`250 MB` default, `413` on oversize), WAV `RIFF`/`RF64` magic-byte and content-type validation, path-traversal rejection (`400`), and 24-hour TTL job cleanup.
- **Secret-safe REAPER client**: `worker_client.lua` passes the Bearer token via a temporary `curl -K` config file (deleted immediately after the request), never in process command-line arguments or logs.

In REAPER, open **SGM Spectral Luthier Settings & Diagnostics UI**, choose **Remote GPU API**, enter your HTTPS worker URL and API key, and click **Test Connection**.

## Architecture & Schema Guarantees

- **Non-blocking REAPER main thread**: All background execution uses `reaper.ExecProcess(cmd, -1)` (detached async launch) and polls an atomically replaced `status.json` inside `reaper.defer()`.
- **Deterministic item placement**: Zero `reaper.InsertMedia()` calls. Tracks, items, takes, and PCM sources are constructed explicitly with `C_BEATATTACHMODE = 0` and `D_PLAYRATE = 1.0`.
- **Cross-language contracts**: All `JobRequest`, `JobStatus`, `AuditReceipt`, and `MasterReceipt` payloads validate strictly against JSON Schema Draft 2020-12 in `contracts/schemas.json` (`schema_version = "1.0.0"`).

## Troubleshooting

- **`ReaImGui` not installed**: Install `ReaImGui` via ReaPack (ReaTeam Extensions). Without it, all scripts remain usable via REAPER native prompts and console output.
- **`sgm-luthier` not found on macOS (Finder launch)**: macOS GUI apps do not inherit shell `PATH`. `worker_client.lua` automatically probes `/opt/homebrew/bin`, `/usr/local/bin`, and `~/.local/bin`, or you can set the full binary path in `SGM_Luthier_Settings.lua`.
- **Windows console window flashing**: Local CLI launches use a hidden-window `wscript.exe` wrapper rather than a visible `cmd.exe` window.
- **Stale heartbeat (`> 15s`) or job failure**: Open `SGM_Luthier_Settings.lua` and click **Copy Diagnostics** to inspect the last 50 secret-redacted log lines, and verify `sgm-luthier health --json` exits `0`.
- **HTTP `401` in Remote GPU mode**: Verify `SGM_API_KEY` is exported in the server environment and matches the API key saved in `SGM_Luthier_Settings.lua`.
- **REAPER version error**: REAPER `>= 7.0` (embedded Lua 5.4) is required by `Libraries/SGM_Luthier_Core.lua`.
- **MIDI or empty item selected**: Scripts reject invalid selections before opening an undo block, leaving the project undo history unchanged.
