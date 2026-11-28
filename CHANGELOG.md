# Changelog

All notable changes to `sgm-reaper-suite` are documented in this file.

## [1.0.0] - 2026-11-28

### Added
- **Contracts & Deterministic Fixtures**: Locked JSON Schema Draft 2020-12 contracts (`contracts/schemas.json`, `schema_version = "1.0.0"`) for `JobRequest`, `JobStatus`, `AuditReceipt`, and `MasterReceipt`, plus deterministic WAV fixture generator (`seed=42`).
- **Python Audio QC Auditor (`sgm_luthier.auditor`)**: Deterministic BS.1770 LUFS-I/LUFS-S max, 4x polyphase oversampled true peak, sample peak, signed DC offset, 10th-percentile 50 ms / 50% overlap windowed RMS noise floor, floating-point overs count, and flat-top hard-clip burst detection.
- **Stem Separation & Spectral Mastering (`sgm_luthier`)**: Hardened Demucs (`htdemucs`) and deterministic band-split stem separation with exact 44.1 kHz / 48 kHz / 96 kHz sample-count parity, `StemAnalyzer`, `StemRebalancer`, 4x oversampled lookahead `TransparentLimiter`, and 3 verified mastering profiles (`Streaming_Clean`, `Cinematic_Pop`, `Modern_Metal`).
- **CLI Worker & Hardened Remote FastAPI Server**: `sgm-luthier` CLI (`health`, `audit`, `split`, `master`) with atomic `status.json`, background heartbeat, `cancel.flag` cooperative cancellation, and UTF-8 Unicode path handling; hardened FastAPI worker with fail-closed Bearer auth (`SGM_API_KEY`), 7-route allowlist, 250 MB streaming upload cap, WAV magic-byte checks, path-traversal protection, and 24-hour TTL job cleanup.
- **REAPER 7 / Lua 5.4 ReaScript Suite**:
  - `Libraries/SGM_Luthier_Core.lua` (`[nomain]`, bundling `lib/dkjson.lua` and `lib/worker_client.lua`)
  - `Quality Control/SGM_Audio_QC_Auditor.lua` (offline zero-dependency pure-Lua QC auditor + optional deep mode)
  - `Stem Processing/SGM_Neural_Stem_Split.lua` (non-blocking 4-stem splitter with balanced folder track placement and tempo-map immunity)
  - `Mastering/SGM_Spectral_Luthier_Master.lua` (non-blocking stem-aware mastering with loudness-matched A/B reference track import)
  - `Mastering/SGM_Luthier_Settings.lua` (dockable ReaImGui settings & diagnostics UI with native fallback)
- **ReaPack Packaging & CI/CD**: Strict `.reapack-index.conf`, generated `index.xml`, and GitHub Actions CI covering cross-platform Python DSP (`ubuntu-latest`, `windows-latest`, `macos-latest`), Lua 5.4 syntax/lint/tests + cross-language schema parity, and strict `reapack-index -c --strict` validation.
