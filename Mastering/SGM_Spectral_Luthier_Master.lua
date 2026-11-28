-- @description SGM Spectral Luthier Master (Stem-Aware Mastering & Loudness-Matched A/B)
-- @author Scott Mills / SGM Studios
-- @version 1.0.0
-- @changelog
--   - Initial release of stem-aware spectral mastering workflow with profile/ceiling selector,
--     loudness-matched A/B reference track import, MasterReceipt persistence, and Before/After report table.
-- @about
--   # SGM Spectral Luthier Master
--   Non-blocking stem-aware mastering workflow for REAPER >= 7.0 (Lua 5.4).
--   - Validates selected media item (rejects MIDI/empty items before opening any undo block).
--   - Non-destructively exports modified/compressed takes to 32-bit float temp WAV via AudioAccessor,
--     or passes exact [D_STARTOFFS, D_LENGTH] slice directly to the worker.
--   - Lets user choose mastering profile (fetched from backend/config) and true-peak ceiling (-1.0 dBTP).
--   - Imports mastered WAV onto a dedicated loudness-matched A/B reference track aligned to source
--     D_POSITION with C_BEATATTACHMODE = 0 and D_PLAYRATE = 1.0 inside one atomic undo block.
--   - Persists MasterReceipt JSON to SetProjExtState and renders Before/After LUFS, PLR, Spectral
--     Centroid, and True Peak metrics in ReaImGui (or formatted console table fallback).

local UNDO_DESC = "SGM: Spectral Luthier Master"
local UNDO_FLAGS = 1 | 2 -- UNDO_STATE_TRACKCFG | UNDO_STATE_ITEMS
local EXPORT_CHUNK_FRAMES = 16384
local CENTROID_FFT_N = 256
local CENTROID_FRAMES = 4

local DEFAULT_PROFILES = {
  { name = "Streaming_Clean", target_lufs = -14.0, ceiling = -1.0 },
  { name = "Modern_Metal",    target_lufs = -8.0,  ceiling = -0.5 },
  { name = "Cinematic_Pop",   target_lufs = -11.0, ceiling = -1.0 },
  { name = "Streaming_Pop",   target_lufs = -12.0, ceiling = -1.0 },
  { name = "Acoustic_Dynamic", target_lufs = -16.0, ceiling = -1.0 },
}

local function load_core()
  local info = debug.getinfo(1, "S")
  local src = info and info.source or ""
  if src:sub(1, 1) == "@" then
    src = src:sub(2)
  end
  src = src:gsub("\\", "/")
  local script_dir = src:match("^(.*)/[^/]+$") or "."
  local parent_dir = script_dir:match("^(.*)/[^/]+$") or "."

  local candidates = {
    parent_dir .. "/Libraries/SGM_Luthier_Core.lua",
    "Libraries/SGM_Luthier_Core.lua",
  }
  if reaper and reaper.GetResourcePath then
    local res = tostring(reaper.GetResourcePath()):gsub("\\", "/"):gsub("/+$", "")
    candidates[#candidates + 1] = res .. "/Scripts/sgm-reaper-suite/Libraries/SGM_Luthier_Core.lua"
  end

  for i = 1, #candidates do
    local fh = io.open(candidates[i], "r")
    if fh then
      fh:close()
      return dofile(candidates[i])
    end
  end
  error("SGM_Spectral_Luthier_Master: SGM_Luthier_Core.lua not found. Install via ReaPack.")
end

local Core = load_core()

local function is_finite(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function clamp(val, lo, hi)
  if val < lo then return lo end
  if val > hi then return hi end
  return val
end

local function make_job_id(op)
  local t = math.floor((reaper.time_precise() or os.time()) * 1000)
  local r = math.random(1000, 9999)
  return string.format("%s-%d-%d", tostring(op), t, r)
end

-- Load profile list from backend-populated ExtState config merged with defaults
local function load_available_profiles()
  local by_name = {}
  local list = {}

  local function add_profile(name, lufs, ceiling)
    if type(name) ~= "string" or name == "" or by_name[name] then
      return
    end
    local entry = {
      name = name,
      target_lufs = tonumber(lufs) or -14.0,
      ceiling = tonumber(ceiling) or -1.0,
    }
    by_name[name] = entry
    list[#list + 1] = entry
  end

  -- First inspect backend-fetched profile list cached in ExtState
  local cached = Core.get_config("available_profiles", "")
  if cached ~= "" then
    local decoded = Core.json.decode(cached)
    if type(decoded) == "table" then
      for i = 1, #decoded do
        local pname = decoded[i]
        local preset_lufs, preset_ceil = -14.0, -1.0
        for j = 1, #DEFAULT_PROFILES do
          if DEFAULT_PROFILES[j].name == pname then
            preset_lufs = DEFAULT_PROFILES[j].target_lufs
            preset_ceil = DEFAULT_PROFILES[j].ceiling
            break
          end
        end
        add_profile(pname, preset_lufs, preset_ceil)
      end
    else
      for pname in cached:gmatch("[^,%s]+") do
        add_profile(pname, -14.0, -1.0)
      end
    end
  end

  for i = 1, #DEFAULT_PROFILES do
    local p = DEFAULT_PROFILES[i]
    add_profile(p.name, p.target_lufs, p.ceiling)
  end

  local cfg_default = Core.get_config("default_profile", "Streaming_Clean")
  add_profile(cfg_default, -14.0, -1.0)

  return list, by_name
end

-- ============================================================================
-- Non-Destructive Item Extraction Guard (shared helper)
-- ============================================================================

local function inspect_selected_audio_item()
  local count = reaper.CountSelectedMediaItems(0)
  if count <= 0 then
    return nil, "Please select an audio media item before running SGM Spectral Luthier Master."
  end

  local item = reaper.GetSelectedMediaItem(0, 0)
  if not item then
    return nil, "Selected media item could not be accessed."
  end

  local take = reaper.GetActiveTake(item)
  if not take then
    return nil, "Selected item is empty (no active take). Select an audio item and try again."
  end

  if reaper.TakeIsMIDI(take) then
    return nil, "Selected item is a MIDI take. SGM Spectral Luthier Master requires an audio item."
  end

  local source = reaper.GetMediaItemTake_Source(take)
  if not source then
    return nil, "Selected take has no PCM audio source."
  end

  local position = reaper.GetMediaItemInfo_Value(item, "D_POSITION")
  local length = reaper.GetMediaItemInfo_Value(item, "D_LENGTH")
  if not is_finite(length) or length <= 0.0 then
    return nil, "Selected audio item has zero length."
  end

  local startoffs = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS")
  local playrate = reaper.GetMediaItemTakeInfo_Value(take, "D_PLAYRATE")
  local pitch = reaper.GetMediaItemTakeInfo_Value(take, "D_PITCH")
  local loopsrc = reaper.GetMediaItemInfo_Value(item, "B_LOOPSRC")
  local sample_rate = reaper.GetMediaSourceSampleRate(source)
  local channels = reaper.GetMediaSourceNumChannels(source)
  if sample_rate <= 0 then sample_rate = 48000 end
  if channels <= 0 then channels = 2 end

  local take_fx_count = reaper.TakeFX_GetCount and reaper.TakeFX_GetCount(take) or 0
  local stretch_markers = reaper.GetTakeNumStretchMarkers and reaper.GetTakeNumStretchMarkers(take) or 0
  local source_type = reaper.GetMediaSourceType and tostring(reaper.GetMediaSourceType(source) or "") or ""
  local raw_filename = reaper.GetMediaSourceFileName(source) or ""
  local filename = Core.normalize_path(raw_filename)
  local _, guid = reaper.GetSetMediaItemInfo_String(item, "GUID", "", false)
  local take_name = reaper.GetTakeName(take) or "Audio"
  local track = reaper.GetMediaItem_Track(item)

  local is_wav_type = (source_type == "" or source_type:upper() == "WAVE")
  local is_wav_ext = filename:lower():match("%.wav$") ~= nil
  local file_present = filename ~= "" and reaper.file_exists(filename)

  local needs_export = (math.abs(playrate - 1.0) > 1e-6)
    or (math.abs(pitch or 0.0) > 1e-6)
    or (stretch_markers > 0)
    or (take_fx_count > 0)
    or (loopsrc ~= 0)
    or (startoffs < 0.0)
    or (not is_wav_type)
    or (not is_wav_ext)
    or (not file_present)

  return {
    item = item,
    take = take,
    source = source,
    track = track,
    guid = guid ~= "" and guid or "{ITEM-0001}",
    name = take_name ~= "" and take_name or "Audio",
    position = position,
    length = length,
    startoffs = startoffs,
    playrate = playrate,
    pitch = pitch or 0.0,
    loopsrc = loopsrc,
    sample_rate = math.floor(sample_rate),
    channels = math.floor(channels),
    take_fx_count = take_fx_count,
    stretch_markers = stretch_markers,
    source_type = source_type,
    filename = filename,
    needs_export = needs_export,
  }, nil
end

local function export_item_float32_wav_async(item_info, dest_wav, opts)
  local accessor = reaper.CreateTakeAudioAccessor(item_info.take)
  if not accessor then
    opts.on_error("Failed to create Take AudioAccessor for non-destructive export.")
    return
  end

  local closed = false
  local fh = nil
  local tmp_path = dest_wav .. ".tmp"

  local function cleanup(remove_tmp)
    if not closed then
      closed = true
      if fh then
        pcall(function() fh:close() end)
        fh = nil
      end
      pcall(reaper.DestroyAudioAccessor, accessor)
    end
    if remove_tmp then
      os.remove(tmp_path)
    end
  end

  reaper.atexit(function()
    cleanup(true)
  end)

  local sr = item_info.sample_rate
  local ch = item_info.channels
  local total_frames = math.max(1, math.floor(item_info.length * sr + 0.5))
  local block_align = ch * 4
  local byte_rate = sr * block_align
  local data_bytes = total_frames * block_align
  local chunk_size = 36 + data_bytes

  local open_err
  fh, open_err = io.open(tmp_path, "wb")
  if not fh then
    cleanup(true)
    opts.on_error("Failed to open temp 32-bit float WAV: " .. tostring(open_err))
    return
  end

  fh:write(string.pack("<c4I4c4", "RIFF", chunk_size, "WAVE"))
  fh:write(string.pack("<c4I4I2I2I4I4I2I2", "fmt ", 16, 3, ch, sr, byte_rate, block_align, 32))
  fh:write(string.pack("<c4I4", "data", data_bytes))

  local start_t = reaper.GetAudioAccessorStartTime(accessor)
  local frames_written = 0
  local buffer = reaper.new_array(EXPORT_CHUNK_FRAMES * ch)

  local function step_export()
    if opts.is_cancelled and opts.is_cancelled() then
      cleanup(true)
      return
    end

    local ok, err = pcall(function()
      if reaper.AudioAccessorValidateState(accessor) then
        error("AudioAccessor invalidated by project edit during export")
      end

      local remaining = total_frames - frames_written
      if remaining <= 0 then
        return "done"
      end

      local n_frames = math.min(EXPORT_CHUNK_FRAMES, remaining)
      local cur_time = start_t + (frames_written / sr)
      buffer.clear()
      local ret = reaper.GetAudioAccessorSamples(accessor, sr, ch, cur_time, n_frames, buffer)
      if ret < 0 then
        error("GetAudioAccessorSamples returned error code " .. tostring(ret))
      end

      local tbl = buffer.table(1, n_frames * ch)
      local packed = {}
      for i = 1, n_frames * ch do
        local s = tbl[i] or 0.0
        if not is_finite(s) then s = 0.0 end
        packed[i] = string.pack("<f", s)
      end
      fh:write(table.concat(packed))
      frames_written = frames_written + n_frames

      if opts.on_progress then
        opts.on_progress((frames_written / total_frames) * 100.0)
      end
      if frames_written >= total_frames then
        return "done"
      end
      return "more"
    end)

    if not ok then
      cleanup(true)
      opts.on_error("Non-destructive export failed: " .. tostring(err))
      return
    end

    if err == "done" then
      cleanup(false)
      os.remove(dest_wav)
      local ok_ren, ren_err = os.rename(tmp_path, dest_wav)
      if not ok_ren then
        os.remove(tmp_path)
        opts.on_error("Failed to finalize temp WAV: " .. tostring(ren_err))
        return
      end
      opts.on_done(dest_wav)
      return
    end

    reaper.defer(step_export)
  end

  reaper.defer(step_export)
end

-- ============================================================================
-- Deterministic Spectral Centroid (Hz) directly from WAV PCM/Float32 samples
-- ============================================================================

local function parse_wav_chunks(fh)
  local hdr = fh:read(12)
  if not hdr or #hdr < 12 then return nil end
  local riff, _, wave = string.unpack("<c4I4c4", hdr)
  if (riff ~= "RIFF" and riff ~= "RF64") or wave ~= "WAVE" then
    return nil
  end
  local fmt_info = nil
  local data_offset = nil
  local data_size = nil

  while true do
    local chdr = fh:read(8)
    if not chdr or #chdr < 8 then break end
    local cid, csize = string.unpack("<c4I4", chdr)
    local cur = fh:seek("cur")
    if cid == "fmt " and csize >= 16 then
      local fdata = fh:read(16)
      if fdata and #fdata == 16 then
        local afmt, nch, sr, _, blk, bps = string.unpack("<I2I2I4I4I2I2", fdata)
        fmt_info = { format = afmt, channels = nch, sr = sr, block_align = blk, bps = bps }
      end
      fh:seek("set", cur + csize + (csize & 1))
    elseif cid == "data" then
      data_offset = cur
      data_size = csize
      break
    else
      fh:seek("set", cur + csize + (csize & 1))
    end
  end

  if not fmt_info or not data_offset or not data_size or fmt_info.block_align <= 0 then
    return nil
  end
  return fmt_info, data_offset, data_size
end

local function decode_frame_mono(raw, offset, fmt)
  local ch = fmt.channels
  local bps = fmt.bps
  local sum = 0.0
  local pos = offset
  for _ = 1, ch do
    local s = 0.0
    if fmt.format == 1 and bps == 16 then
      local v = string.unpack("<i2", raw, pos)
      s = v / 32768.0
      pos = pos + 2
    elseif fmt.format == 1 and bps == 24 then
      local b1, b2, b3 = raw:byte(pos, pos + 2)
      local v = (b1 or 0) | ((b2 or 0) << 8) | ((b3 or 0) << 16)
      if v >= 0x800000 then v = v - 0x1000000 end
      s = v / 8388608.0
      pos = pos + 3
    elseif fmt.format == 3 and bps == 32 then
      s = string.unpack("<f", raw, pos)
      pos = pos + 4
    else
      pos = pos + math.floor(bps / 8)
    end
    sum = sum + s
  end
  return sum / ch
end

local function compute_wav_spectral_centroid_hz(wav_path)
  if type(wav_path) ~= "string" or wav_path == "" then
    return nil
  end
  local fh = io.open(wav_path, "rb")
  if not fh then
    return nil
  end

  local fmt, data_offset, data_size = parse_wav_chunks(fh)
  if not fmt then
    fh:close()
    return nil
  end

  local total_frames = math.floor(data_size / fmt.block_align)
  if total_frames < CENTROID_FFT_N then
    fh:close()
    return nil
  end

  local n = CENTROID_FFT_N
  local half_n = math.floor(n / 2)
  local hann = {}
  for i = 0, n - 1 do
    hann[i + 1] = 0.5 * (1.0 - math.cos((2.0 * math.pi * i) / (n - 1)))
  end

  local weighted_sum = 0.0
  local mag_sum = 0.0
  local usable = total_frames - n
  local count = math.min(CENTROID_FRAMES, math.max(1, math.floor(total_frames / n)))

  for idx = 1, count do
    local frame_start = math.floor(((idx - 0.5) / count) * usable)
    fh:seek("set", data_offset + frame_start * fmt.block_align)
    local raw = fh:read(n * fmt.block_align)
    if raw and #raw >= n * fmt.block_align then
      local x = {}
      for f = 0, n - 1 do
        x[f + 1] = decode_frame_mono(raw, f * fmt.block_align + 1, fmt) * hann[f + 1]
      end
      for k = 1, half_n do
        local re, im = 0.0, 0.0
        local step = -2.0 * math.pi * k / n
        for t = 0, n - 1 do
          local ang = step * t
          re = re + x[t + 1] * math.cos(ang)
          im = im + x[t + 1] * math.sin(ang)
        end
        local mag = math.sqrt(re * re + im * im)
        local freq = (k * fmt.sr) / n
        weighted_sum = weighted_sum + freq * mag
        mag_sum = mag_sum + mag
      end
    end
  end

  fh:close()
  if mag_sum <= 1e-12 then
    return 0.0
  end
  return weighted_sum / mag_sum
end

-- ============================================================================
-- A/B Loudness-Matched Track Import, MasterReceipt Persistence & Report Table
-- ============================================================================

local function fmt_num(val, suffix)
  if not is_finite(val) then
    return "N/A"
  end
  return string.format("%.2f%s", val, suffix or "")
end

local function compute_plr(metrics)
  if type(metrics) ~= "table" then return nil end
  if is_finite(metrics.true_peak_dbtp) and is_finite(metrics.lufs_i) then
    return metrics.true_peak_dbtp - metrics.lufs_i
  end
  return nil
end

local function compute_loudness_match(in_metrics, out_metrics)
  local in_lufs = type(in_metrics) == "table" and in_metrics.lufs_i or nil
  local out_lufs = type(out_metrics) == "table" and out_metrics.lufs_i or nil
  if is_finite(in_lufs) and is_finite(out_lufs) then
    local diff_db = clamp(in_lufs - out_lufs, -24.0, 24.0)
    return diff_db, 10.0 ^ (diff_db / 20.0)
  end
  return 0.0, 1.0
end

local function build_report_rows(receipt, in_wav, out_wav, match_db)
  local in_m = type(receipt) == "table" and receipt.input_metrics or {}
  local out_m = type(receipt) == "table" and receipt.output_metrics or {}
  local in_plr = compute_plr(in_m)
  local out_plr = compute_plr(out_m)
  local in_cent = compute_wav_spectral_centroid_hz(in_wav)
  local out_cent = compute_wav_spectral_centroid_hz(out_wav)

  local function delta_str(a, b, suffix)
    if is_finite(a) and is_finite(b) then
      return string.format("%+.2f%s", b - a, suffix or "")
    end
    return "N/A"
  end

  return {
    {
      metric = "Integrated Loudness (LUFS-I)",
      before = fmt_num(in_m.lufs_i, " LUFS"),
      after = fmt_num(out_m.lufs_i, " LUFS"),
      delta = delta_str(in_m.lufs_i, out_m.lufs_i, " LU"),
    },
    {
      metric = "PLR (Peak-to-Loudness Ratio)",
      before = fmt_num(in_plr, " dB"),
      after = fmt_num(out_plr, " dB"),
      delta = delta_str(in_plr, out_plr, " dB"),
    },
    {
      metric = "Spectral Centroid",
      before = fmt_num(in_cent, " Hz"),
      after = fmt_num(out_cent, " Hz"),
      delta = delta_str(in_cent, out_cent, " Hz"),
    },
    {
      metric = "True Peak",
      before = fmt_num(in_m.true_peak_dbtp, " dBTP"),
      after = fmt_num(out_m.true_peak_dbtp, " dBTP"),
      delta = delta_str(in_m.true_peak_dbtp, out_m.true_peak_dbtp, " dB"),
    },
    {
      metric = "A/B Loudness Match Gain",
      before = "0.00 dB",
      after = string.format("%+.2f dB", match_db or 0.0),
      delta = "Applied to A/B Track",
    },
  }
end

local function log_report_table(profile_name, rows)
  local lines = {
    "============================================================================",
    "SGM Spectral Luthier Master Report | Profile: " .. tostring(profile_name),
    "----------------------------------------------------------------------------",
    string.format("%-32s | %-14s | %-14s | %-14s", "Metric", "Before", "After", "Delta"),
    "----------------------------------------------------------------------------",
  }
  for i = 1, #rows do
    local r = rows[i]
    lines[#lines + 1] = string.format("%-32s | %-14s | %-14s | %-14s", r.metric, r.before, r.after, r.delta)
  end
  lines[#lines + 1] = "============================================================================"
  Core.log("INFO", "\n" .. table.concat(lines, "\n"))
end

local function import_master_ab_atomic(item_info, master_wav, profile_name, receipt, match_db, match_vol)
  local ok, err = Core.with_atomic_undo(UNDO_DESC, UNDO_FLAGS, function()
    local tr_idx = reaper.CountTracks(0)
    reaper.InsertTrackAtIndex(tr_idx, true)
    local ab_tr = reaper.GetTrack(0, tr_idx)
    if not ab_tr then
      error("Failed to create dedicated A/B reference track")
    end

    local tr_name = string.format("MASTER A/B [%s] (%+.1f dB match)", profile_name, match_db)
    reaper.GetSetMediaTrackInfo_String(ab_tr, "P_NAME", tr_name, true)
    reaper.SetMediaTrackInfo_Value(ab_tr, "I_FOLDERDEPTH", 0)
    reaper.SetMediaTrackInfo_Value(ab_tr, "D_VOL", match_vol)
    reaper.SetTrackColor(ab_tr, reaper.ColorToNative(235, 175, 52) | 0x1000000)

    local new_item = reaper.AddMediaItemToTrack(ab_tr)
    local new_take = reaper.AddTakeToMediaItem(new_item)
    local pcm_src = reaper.PCM_Source_CreateFromFile(master_wav)
    if not pcm_src then
      error("PCM_Source_CreateFromFile failed for " .. tostring(master_wav))
    end

    reaper.SetMediaItemTake_Source(new_take, pcm_src)
    reaper.SetMediaItemInfo_Value(new_item, "D_POSITION", item_info.position)
    reaper.SetMediaItemInfo_Value(new_item, "D_LENGTH", item_info.length)
    reaper.SetMediaItemInfo_Value(new_item, "C_BEATATTACHMODE", 0)
    reaper.SetMediaItemTakeInfo_Value(new_take, "D_PLAYRATE", 1.0)
    reaper.SetMediaItemTakeInfo_Value(new_take, "D_STARTOFFS", 0.0)
    reaper.GetSetMediaItemTakeInfo_String(
      new_take, "P_NAME", item_info.name .. " [Master " .. profile_name .. "]", true
    )
    if reaper.UpdateItemInProject then
      reaper.UpdateItemInProject(new_item)
    end

    if type(receipt) == "table" then
      local ok_s, s_err = Core.set_proj_json("master_receipt_" .. item_info.guid, receipt, 0)
      if not ok_s then
        error("Failed saving MasterReceipt to ProjExtState: " .. tostring(s_err))
      end
      Core.set_proj_json("last_master_receipt", receipt, 0)
    end
  end)

  if not ok then
    Core.log("ERROR", "Failed importing mastered A/B track: " .. tostring(err))
  end
  return ok, err
end

-- ============================================================================
-- Main Workflow (ReaImGui Interactive UI + GetUserInputs Console Fallback)
-- ============================================================================

local function main()
  local ok_ver, ver_err = Core.check_reaper_version()
  if not ok_ver then
    Core.log("ERROR", ver_err)
    return
  end

  local item_info, guard_err = inspect_selected_audio_item()
  if not item_info then
    Core.log("WARN", guard_err)
    if reaper.MB then
      reaper.MB(guard_err, "SGM Spectral Luthier Master", 0)
    end
    return
  end

  local profiles, profiles_by_name = load_available_profiles()
  local default_prof = Core.get_config("default_profile", profiles[1].name)
  if not profiles_by_name[default_prof] then
    default_prof = profiles[1].name
  end
  local default_ceiling = clamp(Core.get_number_config("default_ceiling_dbtp", -1.0), -24.0, 0.0)

  local _, _, section_id, cmd_id = nil, nil, nil, nil
  if reaper.get_action_context then
    _, _, section_id, cmd_id = reaper.get_action_context()
  end

  local function set_toggle(val)
    if section_id and cmd_id and reaper.SetToggleCommandState then
      reaper.SetToggleCommandState(section_id, cmd_id, val)
      if reaper.RefreshToolbar2 then
        reaper.RefreshToolbar2(section_id, cmd_id)
      end
    end
  end

  local state = {
    phase = "configure", -- configure | running | done | error
    selected_profile = default_prof,
    ceiling_dbtp = default_ceiling,
    target_lufs = profiles_by_name[default_prof].target_lufs,
    active = true,
    cancelled = false,
    progress_pct = 0.0,
    stage = "idle",
    last_logged_stage = "",
    error_msg = nil,
    job_id = nil,
    job_dir = nil,
    effective_input_wav = item_info.filename,
    job_handle = nil,
    report_rows = nil,
    ctx = nil,
    has_imgui = (reaper.ImGui_CreateContext ~= nil),
  }

  local function close_ui()
    state.active = false
    set_toggle(0)
    if state.ctx and reaper.ImGui_DestroyContext then
      pcall(reaper.ImGui_DestroyContext, state.ctx)
    end
    state.ctx = nil
  end

  local function cancel_job(reason)
    if state.cancelled then return end
    state.cancelled = true
    if state.job_handle then
      state.job_handle.cancel(reason or "user_cancel")
    elseif state.job_dir then
      Core.worker.write_cancel_flag(state.job_dir, reason or "user_cancel")
    end
    Core.log("WARN", "Mastering cancelled (" .. tostring(reason or "user_cancel") .. ").")
    close_ui()
  end

  reaper.atexit(function()
    if state.phase == "running" and not state.cancelled then
      cancel_job("script_atexit")
    else
      set_toggle(0)
    end
  end)

  local function launch_master_worker(input_wav, slice_start, slice_len)
    if state.cancelled then return end
    state.effective_input_wav = input_wav
    state.stage = "queued"
    state.progress_pct = 0.0

    local ceiling = clamp(tonumber(state.ceiling_dbtp) or -1.0, -24.0, 0.0)
    local t_lufs = clamp(tonumber(state.target_lufs) or -14.0, -60.0, 0.0)

    state.job_handle = Core.worker.submit_job({
      op = "master",
      job_id = state.job_id,
      job_dir = state.job_dir,
      input_wav = input_wav,
      profile = state.selected_profile,
      sample_rate = item_info.sample_rate,
      channels = item_info.channels,
      slice_start_sec = slice_start,
      slice_len_sec = slice_len,
      true_peak_ceiling_dbtp = ceiling,
      target_lufs = t_lufs,
      on_progress = function(st)
        if state.cancelled then return end
        state.progress_pct = tonumber(st.progress_pct) or state.progress_pct
        state.stage = tostring(st.stage or st.state or "running")
        if not state.has_imgui and state.stage ~= state.last_logged_stage then
          state.last_logged_stage = state.stage
          Core.log("INFO", string.format("Master [%.0f%%] %s", state.progress_pct, state.stage))
        end
      end,
      on_complete = function(st, receipt)
        if state.cancelled then return end
        local out_wav = (type(receipt) == "table" and receipt.output_wav)
          or (st and type(st.outputs) == "table" and st.outputs.output_wav)
          or Core.join_path(state.job_dir, "master.wav")
        out_wav = Core.normalize_path(out_wav)

        local in_m = type(receipt) == "table" and receipt.input_metrics or nil
        local out_m = type(receipt) == "table" and receipt.output_metrics or nil
        local match_db, match_vol = compute_loudness_match(in_m, out_m)

        local ok_imp = import_master_ab_atomic(
          item_info, out_wav, state.selected_profile, receipt, match_db, match_vol
        )
        if ok_imp then
          state.report_rows = build_report_rows(receipt, state.effective_input_wav, out_wav, match_db)
          log_report_table(state.selected_profile, state.report_rows)
        end

        state.phase = "done"
        set_toggle(0)
        if not state.has_imgui then
          close_ui()
        end
      end,
      on_cancel = function()
        state.cancelled = true
        Core.log("WARN", "Mastering worker reported cancelled; no project changes applied.")
        close_ui()
      end,
      on_error = function(err_msg)
        if state.cancelled then return end
        state.phase = "error"
        state.error_msg = tostring(err_msg)
        Core.log("ERROR", "Mastering failed: " .. state.error_msg)
        if not state.has_imgui then
          if reaper.MB then
            reaper.MB("SGM Spectral Luthier Master failed:\n" .. state.error_msg, "SGM Mastering", 0)
          end
          close_ui()
        end
      end,
    })
  end

  local function begin_mastering()
    state.phase = "running"
    state.job_id = make_job_id("master")
    state.job_dir = Core.ensure_dir(Core.join_path(Core.get_jobs_dir(), state.job_id))
    set_toggle(1)

    if item_info.needs_export then
      state.stage = "exporting_32f_wav"
      Core.log("INFO", "Item has modifications/compression; exporting non-destructive 32-bit float temp WAV.")
      local temp_wav = Core.join_path(state.job_dir, "input_rendered_32f.wav")
      export_item_float32_wav_async(item_info, temp_wav, {
        is_cancelled = function() return state.cancelled end,
        on_progress = function(pct)
          state.progress_pct = pct * 0.15
        end,
        on_done = function(exported_path)
          launch_master_worker(exported_path, 0.0, item_info.length)
        end,
        on_error = function(err_msg)
          state.phase = "error"
          state.error_msg = tostring(err_msg)
          Core.log("ERROR", state.error_msg)
          if not state.has_imgui then
            close_ui()
          end
        end,
      })
    else
      launch_master_worker(item_info.filename, item_info.startoffs, item_info.length)
    end
  end

  if state.has_imgui then
    local ok_ctx, ctx = pcall(reaper.ImGui_CreateContext, "SGM Spectral Luthier Master")
    if ok_ctx and ctx then
      state.ctx = ctx
    else
      state.has_imgui = false
    end
  end

  if not state.has_imgui then
    -- Graceful native REAPER GetUserInputs fallback when ReaImGui is not installed
    local defaults_csv = string.format(
      "%s,%.1f,%.1f",
      state.selected_profile,
      state.ceiling_dbtp,
      state.target_lufs
    )
    if reaper.GetUserInputs then
      local ok_in, vals = reaper.GetUserInputs(
        "SGM Spectral Luthier Master",
        3,
        "Profile,True Peak Ceiling (dBTP),Target LUFS",
        defaults_csv
      )
      if not ok_in then
        Core.log("INFO", "Mastering cancelled by user in input dialog.")
        return
      end
      local p_in, c_in, l_in = tostring(vals or ""):match("^([^,]*),([^,]*),([^,]*)$")
      if p_in and p_in ~= "" then
        state.selected_profile = p_in:match("^%s*(.-)%s*$")
      end
      if tonumber(c_in) then
        state.ceiling_dbtp = clamp(tonumber(c_in), -24.0, 0.0)
      end
      if tonumber(l_in) then
        state.target_lufs = clamp(tonumber(l_in), -60.0, 0.0)
      elseif profiles_by_name[state.selected_profile] then
        state.target_lufs = profiles_by_name[state.selected_profile].target_lufs
      end
    end
    begin_mastering()
    return
  end

  local function render_report_table(ctx)
    if not state.report_rows or not reaper.ImGui_BeginTable then
      return
    end
    local flags = 0
    if reaper.ImGui_TableFlags_Borders then flags = flags | reaper.ImGui_TableFlags_Borders() end
    if reaper.ImGui_TableFlags_RowBg then flags = flags | reaper.ImGui_TableFlags_RowBg() end
    if reaper.ImGui_BeginTable(ctx, "master_report_table", 4, flags) then
      reaper.ImGui_TableSetupColumn(ctx, "Metric")
      reaper.ImGui_TableSetupColumn(ctx, "Before")
      reaper.ImGui_TableSetupColumn(ctx, "After")
      reaper.ImGui_TableSetupColumn(ctx, "Delta")
      reaper.ImGui_TableHeadersRow(ctx)
      for i = 1, #state.report_rows do
        local row = state.report_rows[i]
        reaper.ImGui_TableNextRow(ctx)
        reaper.ImGui_TableSetColumnIndex(ctx, 0)
        reaper.ImGui_Text(ctx, row.metric)
        reaper.ImGui_TableSetColumnIndex(ctx, 1)
        reaper.ImGui_Text(ctx, row.before)
        reaper.ImGui_TableSetColumnIndex(ctx, 2)
        reaper.ImGui_Text(ctx, row.after)
        reaper.ImGui_TableSetColumnIndex(ctx, 3)
        reaper.ImGui_Text(ctx, row.delta)
      end
      reaper.ImGui_EndTable(ctx)
    end
  end

  local function ui_loop()
    if not state.active or not state.ctx then
      return
    end
    local ctx = state.ctx
    if reaper.ImGui_SetNextWindowSize then
      local cond = reaper.ImGui_Cond_FirstUseEver and reaper.ImGui_Cond_FirstUseEver() or 0
      reaper.ImGui_SetNextWindowSize(ctx, 560, 320, cond)
    end

    local visible, open = reaper.ImGui_Begin(ctx, "SGM Spectral Luthier Master", true)
    if visible then
      reaper.ImGui_Text(ctx, "Source Item: " .. item_info.name)
      if reaper.ImGui_Separator then reaper.ImGui_Separator(ctx) end

      if state.phase == "configure" then
        if reaper.ImGui_BeginCombo and reaper.ImGui_BeginCombo(ctx, "Profile", state.selected_profile) then
          for i = 1, #profiles do
            local p = profiles[i]
            local selected = (p.name == state.selected_profile)
            if reaper.ImGui_Selectable(ctx, p.name, selected) then
              state.selected_profile = p.name
              state.target_lufs = p.target_lufs
              state.ceiling_dbtp = p.ceiling
            end
            if selected and reaper.ImGui_SetItemDefaultFocus then
              reaper.ImGui_SetItemDefaultFocus(ctx)
            end
          end
          reaper.ImGui_EndCombo(ctx)
        end

        if reaper.ImGui_InputDouble then
          local ch_c, new_c = reaper.ImGui_InputDouble(
            ctx, "True Peak Ceiling (dBTP)", state.ceiling_dbtp, 0.1, 0.5, "%.2f"
          )
          if ch_c then
            state.ceiling_dbtp = clamp(new_c, -24.0, 0.0)
          end
          local ch_l, new_l = reaper.ImGui_InputDouble(
            ctx, "Target Loudness (LUFS-I)", state.target_lufs, 0.5, 1.0, "%.1f"
          )
          if ch_l then
            state.target_lufs = clamp(new_l, -60.0, 0.0)
          end
        end

        if reaper.ImGui_Spacing then reaper.ImGui_Spacing(ctx) end
        if reaper.ImGui_Button(ctx, "Start Mastering") then
          begin_mastering()
        end
        if reaper.ImGui_SameLine then reaper.ImGui_SameLine(ctx) end
        if reaper.ImGui_Button(ctx, "Close") then
          close_ui()
        end
      elseif state.phase == "running" then
        reaper.ImGui_Text(ctx, "Profile: " .. state.selected_profile)
        reaper.ImGui_Text(ctx, "Stage: " .. tostring(state.stage))
        local frac = clamp((state.progress_pct or 0.0) / 100.0, 0.0, 1.0)
        if reaper.ImGui_ProgressBar then
          reaper.ImGui_ProgressBar(ctx, frac, -1, 0, string.format("%.0f%%", frac * 100.0))
        end
        if reaper.ImGui_Button(ctx, "Cancel") then
          cancel_job("user_cancel_button")
        end
      elseif state.phase == "done" then
        reaper.ImGui_Text(ctx, "Mastering Complete — Loudness-Matched A/B Track Imported")
        render_report_table(ctx)
        if reaper.ImGui_Spacing then reaper.ImGui_Spacing(ctx) end
        if reaper.ImGui_Button(ctx, "Close") then
          close_ui()
        end
      elseif state.phase == "error" then
        if reaper.ImGui_TextWrapped then
          reaper.ImGui_TextWrapped(ctx, "Error: " .. tostring(state.error_msg or "Unknown error"))
        else
          reaper.ImGui_Text(ctx, "Error: " .. tostring(state.error_msg or "Unknown error"))
        end
        if reaper.ImGui_Button(ctx, "Close") then
          close_ui()
        end
      end
      reaper.ImGui_End(ctx)
    end

    if not open then
      if state.phase == "running" then
        cancel_job("user_closed_window")
      else
        close_ui()
      end
      return
    end

    if state.active then
      reaper.defer(ui_loop)
    end
  end

  reaper.defer(ui_loop)
end

main()
