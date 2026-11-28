-- @description SGM Neural Stem Split (Non-Blocking 4-Stem Separator)
-- @author Scott Mills / SGM Studios
-- @version 1.0.0
-- @changelog
--   - Initial release of non-blocking neural stem splitter with non-destructive item extraction guard,
--     ReaImGui progress/cancel UI with console/toggle fallback, and deterministic time-based track placement.
-- @about
--   # SGM Neural Stem Split
--   Non-blocking 4-stem neural audio splitter (Drums, Bass, Vocals, Other) for REAPER >= 7.0 (Lua 5.4).
--   - Validates selected media item (rejects MIDI/empty items before opening any undo block).
--   - Automatically detects stretched, pitch-shifted, looped, Take-FX, or compressed items and renders a
--     non-destructive 32-bit float temporary WAV via REAPER AudioAccessor; otherwise passes exact
--     [D_STARTOFFS, D_LENGTH] slice parameters to the worker.
--   - Runs asynchronously via worker_client.lua (ExecProcess timeout -1) with live progress & Cancel
--     (ReaImGui if installed, graceful console/toggle fallback if missing).
--   - Places 4 stems inside a balanced parent folder track (1 + 0 + 0 + 0 + (-1) == 0) using explicit
--     AddMediaItemToTrack/AddTakeToMediaItem/PCM_Source_CreateFromFile with C_BEATATTACHMODE = 0 and
--     D_PLAYRATE = 1.0 inside a single atomic Undo_BeginBlock2/EndBlock2(0, "SGM: Neural Stem Split", 1 | 2).

local UNDO_DESC = "SGM: Neural Stem Split"
local UNDO_FLAGS = 1 | 2 -- UNDO_STATE_TRACKCFG | UNDO_STATE_ITEMS
local EXPORT_CHUNK_FRAMES = 16384

local STEM_SPECS = {
  { key = "drums",  label = "Drums",  r = 224, g = 86,  b = 76  },
  { key = "bass",   label = "Bass",   r = 66,  g = 135, b = 245 },
  { key = "vocals", label = "Vocals", r = 178, g = 102, b = 255 },
  { key = "other",  label = "Other",  r = 56,  g = 186, b = 138 },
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
  error("SGM_Neural_Stem_Split: SGM_Luthier_Core.lua not found. Install via ReaPack.")
end

local Core = load_core()

local function is_finite(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function make_job_id(op)
  local t = math.floor((reaper.time_precise() or os.time()) * 1000)
  local r = math.random(1000, 9999)
  return string.format("%s-%d-%d", tostring(op), t, r)
end

-- ============================================================================
-- Non-Destructive Item Extraction Guard (shared helper)
-- ============================================================================

local function inspect_selected_audio_item()
  local count = reaper.CountSelectedMediaItems(0)
  if count <= 0 then
    return nil, "Please select an audio media item before running SGM Neural Stem Split."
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
    return nil, "Selected item is a MIDI take. SGM Neural Stem Split requires an audio item."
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

-- Chunked non-destructive AudioAccessor export to 32-bit IEEE float temp WAV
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
  local bytes_per_sample = 4
  local block_align = ch * bytes_per_sample
  local byte_rate = sr * block_align
  local data_bytes = total_frames * block_align
  local chunk_size = 36 + data_bytes

  local open_err
  fh, open_err = io.open(tmp_path, "wb")
  if not fh then
    cleanup(true)
    opts.on_error("Failed to open temp 32-bit float WAV for writing: " .. tostring(open_err))
    return
  end

  -- Write standard 44-byte RIFF/WAVE IEEE 32-bit float header (audio_format = 3)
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
-- Deterministic Stem Track & Item Placement (Explicit Track/Item/Take API)
-- ============================================================================

local function resolve_stem_paths(job_dir, status, receipt)
  local map = {}
  local from_status = status and type(status.outputs) == "table" and type(status.outputs.stems) == "table"
    and status.outputs.stems or nil
  local from_receipt = type(receipt) == "table" and type(receipt.stems) == "table" and receipt.stems or nil

  for i = 1, #STEM_SPECS do
    local key = STEM_SPECS[i].key
    local path = (from_status and from_status[key])
      or (from_receipt and from_receipt[key])
      or Core.join_path(job_dir, "stem_" .. key .. ".wav")
    map[key] = Core.normalize_path(path)
  end
  return map
end

local function place_stems_atomic(item_info, stem_paths)
  local ok, err = Core.with_atomic_undo(UNDO_DESC, UNDO_FLAGS, function()
    local base_idx = reaper.CountTracks(0)

    -- 1) Parent folder track (I_FOLDERDEPTH = 1)
    reaper.InsertTrackAtIndex(base_idx, true)
    local parent_tr = reaper.GetTrack(0, base_idx)
    if not parent_tr then
      error("Failed to create parent stem folder track")
    end
    reaper.GetSetMediaTrackInfo_String(parent_tr, "P_NAME", item_info.name .. " [Stems]", true)
    reaper.SetMediaTrackInfo_Value(parent_tr, "I_FOLDERDEPTH", 1)
    reaper.SetTrackColor(parent_tr, reaper.ColorToNative(90, 110, 140) | 0x1000000)

    -- 2) 4 child tracks: Drums (0), Bass (0), Vocals (0), Other (-1) => sum == 0
    for i = 1, #STEM_SPECS do
      local spec = STEM_SPECS[i]
      local tr_idx = base_idx + i
      reaper.InsertTrackAtIndex(tr_idx, true)
      local child_tr = reaper.GetTrack(0, tr_idx)
      if not child_tr then
        error("Failed to create stem track for " .. spec.label)
      end

      local depth = (i == #STEM_SPECS) and -1 or 0
      reaper.GetSetMediaTrackInfo_String(child_tr, "P_NAME", spec.label, true)
      reaper.SetMediaTrackInfo_Value(child_tr, "I_FOLDERDEPTH", depth)
      reaper.SetTrackColor(child_tr, reaper.ColorToNative(spec.r, spec.g, spec.b) | 0x1000000)

      local stem_path = stem_paths[spec.key]
      if not stem_path or stem_path == "" then
        error("Missing stem audio path for " .. spec.label)
      end

      local new_item = reaper.AddMediaItemToTrack(child_tr)
      local new_take = reaper.AddTakeToMediaItem(new_item)
      local pcm_src = reaper.PCM_Source_CreateFromFile(stem_path)
      if not pcm_src then
        error("PCM_Source_CreateFromFile failed for " .. stem_path)
      end

      reaper.SetMediaItemTake_Source(new_take, pcm_src)
      reaper.SetMediaItemInfo_Value(new_item, "D_POSITION", item_info.position)
      reaper.SetMediaItemInfo_Value(new_item, "D_LENGTH", item_info.length)
      reaper.SetMediaItemInfo_Value(new_item, "C_BEATATTACHMODE", 0)
      reaper.SetMediaItemTakeInfo_Value(new_take, "D_PLAYRATE", 1.0)
      reaper.SetMediaItemTakeInfo_Value(new_take, "D_STARTOFFS", 0.0)
      reaper.GetSetMediaItemTakeInfo_String(new_take, "P_NAME", item_info.name .. " - " .. spec.label, true)
      if reaper.UpdateItemInProject then
        reaper.UpdateItemInProject(new_item)
      end
    end
  end)

  if not ok then
    Core.log("ERROR", "Failed placing neural stems: " .. tostring(err))
  else
    Core.log("INFO", string.format(
      "Placed 4 stems for '%s' at %.3fs (len=%.3fs, C_BEATATTACHMODE=0).",
      item_info.name, item_info.position, item_info.length
    ))
  end
  return ok, err
end

-- ============================================================================
-- Main Non-Blocking Execution + ReaImGui / Console-Toggle UI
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
      reaper.MB(guard_err, "SGM Neural Stem Split", 0)
    end
    return
  end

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

  local job_id = make_job_id("split")
  local job_dir = Core.ensure_dir(Core.join_path(Core.get_jobs_dir(), job_id))

  local state = {
    active = true,
    cancelled = false,
    progress_pct = 0.0,
    stage = item_info.needs_export and "exporting_32f_wav" or "launching_worker",
    last_logged_stage = "",
    error_msg = nil,
    job_handle = nil,
    ctx = nil,
    has_imgui = (reaper.ImGui_CreateContext ~= nil),
  }

  local function finish_ui()
    state.active = false
    set_toggle(0)
    if state.ctx and reaper.ImGui_DestroyContext then
      pcall(reaper.ImGui_DestroyContext, state.ctx)
    end
    state.ctx = nil
  end

  local function cancel_all(reason)
    if state.cancelled then
      return
    end
    state.cancelled = true
    state.active = false
    if state.job_handle then
      state.job_handle.cancel(reason or "user_cancel")
    else
      Core.worker.write_cancel_flag(job_dir, reason or "user_cancel")
    end
    Core.log("WARN", "Neural Stem Split cancelled (" .. tostring(reason or "user_cancel") .. ").")
    finish_ui()
  end

  set_toggle(1)
  reaper.atexit(function()
    if state.active then
      cancel_all("script_atexit")
    else
      set_toggle(0)
    end
  end)

  if state.has_imgui then
    local ok_ctx, ctx = pcall(reaper.ImGui_CreateContext, "SGM Neural Stem Split")
    if ok_ctx and ctx then
      state.ctx = ctx
    else
      state.has_imgui = false
    end
  else
    Core.log("INFO", "ReaImGui not detected; using console/toggle progress fallback for Neural Stem Split.")
  end

  local function launch_split_worker(input_wav, slice_start, slice_len)
    if state.cancelled then
      return
    end
    state.stage = "queued"
    state.progress_pct = 0.0

    state.job_handle = Core.worker.submit_job({
      op = "split",
      job_id = job_id,
      job_dir = job_dir,
      input_wav = input_wav,
      sample_rate = item_info.sample_rate,
      channels = item_info.channels,
      slice_start_sec = slice_start,
      slice_len_sec = slice_len,
      on_progress = function(st)
        if state.cancelled then return end
        state.progress_pct = tonumber(st.progress_pct) or state.progress_pct
        state.stage = tostring(st.stage or st.state or "running")
        if not state.has_imgui and state.stage ~= state.last_logged_stage then
          state.last_logged_stage = state.stage
          Core.log("INFO", string.format("Stem Split [%.0f%%] %s", state.progress_pct, state.stage))
        end
      end,
      on_complete = function(st, receipt)
        if state.cancelled then return end
        local stem_paths = resolve_stem_paths(job_dir, st, receipt)
        place_stems_atomic(item_info, stem_paths)
        finish_ui()
      end,
      on_cancel = function()
        state.cancelled = true
        Core.log("WARN", "Stem Split worker reported cancelled; no project changes applied.")
        finish_ui()
      end,
      on_error = function(err_msg)
        if state.cancelled then return end
        state.error_msg = tostring(err_msg)
        Core.log("ERROR", "Stem Split failed: " .. state.error_msg)
        if reaper.MB then
          reaper.MB("SGM Neural Stem Split failed:\n" .. state.error_msg, "SGM Neural Stem Split", 0)
        end
        finish_ui()
      end,
    })
  end

  if item_info.needs_export then
    Core.log("INFO", "Item has modifications/compression; exporting non-destructive 32-bit float temp WAV.")
    local temp_wav = Core.join_path(job_dir, "input_rendered_32f.wav")
    export_item_float32_wav_async(item_info, temp_wav, {
      is_cancelled = function() return state.cancelled end,
      on_progress = function(pct)
        state.stage = "exporting_32f_wav"
        state.progress_pct = pct * 0.15
      end,
      on_done = function(exported_path)
        launch_split_worker(exported_path, 0.0, item_info.length)
      end,
      on_error = function(err_msg)
        state.error_msg = tostring(err_msg)
        Core.log("ERROR", state.error_msg)
        if reaper.MB then
          reaper.MB(state.error_msg, "SGM Neural Stem Split", 0)
        end
        finish_ui()
      end,
    })
  else
    launch_split_worker(item_info.filename, item_info.startoffs, item_info.length)
  end

  if state.has_imgui and state.ctx then
    local function ui_loop()
      if not state.active or not state.ctx then
        return
      end
      if reaper.ImGui_SetNextWindowSize then
        local cond = reaper.ImGui_Cond_FirstUseEver and reaper.ImGui_Cond_FirstUseEver() or 0
        reaper.ImGui_SetNextWindowSize(state.ctx, 420, 160, cond)
      end
      local visible, open = reaper.ImGui_Begin(state.ctx, "SGM Neural Stem Split", true)
      if visible then
        reaper.ImGui_Text(state.ctx, "Item: " .. item_info.name)
        reaper.ImGui_Text(state.ctx, "Stage: " .. tostring(state.stage))
        local frac = math.max(0.0, math.min(1.0, (state.progress_pct or 0.0) / 100.0))
        if reaper.ImGui_ProgressBar then
          reaper.ImGui_ProgressBar(state.ctx, frac, -1, 0, string.format("%.0f%%", frac * 100.0))
        end
        if reaper.ImGui_Spacing then reaper.ImGui_Spacing(state.ctx) end
        if reaper.ImGui_Button(state.ctx, "Cancel") then
          cancel_all("user_cancel_button")
        end
        reaper.ImGui_End(state.ctx)
      end
      if not open and state.active then
        cancel_all("user_closed_window")
        return
      end
      if state.active then
        reaper.defer(ui_loop)
      end
    end
    reaper.defer(ui_loop)
  end
end

main()
