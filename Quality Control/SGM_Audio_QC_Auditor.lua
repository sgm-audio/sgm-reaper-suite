-- @description SGM Audio QC Auditor
-- @author Scott Mills / SGM Studios
-- @version 1.0.0
-- @changelog
--   - Initial release of zero-dependency Pure-Lua BS.1770/True Peak/DC/Noise-Floor/Clip Audio QC Auditor.
-- @about
--   # SGM Audio QC Auditor
--   Offline, zero-dependency audio quality control auditor for REAPER >= 7.0 (Lua 5.4).
--   Computes BS.1770 LUFS-I, LUFS-S max, and True Peak via REAPER's C++ CalculateNormalization API,
--   and scans DC offset, 10th-percentile windowed frame RMS noise floor, floating-point overs, and
--   flat-top hard-clip timestamps via chunked defer() AudioAccessor reads.
--   Optionally delegates to `sgm-luthier audit` when deep QC mode is enabled in ExtState.
--   Applies track pass/fail color, drops clip markers, and saves JSON AuditReceipt via SetProjExtState
--   inside a single atomic Undo_BeginBlock2 / Undo_EndBlock2 block with balanced PreventUIRefresh.

local SCHEMA_VERSION = "1.0.0"
local DB_FLOOR = -120.0
local MIN_LUFS_DURATION_SEC = 0.4
local MIN_SHORT_TERM_DURATION_SEC = 3.0
local SILENCE_PEAK_DBFS = -90.0
local MAX_DC_OFFSET = 0.01
local MAX_NOISE_FLOOR_P10_DB = -40.0
local HARD_CLIP_THRESHOLD = 0.999
local HARD_CLIP_MAX_ABS = 1.0 + 1e-5
local HARD_CLIP_MIN_SAMPLES = 3
local HARD_CLIP_FLAT_TOL = 1e-5
local NOISE_WINDOW_MS = 50.0
local NOISE_OVERLAP = 0.5
local CHUNK_FRAMES = 16384
local UNDO_DESC = "SGM: Audio QC Audit"
local UNDO_FLAGS = 1 | 8 -- UNDO_STATE_TRACKCFG | UNDO_STATE_MISCCFG

-- Locate and load shared SGM_Luthier_Core library (without re-providing any Libraries/ files)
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
  error("SGM_Audio_QC_Auditor: SGM_Luthier_Core.lua not found. Install via ReaPack.")
end

local Core = load_core()

-- Deterministic finite math helpers
local function is_finite(x)
  return type(x) == "number" and x == x and x ~= math.huge and x ~= -math.huge
end

local function linear_to_db(amplitude)
  local floor_lin = 10.0 ^ (DB_FLOOR / 20.0)
  if not is_finite(amplitude) or amplitude <= floor_lin then
    return DB_FLOOR
  end
  local db = 20.0 * math.log(amplitude, 10)
  if db < DB_FLOOR then
    return DB_FLOOR
  end
  return db
end

local function norm_gain_to_db(gain, target_db)
  if not is_finite(gain) or gain <= 0.0 then
    return nil
  end
  local measured = (target_db or 0.0) - 20.0 * math.log(gain, 10)
  if not is_finite(measured) then
    return nil
  end
  return measured
end

local function percentile_linear(sorted_vals, pct)
  local n = #sorted_vals
  if n == 0 then
    return DB_FLOOR
  end
  if n == 1 then
    return sorted_vals[1]
  end
  local pos = (pct / 100.0) * (n - 1) + 1.0
  local lo = math.floor(pos)
  local hi = math.ceil(pos)
  local frac = pos - lo
  return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
end

-- Accessor lifecycle registry (guarantees 0 leaks across defer ticks, errors, or script exit)
local active_accessors = {}
local atexit_registered = false

local function register_accessor(acc)
  if acc then
    active_accessors[acc] = true
  end
end

local function destroy_accessor(acc)
  if acc and active_accessors[acc] then
    active_accessors[acc] = nil
    pcall(reaper.DestroyAudioAccessor, acc)
  end
end

local function destroy_all_accessors()
  local list = {}
  for acc in pairs(active_accessors) do
    list[#list + 1] = acc
  end
  for i = 1, #list do
    destroy_accessor(list[i])
  end
end

local function ensure_atexit_registered()
  if not atexit_registered then
    atexit_registered = true
    reaper.atexit(destroy_all_accessors)
  end
end

-- Collect valid selected audio items (skip nil takes & MIDI takes)
local function collect_selected_audio_items()
  local count = reaper.CountSelectedMediaItems(0)
  local items = {}
  for i = 0, count - 1 do
    local item = reaper.GetSelectedMediaItem(0, i)
    local take = item and reaper.GetActiveTake(item) or nil
    if take and not reaper.TakeIsMIDI(take) then
      local source = reaper.GetMediaItemTake_Source(take)
      if source then
        local track = reaper.GetMediaItem_Track(item)
        local _, item_guid = reaper.GetSetMediaItemInfo_String(item, "GUID", "", false)
        local sr = reaper.GetMediaSourceSampleRate(source)
        local ch = reaper.GetMediaSourceNumChannels(source)
        if sr <= 0 then sr = 48000 end
        if ch <= 0 then ch = 2 end
        items[#items + 1] = {
          item = item,
          take = take,
          source = source,
          track = track,
          guid = item_guid ~= "" and item_guid or string.format("{ITEM-%d}", i + 1),
          name = reaper.GetTakeName(take) or "",
          position = reaper.GetMediaItemInfo_Value(item, "D_POSITION"),
          length = reaper.GetMediaItemInfo_Value(item, "D_LENGTH"),
          startoffs = reaper.GetMediaItemTakeInfo_Value(take, "D_STARTOFFS"),
          samplerate = sr,
          channels = ch,
          filename = reaper.GetMediaSourceFileName(source) or "",
        }
      end
    end
  end
  return items
end

-- Measure BS.1770 LUFS-I, LUFS-S max, and True Peak via REAPER C++ CalculateNormalization
local function measure_reaper_loudness(entry)
  local src_start = entry.startoffs or 0.0
  local src_end = src_start + (entry.length or 0.0)
  local duration = entry.length or 0.0

  local lufs_i = nil
  if duration >= MIN_LUFS_DURATION_SEC then
    local gain_i = reaper.CalculateNormalization(entry.source, 0, 0.0, src_start, src_end)
    lufs_i = norm_gain_to_db(gain_i, 0.0)
  end

  local lufs_s_max = nil
  if lufs_i ~= nil and duration >= MIN_SHORT_TERM_DURATION_SEC then
    local gain_s = reaper.CalculateNormalization(entry.source, 5, 0.0, src_start, src_end)
    lufs_s_max = norm_gain_to_db(gain_s, 0.0)
  end

  local gain_tp = reaper.CalculateNormalization(entry.source, 3, 0.0, src_start, src_end)
  local tp_db = norm_gain_to_db(gain_tp, 0.0)
  if tp_db == nil or tp_db < DB_FLOOR then
    tp_db = DB_FLOOR
  end

  return lufs_i, lufs_s_max, tp_db
end

-- Streaming DSP accumulator for chunked AudioAccessor scans
local function new_scan_state(entry)
  local sr = entry.samplerate
  local ch = entry.channels
  local win_frames = math.max(1, math.floor((NOISE_WINDOW_MS / 1000.0) * sr + 0.5))
  local hop_frames = math.max(1, math.floor(win_frames * (1.0 - NOISE_OVERLAP) + 0.5))

  local ch_sums = {}
  local clip_runs = {}
  for c = 1, ch do
    ch_sums[c] = 0.0
    clip_runs[c] = { active = false, start_frame = 0, length = 0, ref_val = 0.0 }
  end

  return {
    entry = entry,
    sr = sr,
    ch = ch,
    total_frames = 0,
    max_abs = 0.0,
    sum_sq_all = 0.0,
    has_non_finite = false,
    float_overs_count = 0,
    ch_sums = ch_sums,
    clip_runs = clip_runs,
    hard_clip_events = {},
    win_frames = win_frames,
    hop_frames = hop_frames,
    frame_energies = {},
    energy_head = 1,
    energy_tail = 0,
    frame_dbs = {},
  }
end

local function flush_clip_run(state, c)
  local run = state.clip_runs[c]
  if run.active then
    if run.length >= HARD_CLIP_MIN_SAMPLES then
      state.hard_clip_events[#state.hard_clip_events + 1] = {
        time_sec = run.start_frame / state.sr,
        duration_ms = (run.length / state.sr) * 1000.0,
        channel = c - 1, -- 0-indexed channel matching contracts/schemas.json
      }
    end
    run.active = false
    run.length = 0
  end
end

local function process_chunk_samples(state, samples, frames_in_chunk)
  local ch = state.ch
  local base_frame = state.total_frames
  local ch_sums = state.ch_sums
  local clip_runs = state.clip_runs
  local energies = state.frame_energies
  local tail = state.energy_tail

  for f = 0, frames_in_chunk - 1 do
    local frame_idx = base_frame + f
    local frame_sq = 0.0
    local row_offset = f * ch

    for c = 1, ch do
      local s = samples[row_offset + c] or 0.0
      if not is_finite(s) then
        state.has_non_finite = true
        s = 0.0
      end

      local abs_s = math.abs(s)
      if abs_s > state.max_abs then
        state.max_abs = abs_s
      end
      if abs_s > 1.0 then
        state.float_overs_count = state.float_overs_count + 1
      end

      ch_sums[c] = ch_sums[c] + s
      frame_sq = frame_sq + (s * s)

      -- Flat-top hard-clip run detector (excludes unclipped float overs > 1.0 + 1e-5)
      local is_rail = (abs_s >= HARD_CLIP_THRESHOLD) and (abs_s <= HARD_CLIP_MAX_ABS)
      local run = clip_runs[c]
      if is_rail then
        if run.active then
          local same_sign = (s >= 0.0) == (run.ref_val >= 0.0)
          if same_sign and math.abs(s - run.ref_val) <= HARD_CLIP_FLAT_TOL then
            run.length = run.length + 1
          else
            flush_clip_run(state, c)
            run.active = true
            run.start_frame = frame_idx
            run.length = 1
            run.ref_val = s
          end
        else
          run.active = true
          run.start_frame = frame_idx
          run.length = 1
          run.ref_val = s
        end
      elseif run.active then
        flush_clip_run(state, c)
      end
    end

    local mean_sq_frame = frame_sq / ch
    state.sum_sq_all = state.sum_sq_all + mean_sq_frame
    tail = tail + 1
    energies[tail] = mean_sq_frame
  end

  state.energy_tail = tail
  state.total_frames = base_frame + frames_in_chunk

  -- Drain completed 50ms windows with 50% overlap (hop)
  local win = state.win_frames
  local hop = state.hop_frames
  while (state.energy_tail - state.energy_head + 1) >= win do
    local sum_win = 0.0
    local h = state.energy_head
    for k = 0, win - 1 do
      sum_win = sum_win + energies[h + k]
    end
    local rms = math.sqrt(sum_win / win)
    state.frame_dbs[#state.frame_dbs + 1] = linear_to_db(rms)
    for k = 0, hop - 1 do
      energies[h + k] = nil
    end
    state.energy_head = h + hop
  end
end

local function finalize_receipt(state, lufs_i, lufs_s_max, true_peak_dbtp)
  for c = 1, state.ch do
    flush_clip_run(state, c)
  end

  table.sort(state.hard_clip_events, function(a, b)
    if a.time_sec == b.time_sec then
      return a.channel < b.channel
    end
    return a.time_sec < b.time_sec
  end)

  local total_frames = state.total_frames
  local duration_sec = total_frames / state.sr
  local sample_peak_dbfs = linear_to_db(state.max_abs)

  -- Signed DC offset of channel with largest absolute mean
  local dc_offset = 0.0
  if total_frames > 0 then
    local max_abs_dc = -1.0
    for c = 1, state.ch do
      local mean_c = state.ch_sums[c] / total_frames
      if math.abs(mean_c) > max_abs_dc then
        max_abs_dc = math.abs(mean_c)
        dc_offset = mean_c
      end
    end
    if dc_offset == 0.0 then
      dc_offset = 0.0
    end
  end

  -- 10th-percentile windowed frame RMS noise floor (never RMS - 20)
  local noise_floor_p10_db = DB_FLOOR
  if #state.frame_dbs > 0 then
    table.sort(state.frame_dbs)
    noise_floor_p10_db = math.max(DB_FLOOR, percentile_linear(state.frame_dbs, 10.0))
  elseif total_frames > 0 then
    local rms_all = math.sqrt(state.sum_sq_all / total_frames)
    noise_floor_p10_db = linear_to_db(rms_all)
  end

  local effective_lufs_i = lufs_i
  local effective_lufs_s = lufs_s_max
  if duration_sec < MIN_LUFS_DURATION_SEC or sample_peak_dbfs <= DB_FLOOR then
    effective_lufs_i = nil
    effective_lufs_s = nil
  end
  if duration_sec < MIN_SHORT_TERM_DURATION_SEC or effective_lufs_i == nil then
    effective_lufs_s = nil
  end

  local effective_tp = true_peak_dbtp
  if sample_peak_dbfs <= DB_FLOOR then
    effective_tp = DB_FLOOR
  elseif effective_tp < sample_peak_dbfs then
    effective_tp = sample_peak_dbfs
  end

  local reasons = {}
  if state.has_non_finite then
    reasons[#reasons + 1] = "Audio contains non-finite (NaN/Inf) samples"
  end
  local is_too_short = duration_sec < MIN_LUFS_DURATION_SEC
  local is_silence = (sample_peak_dbfs <= SILENCE_PEAK_DBFS) or (not is_too_short and effective_lufs_i == nil)

  if is_too_short then
    reasons[#reasons + 1] = string.format(
      "Audio too short for BS.1770 loudness measurement: %.3fs (< %.3fs minimum)",
      duration_sec, MIN_LUFS_DURATION_SEC
    )
  end
  if is_silence then
    reasons[#reasons + 1] = string.format(
      "Audio is digital silence or below gating threshold (sample peak %.1f dBFS)",
      sample_peak_dbfs
    )
  end
  if #state.hard_clip_events > 0 then
    reasons[#reasons + 1] = string.format(
      "Hard clipping detected: %d flat-top burst(s) >= %.3f FS",
      #state.hard_clip_events, HARD_CLIP_THRESHOLD
    )
  end
  if state.float_overs_count > 0 then
    reasons[#reasons + 1] = string.format(
      "Floating-point overs detected: %d sample(s) exceed 0 dBFS (sample peak %+.2f dBFS)",
      state.float_overs_count, sample_peak_dbfs
    )
  end
  if math.abs(dc_offset) >= MAX_DC_OFFSET then
    reasons[#reasons + 1] = string.format(
      "Excessive DC offset detected: %+.4f (threshold +/-%.4f)",
      dc_offset, MAX_DC_OFFSET
    )
  end
  if not is_too_short and not is_silence and noise_floor_p10_db > MAX_NOISE_FLOOR_P10_DB then
    reasons[#reasons + 1] = string.format(
      "High noise floor: p10 frame RMS %.2f dBFS (threshold %.1f dBFS)",
      noise_floor_p10_db, MAX_NOISE_FLOOR_P10_DB
    )
  end

  return {
    schema_version = SCHEMA_VERSION,
    lufs_i = effective_lufs_i ~= nil and effective_lufs_i or Core.json.null,
    lufs_s_max = effective_lufs_s ~= nil and effective_lufs_s or Core.json.null,
    true_peak_dbtp = effective_tp,
    sample_peak_dbfs = sample_peak_dbfs,
    dc_offset = dc_offset,
    noise_floor_p10_db = noise_floor_p10_db,
    float_overs_count = state.float_overs_count,
    hard_clip_events = Core.json.array(state.hard_clip_events),
    acceptable = (#reasons == 0),
    rejection_reasons = Core.json.array(reasons),
  }
end

-- Ensure decoded remote/deep receipt has explicit array metatables for re-serialization
local function normalize_receipt_for_json(receipt)
  local clips = type(receipt.hard_clip_events) == "table" and receipt.hard_clip_events or {}
  local reasons = type(receipt.rejection_reasons) == "table" and receipt.rejection_reasons or {}
  return {
    schema_version = receipt.schema_version or SCHEMA_VERSION,
    lufs_i = receipt.lufs_i ~= nil and receipt.lufs_i or Core.json.null,
    lufs_s_max = receipt.lufs_s_max ~= nil and receipt.lufs_s_max or Core.json.null,
    true_peak_dbtp = receipt.true_peak_dbtp or DB_FLOOR,
    sample_peak_dbfs = receipt.sample_peak_dbfs or DB_FLOOR,
    dc_offset = receipt.dc_offset or 0.0,
    noise_floor_p10_db = receipt.noise_floor_p10_db or DB_FLOOR,
    float_overs_count = math.floor(receipt.float_overs_count or 0),
    hard_clip_events = Core.json.array(clips),
    acceptable = receipt.acceptable == true,
    rejection_reasons = Core.json.array(reasons),
  }
end

-- Apply track pass/fail color + drop clip markers + save AuditReceipt JSON inside ONE atomic undo block
local function apply_results_atomic(results)
  if #results == 0 then
    return true
  end

  local pass_color = reaper.ColorToNative(46, 184, 92) | 0x1000000
  local fail_color = reaper.ColorToNative(220, 53, 69) | 0x1000000
  local marker_color = reaper.ColorToNative(255, 64, 64) | 0x1000000

  local ok, err = Core.with_atomic_undo(UNDO_DESC, UNDO_FLAGS, function()
    local track_pass = {}
    local track_order = {}
    local last_receipt = nil

    for i = 1, #results do
      local item_res = results[i]
      local entry = item_res.entry
      local receipt = normalize_receipt_for_json(item_res.receipt)
      last_receipt = receipt

      -- Persist AuditReceipt JSON per item GUID via SetProjExtState
      local ok_save, save_err = Core.set_proj_json("audit_receipt_" .. entry.guid, receipt, 0)
      if not ok_save then
        error("Failed to persist AuditReceipt JSON: " .. tostring(save_err))
      end

      -- Track aggregate pass/fail status (any failing item on a track marks the track FAIL)
      if entry.track then
        if track_pass[entry.track] == nil then
          track_pass[entry.track] = receipt.acceptable
          track_order[#track_order + 1] = entry.track
        elseif not receipt.acceptable then
          track_pass[entry.track] = false
        end
      end

      -- Drop project markers at each detected hard-clip timestamp
      local events = receipt.hard_clip_events
      for e = 1, #events do
        local ev = events[e]
        local marker_pos = (entry.position or 0.0) + (ev.time_sec or 0.0)
        local label = string.format(
          "SGM CLIP [ch%d %.2fms]",
          math.floor(ev.channel or 0),
          tonumber(ev.duration_ms or 0.0)
        )
        reaper.AddProjectMarker2(0, false, marker_pos, 0.0, label, -1, marker_color)
      end
    end

    if last_receipt then
      Core.set_proj_json("last_audit_receipt", last_receipt, 0)
    end

    for i = 1, #track_order do
      local tr = track_order[i]
      reaper.SetTrackColor(tr, track_pass[tr] and pass_color or fail_color)
    end
  end)

  if not ok then
    Core.log("ERROR", "Failed applying QC audit results: " .. tostring(err))
  else
    for i = 1, #results do
      local r_entry = results[i].entry
      local r_rec = results[i].receipt
      local verdict = r_rec.acceptable and "PASS" or "FAIL"
      Core.log("INFO", string.format(
        "QC %s | %s | LUFS-I=%s | TP=%.2f dBTP | DC=%+.4f | p10=%.1f dBFS | clips=%d | overs=%d",
        verdict,
        r_entry.name ~= "" and r_entry.name or r_entry.guid,
        type(r_rec.lufs_i) == "number" and string.format("%.2f", r_rec.lufs_i) or "null",
        r_rec.true_peak_dbtp,
        r_rec.dc_offset,
        r_rec.noise_floor_p10_db,
        #r_rec.hard_clip_events,
        r_rec.float_overs_count
      ))
    end
  end
  return ok, err
end

-- Offline zero-dependency Pure-Lua AudioAccessor pipeline (chunked inside defer())
local function run_offline_audit(items)
  ensure_atexit_registered()

  local item_idx = 1
  local results = {}
  local current = nil

  local function cleanup_current()
    if current and current.accessor then
      destroy_accessor(current.accessor)
      current.accessor = nil
    end
    current = nil
  end

  local function begin_next_item()
    cleanup_current()
    if item_idx > #items then
      apply_results_atomic(results)
      return false
    end

    local entry = items[item_idx]
    item_idx = item_idx + 1

    local lufs_i, lufs_s_max, true_peak_dbtp = measure_reaper_loudness(entry)
    local accessor = reaper.CreateTakeAudioAccessor(entry.take)
    if not accessor then
      Core.log("ERROR", "CreateTakeAudioAccessor returned nil for " .. entry.guid)
      return begin_next_item()
    end
    register_accessor(accessor)

    local start_t = reaper.GetAudioAccessorStartTime(accessor)
    local end_t = reaper.GetAudioAccessorEndTime(accessor)
    if end_t <= start_t then
      end_t = start_t + (entry.length or 0.0)
    end

    current = {
      entry = entry,
      accessor = accessor,
      state = new_scan_state(entry),
      lufs_i = lufs_i,
      lufs_s_max = lufs_s_max,
      true_peak_dbtp = true_peak_dbtp,
      cur_time = start_t,
      end_time = end_t,
      buffer = reaper.new_array(CHUNK_FRAMES * entry.channels),
    }
    return true
  end

  local function step_offline()
    if not current then
      if not begin_next_item() then
        return
      end
    end

    local ok, err = pcall(function()
      -- Verify AudioAccessor state has not been invalidated by user edits mid-scan
      if reaper.AudioAccessorValidateState(current.accessor) then
        Core.log("WARN", "AudioAccessor state invalidated mid-scan; aborting safely for " .. current.entry.guid)
        cleanup_current()
        return "aborted"
      end

      local sr = current.state.sr
      local ch = current.state.ch
      local remaining_sec = current.end_time - current.cur_time
      if remaining_sec <= 0.0 then
        local receipt = finalize_receipt(current.state, current.lufs_i, current.lufs_s_max, current.true_peak_dbtp)
        results[#results + 1] = { entry = current.entry, receipt = receipt }
        cleanup_current()
        return "item_done"
      end

      local remaining_frames = math.ceil(remaining_sec * sr)
      local frames_to_read = math.min(CHUNK_FRAMES, remaining_frames)
      if frames_to_read <= 0 then
        local receipt = finalize_receipt(current.state, current.lufs_i, current.lufs_s_max, current.true_peak_dbtp)
        results[#results + 1] = { entry = current.entry, receipt = receipt }
        cleanup_current()
        return "item_done"
      end

      current.buffer.clear()
      local ret = reaper.GetAudioAccessorSamples(
        current.accessor, sr, ch, current.cur_time, frames_to_read, current.buffer
      )
      if ret < 0 then
        error("GetAudioAccessorSamples returned error code " .. tostring(ret))
      end

      local samples = current.buffer.table(1, frames_to_read * ch)
      process_chunk_samples(current.state, samples, frames_to_read)
      current.cur_time = current.cur_time + (frames_to_read / sr)

      if current.cur_time >= current.end_time - (0.5 / sr) then
        local receipt = finalize_receipt(current.state, current.lufs_i, current.lufs_s_max, current.true_peak_dbtp)
        results[#results + 1] = { entry = current.entry, receipt = receipt }
        cleanup_current()
        return "item_done"
      end
      return "continue"
    end)

    if not ok then
      cleanup_current()
      destroy_all_accessors()
      Core.log("ERROR", "Audio QC scan failed safely: " .. tostring(err))
      return
    end

    if err == "aborted" then
      destroy_all_accessors()
      return
    end

    if err == "item_done" and item_idx > #items then
      apply_results_atomic(results)
      return
    end

    reaper.defer(step_offline)
  end

  reaper.defer(step_offline)
end

-- Optional Deep Mode: delegate to `sgm-luthier audit` via non-blocking worker_client
local function run_deep_audit(items)
  local results = {}
  local idx = 1

  local function next_deep()
    if idx > #items then
      apply_results_atomic(results)
      return
    end
    local entry = items[idx]
    idx = idx + 1

    Core.worker.submit_job({
      op = "audit",
      input_wav = entry.filename,
      sample_rate = entry.samplerate,
      channels = entry.channels,
      slice_start_sec = entry.startoffs or 0.0,
      slice_len_sec = entry.length > 0 and entry.length or nil,
      on_complete = function(_status, receipt)
        if type(receipt) == "table" then
          results[#results + 1] = { entry = entry, receipt = receipt }
        end
        next_deep()
      end,
      on_error = function(err_msg)
        Core.log("ERROR", "Deep QC worker failed for " .. entry.guid .. ": " .. tostring(err_msg))
      end,
    })
  end

  next_deep()
end

-- Main entry point
local function main()
  local ok_ver, ver_err = Core.check_reaper_version()
  if not ok_ver then
    Core.log("ERROR", ver_err)
    return
  end

  local items = collect_selected_audio_items()
  if #items == 0 then
    Core.log("WARN", "No valid audio items selected; aborting QC audit without modifying project.")
    return
  end

  if Core.get_bool_config("deep_qc_enabled", false) then
    run_deep_audit(items)
  else
    run_offline_audit(items)
  end
end

main()
