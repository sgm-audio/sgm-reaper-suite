-- @license MIT (c) 2026 Scott Mills / SGM Studios
-- In-memory stand-in for REAPER 7 (Lua 5.4) ReaScript API for sgm-reaper-suite tests.
-- Pure Lua 5.4 in-memory mock with optional filesystem helpers via io.open/io.popen.

local mock = {}

local function new_reaper_array(size)
  local data = {}
  for i = 1, size do
    data[i] = 0.0
  end
  local arr = {
    _data = data,
    _size = size,
  }
  function arr.clear()
    for i = 1, arr._size do
      arr._data[i] = 0.0
    end
  end
  function arr.table(offset, len)
    local start_idx = (offset or 1)
    local count = len or (arr._size - start_idx + 1)
    local out = {}
    for i = 1, count do
      out[i] = arr._data[start_idx + i - 1] or 0.0
    end
    return out
  end
  function arr.resize(new_size)
    if new_size > arr._size then
      for i = arr._size + 1, new_size do
        arr._data[i] = 0.0
      end
    end
    arr._size = new_size
  end
  return arr
end

local function new_item(opts)
  opts = opts or {}
  local sr = opts.samplerate or 48000
  local ch = opts.channels or 2
  local len = opts.length
  if not len then
    if opts.samples and #opts.samples > 0 then
      len = (#opts.samples / ch) / sr
    else
      len = 2.0
    end
  end
  local it = {
    guid = opts.guid or "{ITEM-GUID-0001}",
    position = opts.position or 0.0,
    length = len,
    vol = opts.vol or 1.0,
    fadein = opts.fadein or 0.0,
    fadeout = opts.fadeout or 0.0,
    mute = opts.mute or 0,
    takes = {},
    track = opts.track,
  }
  local tk = {
    item = it,
    name = opts.take_name or "Take 1",
    is_midi = opts.is_midi or false,
    startoffs = opts.startoffs or 0.0,
    playrate = opts.playrate or 1.0,
    samples = opts.samples or nil,
    norm_metrics = opts.norm_metrics or nil,
    source = {
      filename = opts.filename or "/tmp/sgm_test_audio.wav",
      channels = ch,
      samplerate = sr,
      length = len,
      samples = opts.samples or nil,
      norm_metrics = opts.norm_metrics or nil,
    },
  }
  it.takes[1] = tk
  return it
end

local function new_track(name, guid)
  return {
    name = name or "",
    guid = guid or "{TRACK-GUID-0001}",
    fx = {},
    sends = {},
    mainsend = 1,
    folderdepth = 0,
    vol = 1.0,
    pan = 0.0,
    color = nil,
    items = {},
  }
end

local function compute_sample_peak_from_samples(samples)
  local peak = 0.0
  for i = 1, #samples do
    local a = math.abs(samples[i])
    if a > peak then peak = a end
  end
  return peak
end

local function compute_rms_from_samples(samples)
  if #samples == 0 then return 0.0 end
  local sum_sq = 0.0
  for i = 1, #samples do
    local s = samples[i]
    sum_sq = sum_sq + s * s
  end
  return math.sqrt(sum_sq / #samples)
end

local function db_to_norm_gain(measured_db, target_db)
  if not measured_db or measured_db <= -120.0 then
    return 0.0
  end
  return 10.0 ^ ((target_db - measured_db) / 20.0)
end

function mock.new(opts)
  opts = opts or {}
  local r = {
    _os = opts.os or "Other",
    _app_version = opts.app_version or "7.22/linux",
    _resource_path = opts.resource_path or "/tmp/sgm_reaper_mock_res",
    _project_path = opts.project_path or "/tmp/sgm_reaper_mock_proj",
    _tracks = {},
    _selected_tracks = {},
    _selected_items = {},
    _messages = {},
    _markers = {},
    _mb_prompts = {},
    _mb_answer = 1,
    _ext_state = {},
    _proj_ext_state = {},
    _ui_refresh = 0,
    _ui_refresh_min = 0,
    _ui_refresh_max = 0,
    _undo_depth = 0,
    _undo_begin_count = 0,
    _undo_end_count = 0,
    _undo_history = {},
    _defer_queue = {},
    _atexit_handlers = {},
    _now = opts.start_time or 1000.0,
    _exec_calls = {},
    _on_exec = nil,
    _existing_files = {},
    _created_dirs = {},
    _accessors_created = 0,
    _accessors_destroyed = 0,
    _active_accessors = {},
    _accessor_next_id = 1,
    _accessor_state_changed = false,
    _accessor_state_change_on_call = nil,
    _accessor_sample_calls = 0,
    _inject_error_on_accessor_call = nil,
    _inject_error_on_set_track_color = false,
    _inject_error_on_add_marker = false,
    _cursor_pos = 0.0,
    _loop_start = 0.0,
    _loop_end = 0.0,
    _project_notes = "",
  }

  -- Console & Host Info
  function r.ShowConsoleMsg(s)
    r._messages[#r._messages + 1] = tostring(s)
  end

  function r.ClearConsole()
    r._messages = {}
  end

  function r.GetOS()
    return r._os
  end

  function r.GetAppVersion()
    return r._app_version
  end

  function r.GetResourcePath()
    return r._resource_path
  end

  function r.GetProjectPath()
    return r._project_path
  end

  function r.time_precise()
    return r._now
  end

  -- Async Defer & AtExit
  function r.defer(fn)
    if type(fn) == "function" then
      r._defer_queue[#r._defer_queue + 1] = fn
    end
  end

  function r.atexit(fn)
    if type(fn) == "function" then
      r._atexit_handlers[#r._atexit_handlers + 1] = fn
    end
  end

  -- Dialogs
  function r.MB(text, title, mtype)
    r._mb_prompts[#r._mb_prompts + 1] = {
      title = title,
      text = tostring(text),
      type = mtype,
    }
    return r._mb_answer
  end

  -- Undo & UI Refresh
  function r.Undo_BeginBlock2(_proj)
    r._undo_begin_count = r._undo_begin_count + 1
    r._undo_depth = r._undo_depth + 1
  end

  function r.Undo_EndBlock2(_proj, desc, extraflags)
    r._undo_end_count = r._undo_end_count + 1
    r._undo_depth = r._undo_depth - 1
    r._undo_history[#r._undo_history + 1] = {
      desc = desc,
      extraflags = extraflags,
    }
  end

  function r.PreventUIRefresh(n)
    r._ui_refresh = r._ui_refresh + n
    if r._ui_refresh < r._ui_refresh_min then
      r._ui_refresh_min = r._ui_refresh
    end
    if r._ui_refresh > r._ui_refresh_max then
      r._ui_refresh_max = r._ui_refresh
    end
  end

  function r.UpdateArrange() end
  function r.TrackList_AdjustWindows(_is_minor) end
  function r.UpdateTimeline() end

  -- Persistent ExtState
  function r.SetExtState(section, key, value, _persist)
    if not r._ext_state[section] then
      r._ext_state[section] = {}
    end
    r._ext_state[section][key] = tostring(value)
  end

  function r.GetExtState(section, key)
    local sec = r._ext_state[section]
    if not sec or sec[key] == nil then
      return ""
    end
    return sec[key]
  end

  function r.HasExtState(section, key)
    local sec = r._ext_state[section]
    return sec ~= nil and sec[key] ~= nil
  end

  function r.DeleteExtState(section, key, _persist)
    local sec = r._ext_state[section]
    if sec then
      sec[key] = nil
    end
  end

  -- Project ExtState
  function r.SetProjExtState(_proj, extname, key, value)
    if not r._proj_ext_state[extname] then
      r._proj_ext_state[extname] = {}
    end
    if value == nil or value == "" then
      r._proj_ext_state[extname][key] = nil
      return 0
    end
    r._proj_ext_state[extname][key] = tostring(value)
    return 1
  end

  function r.GetProjExtState(_proj, extname, key)
    local sec = r._proj_ext_state[extname]
    if not sec or sec[key] == nil then
      return 0, ""
    end
    return 1, sec[key]
  end

  -- Filesystem & Process
  function r.file_exists(path)
    if r._existing_files[path] ~= nil then
      return r._existing_files[path]
    end
    local f = io.open(path, "r")
    if f then
      f:close()
      return true
    end
    return false
  end

  function r.RecursiveCreateDirectory(path, _ignored)
    r._created_dirs[#r._created_dirs + 1] = path
    local escaped = tostring(path):gsub("'", "'\\''")
    local p = io.popen("mkdir -p '" .. escaped .. "' 2>/dev/null")
    if p then
      p:close()
    end
    return 1
  end

  function r.ExecProcess(cmdline, timeoutmsec)
    local call = {
      cmd = cmdline,
      timeout = timeoutmsec,
      time = r._now,
    }
    r._exec_calls[#r._exec_calls + 1] = call
    if r._on_exec then
      return r._on_exec(cmdline, timeoutmsec, call)
    end
    return "0"
  end

  -- Colors
  function r.ColorToNative(rr, gg, bb)
    return (rr & 0xFF) | ((gg & 0xFF) << 8) | ((bb & 0xFF) << 16)
  end

  -- Tracks
  function r.CountTracks(_proj)
    return #r._tracks
  end

  function r.GetTrack(_proj, i)
    return r._tracks[i + 1]
  end

  function r.InsertTrackAtIndex(idx, _want_defaults)
    local t = new_track("", string.format("{TRACK-GUID-%04d}", #r._tracks + 1))
    table.insert(r._tracks, idx + 1, t)
    return t
  end

  function r.GetTrackGUID(tr)
    return tr and tr.guid or ""
  end

  function r.GetSetMediaTrackInfo_String(tr, parmname, val, set_new)
    if not tr then return false, "" end
    if parmname == "P_NAME" then
      if set_new then tr.name = val end
      return true, tr.name
    elseif parmname == "GUID" then
      return true, tr.guid
    end
    return false, ""
  end

  function r.SetTrackColor(tr, col)
    if r._inject_error_on_set_track_color then
      error("Injected SetTrackColor failure")
    end
    if tr then tr.color = col end
  end

  function r.GetMediaTrackInfo_Value(tr, key)
    if not tr then return 0 end
    if key == "IP_TRACKNUMBER" then
      for i, t in ipairs(r._tracks) do
        if t == tr then return i end
      end
      return -1
    elseif key == "I_CUSTOMCOLOR" then
      return tr.color or 0
    end
    return 0
  end

  -- Selected Media Items & Media Item API
  function r.CountSelectedMediaItems(_proj)
    return #r._selected_items
  end

  function r.GetSelectedMediaItem(_proj, idx)
    return r._selected_items[idx + 1]
  end

  function r.GetMediaItem_Track(it)
    return it and it.track or nil
  end

  function r.GetMediaItemInfo_Value(it, key)
    if not it then return 0 end
    if key == "D_POSITION" then
      return it.position or 0.0
    elseif key == "D_LENGTH" then
      return it.length or 0.0
    elseif key == "D_VOL" then
      return it.vol or 1.0
    end
    return 0
  end

  function r.GetSetMediaItemInfo_String(it, parmname, val, set_new)
    if not it then return false, "" end
    if parmname == "GUID" then
      if set_new then it.guid = val end
      return true, it.guid
    end
    return false, ""
  end

  -- Takes & Sources
  function r.GetActiveTake(it)
    if not it then return nil end
    return it.takes[1]
  end

  function r.TakeIsMIDI(tk)
    return tk ~= nil and tk.is_midi == true
  end

  function r.GetTakeName(tk)
    return tk and tk.name or ""
  end

  function r.GetMediaItemTakeInfo_Value(tk, key)
    if not tk then return 0 end
    if key == "D_STARTOFFS" then
      return tk.startoffs or 0.0
    elseif key == "D_PLAYRATE" then
      return tk.playrate or 1.0
    end
    return 0
  end

  function r.GetMediaItemTake_Source(tk)
    return tk and tk.source or nil
  end

  function r.GetMediaSourceSampleRate(src)
    return src and src.samplerate or 48000
  end

  function r.GetMediaSourceNumChannels(src)
    return src and src.channels or 2
  end

  function r.GetMediaSourceFileName(src)
    return src and src.filename or ""
  end

  -- REAPER C++ Normalization API (0=LUFS-I, 1=RMS-I, 2=peak, 3=true peak, 4=LUFS-M, 5=LUFS-S max)
  function r.CalculateNormalization(src, normalize_to, normalize_target, norm_start, norm_end)
    if not src then return 0.0 end
    local target = normalize_target or 0.0
    local duration = src.length or 0.0
    if norm_end and norm_start and norm_end > norm_start then
      duration = norm_end - norm_start
    end

    if src.norm_metrics then
      if normalize_to == 0 then
        if duration < 0.4 then return 0.0 end
        return db_to_norm_gain(src.norm_metrics.lufs_i, target)
      elseif normalize_to == 2 then
        return db_to_norm_gain(src.norm_metrics.sample_peak_dbfs, target)
      elseif normalize_to == 3 then
        return db_to_norm_gain(src.norm_metrics.true_peak_dbtp, target)
      elseif normalize_to == 5 then
        if duration < 3.0 then return 0.0 end
        return db_to_norm_gain(src.norm_metrics.lufs_s_max, target)
      end
    end

    local samples = src.samples
    if not samples or #samples == 0 then
      return 0.0
    end
    local peak = compute_sample_peak_from_samples(samples)
    if peak <= 1e-6 then
      return 0.0
    end
    local peak_db = 20.0 * math.log(peak, 10)
    local rms = compute_rms_from_samples(samples)
    local rms_db = rms > 1e-6 and (20.0 * math.log(rms, 10)) or -120.0

    if normalize_to == 0 then
      if duration < 0.4 then return 0.0 end
      return db_to_norm_gain(rms_db, target)
    elseif normalize_to == 2 then
      return db_to_norm_gain(peak_db, target)
    elseif normalize_to == 3 then
      return db_to_norm_gain(peak_db, target)
    elseif normalize_to == 5 then
      if duration < 3.0 then return 0.0 end
      return db_to_norm_gain(rms_db, target)
    end
    return 0.0
  end

  -- Audio Accessor API
  function r.new_array(size)
    return new_reaper_array(size)
  end

  function r.CreateTakeAudioAccessor(tk)
    if not tk then return nil end
    local id = r._accessor_next_id
    r._accessor_next_id = id + 1
    local acc = {
      _id = id,
      take = tk,
      start_time = 0.0,
      end_time = tk.item and tk.item.length or (tk.source and tk.source.length or 0.0),
      destroyed = false,
    }
    r._accessors_created = r._accessors_created + 1
    r._active_accessors[id] = acc
    return acc
  end

  function r.DestroyAudioAccessor(acc)
    if not acc or acc.destroyed then return end
    acc.destroyed = true
    r._accessors_destroyed = r._accessors_destroyed + 1
    r._active_accessors[acc._id] = nil
  end

  function r.AudioAccessorValidateState(acc)
    if not acc or acc.destroyed then return true end
    if r._accessor_state_change_on_call and r._accessor_sample_calls >= r._accessor_state_change_on_call then
      return true
    end
    return r._accessor_state_changed == true
  end

  function r.GetAudioAccessorStartTime(acc)
    return acc and acc.start_time or 0.0
  end

  function r.GetAudioAccessorEndTime(acc)
    return acc and acc.end_time or 0.0
  end

  function r.GetAudioAccessorSamples(acc, samplerate, numchannels, starttime_sec, numsamplesperchannel, samplebuffer)
    r._accessor_sample_calls = r._accessor_sample_calls + 1
    if r._inject_error_on_accessor_call and r._accessor_sample_calls == r._inject_error_on_accessor_call then
      error("Injected GetAudioAccessorSamples failure")
    end
    if not acc or acc.destroyed then return -1 end
    local tk = acc.take
    local src_samples = tk and (tk.samples or (tk.source and tk.source.samples))
    if not src_samples then
      samplebuffer.clear()
      return 0
    end
    local total_frames = math.floor(#src_samples / numchannels)
    local start_frame = math.floor(starttime_sec * samplerate + 0.5)
    local has_signal = 0
    for f = 0, numsamplesperchannel - 1 do
      local src_f = start_frame + f
      for c = 1, numchannels do
        local dst_idx = f * numchannels + c
        if src_f >= 0 and src_f < total_frames then
          local val = src_samples[src_f * numchannels + c] or 0.0
          samplebuffer._data[dst_idx] = val
          if val ~= 0.0 then has_signal = 1 end
        else
          samplebuffer._data[dst_idx] = 0.0
        end
      end
    end
    return has_signal
  end

  -- Markers
  function r.AddProjectMarker2(_proj, isrgn, pos, rgnend, name, _wantidx, color)
    if r._inject_error_on_add_marker then
      error("Injected AddProjectMarker2 failure")
    end
    local idx = #r._markers + 1
    r._markers[idx] = {
      isrgn = isrgn,
      pos = pos,
      rgnend = rgnend,
      name = name,
      color = color,
    }
    return idx
  end

  return r
end

-- Helpers
function mock.add_track(r, name)
  local t = r.InsertTrackAtIndex(#r._tracks, false)
  t.name = name or ""
  return t
end

function mock.add_item_to_track(_r, track, opts)
  opts = opts or {}
  opts.track = track
  local it = new_item(opts)
  track.items[#track.items + 1] = it
  return it
end

function mock.select_items(r, items)
  r._selected_items = items or {}
end

function mock.console(r)
  return table.concat(r._messages, "")
end

function mock.active_accessor_count(r)
  local n = 0
  for _ in pairs(r._active_accessors) do
    n = n + 1
  end
  return n
end

function mock.run_atexit(r)
  local handlers = r._atexit_handlers
  r._atexit_handlers = {}
  local errs = {}
  for i = #handlers, 1, -1 do
    local ok, err = pcall(handlers[i])
    if not ok then
      errs[#errs + 1] = tostring(err)
    end
  end
  if #errs > 0 then
    return table.concat(errs, "; ")
  end
  return nil
end

function mock.drain_defer(r, max_steps, on_step)
  local limit = max_steps or 500
  local steps = 0
  local last_err = nil
  while #r._defer_queue > 0 and steps < limit do
    steps = steps + 1
    local fn = table.remove(r._defer_queue, 1)
    if on_step then
      on_step(steps, r)
    end
    local ok, err = pcall(fn)
    if not ok then
      last_err = tostring(err)
      r._defer_queue = {}
      break
    end
  end
  local atexit_err = mock.run_atexit(r)
  return last_err or atexit_err, steps
end

function mock.run_script(r, path, opts)
  opts = opts or {}
  local had_reaper = rawget(_G, "reaper")
  local previous = _G.reaper
  _G.reaper = r
  local env = setmetatable({ reaper = r }, { __index = _G })

  local fh = assert(io.open(path, "r"))
  local source = fh:read("*a")
  fh:close()

  local chunk, load_err = load(source, "@" .. path, "t", env)
  if not chunk then
    _G.reaper = previous
    if not had_reaper then _G.reaper = nil end
    return "load: " .. tostring(load_err), 0
  end

  local ok, runtime_err = pcall(chunk)
  local total_steps = 0
  local final_err = nil
  if not ok then
    final_err = tostring(runtime_err)
    mock.run_atexit(r)
  elseif not opts.no_drain then
    final_err, total_steps = mock.drain_defer(r, opts.max_steps or 1000, opts.on_step)
  end

  _G.reaper = previous
  if not had_reaper then _G.reaper = nil end
  return final_err, total_steps
end

return mock
