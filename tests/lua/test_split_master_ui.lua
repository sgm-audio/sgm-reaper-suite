-- @license MIT (c) 2026 Scott Mills / SGM Studios
-- Comprehensive Lua 5.4 test suite for:
--   1. Stem Processing/SGM_Neural_Stem_Split.lua
--   2. Mastering/SGM_Spectral_Luthier_Master.lua
--   3. Mastering/SGM_Luthier_Settings.lua
-- Covers: Non-destructive item extraction guard, missing ReaImGui fallbacks,
-- exact folder depth sum (1+0+0+0-1 == 0), tempo-map immunity (C_BEATATTACHMODE==0, D_PLAYRATE==1.0),
-- mid-job cancel invariants (0 tracks, 0 items, 0 undo blocks, cancel.flag),
-- loudness-matched A/B import & MasterReceipt persistence, dockable settings UI,
-- masked API key & secret redaction, non-blocking health check, Copy Diagnostics (last 50 redacted lines),
-- and cross-language JobRequest validation against contracts/schemas.json via Python jsonschema.

local mock = require("tests.lua.reaper_mock")

local SPLIT_SCRIPT = "Stem Processing/SGM_Neural_Stem_Split.lua"
local MASTER_SCRIPT = "Mastering/SGM_Spectral_Luthier_Master.lua"
local SETTINGS_SCRIPT = "Mastering/SGM_Luthier_Settings.lua"

local passed = 0
local failed = 0
local failures = {}

local function assert_eq(actual, expected, msg)
  if actual ~= expected then
    error(string.format("%s: expected %s, got %s", msg or "assert_eq", tostring(expected), tostring(actual)), 2)
  end
end

local function assert_true(cond, msg)
  if not cond then
    error(msg or "expected truthy value", 2)
  end
end

local function assert_near(actual, expected, tol, msg)
  if type(actual) ~= "number" or math.abs(actual - expected) > tol then
    error(string.format(
      "%s: expected %.6f +/- %.6f, got %s",
      msg or "assert_near", expected, tol, tostring(actual)
    ), 2)
  end
end

local function run_test(name, fn)
  local ok, err = pcall(fn)
  if ok then
    passed = passed + 1
    io.write(string.format("[PASS] %s\n", name))
  else
    failed = failed + 1
    failures[#failures + 1] = { name = name, err = tostring(err) }
    io.write(string.format("[FAIL] %s -> %s\n", name, tostring(err)))
  end
end

local function make_temp_dir(prefix)
  local ts = os.time()
  local rand = math.random(100000, 999999)
  local dir = string.format("/tmp/%s_%d_%d", prefix, ts, rand)
  local p = io.popen("mkdir -p '" .. dir .. "'")
  if p then p:close() end
  return dir
end

local function read_file(path)
  local fh = io.open(path, "r")
  if not fh then return nil end
  local content = fh:read("*a")
  fh:close()
  return content
end

local function write_file(path, content)
  local fh = assert(io.open(path, "w"))
  fh:write(content)
  fh:close()
end

-- Write a genuine minimal PCM 16-bit WAV file for tests needing real WAV paths on disk
local function write_pcm16_wav(path, sr, ch, duration_sec, freq_hz, amp)
  local n_frames = math.floor(sr * duration_sec)
  local data_bytes = n_frames * ch * 2
  local byte_rate = sr * ch * 2
  local block_align = ch * 2
  local chunk_size = 36 + data_bytes
  local parts = {
    string.pack("<c4I4c4", "RIFF", chunk_size, "WAVE"),
    string.pack("<c4I4I2I2I4I4I2I2", "fmt ", 16, 1, ch, sr, byte_rate, block_align, 16),
    string.pack("<c4I4", "data", data_bytes),
  }
  local omega = 2.0 * math.pi * (freq_hz or 440.0) / sr
  local a = (amp or 0.25) * 32767.0
  local buf = {}
  for f = 0, n_frames - 1 do
    local sample = math.floor(a * math.sin(omega * f) + 0.5)
    for _ = 1, ch do
      buf[#buf + 1] = string.pack("<i2", sample)
    end
  end
  parts[#parts + 1] = table.concat(buf)
  local fh = assert(io.open(path, "wb"))
  fh:write(table.concat(parts))
  fh:close()
  return path
end

local function gen_stereo_sine(sr, duration_sec, amplitude, freq_hz)
  local n_frames = math.floor(sr * duration_sec)
  local samples = {}
  local idx = 1
  local omega = 2.0 * math.pi * (freq_hz or 440.0) / sr
  for f = 0, n_frames - 1 do
    local s = amplitude * math.sin(omega * f)
    samples[idx] = s
    samples[idx + 1] = s
    idx = idx + 2
  end
  return samples
end

-- Extend base reaper_mock with Track/Item/Take/Source/UI APIs needed for Step 5
-- (without modifying tests/lua/reaper_mock.lua to honor SCOPE FENCE)
local function new_extended_reaper(opts)
  local r = mock.new(opts)
  r._ui_sync_calls = { arrange = 0, tracklist = 0, timeline = 0 }
  r._toggle_states = {}
  r._user_inputs_answer = { true, "Streaming_Clean,-1.0," }
  r._clipboard = nil
  r._created_sources = {}
  r._inject_error_on_pcm_source = false

  -- Hard trap: InsertMedia is strictly forbidden by CONSTITUTION.md
  function r.InsertMedia()
    error("FORBIDDEN: reaper.InsertMedia() MUST NEVER be called!")
  end

  function r.UpdateArrange()
    r._ui_sync_calls.arrange = r._ui_sync_calls.arrange + 1
  end

  function r.TrackList_AdjustWindows(_is_minor)
    r._ui_sync_calls.tracklist = r._ui_sync_calls.tracklist + 1
  end

  function r.UpdateTimeline()
    r._ui_sync_calls.timeline = r._ui_sync_calls.timeline + 1
  end

  function r.get_action_context()
    return true, "SGM_Script.lua", 0, 42001, 0, 0, 0, ""
  end

  function r.SetToggleCommandState(section_id, cmd_id, state)
    r._toggle_states[#r._toggle_states + 1] = {
      section = section_id,
      cmd = cmd_id,
      state = state,
    }
    return 1
  end

  function r.RefreshToolbar2(_section_id, _cmd_id) end

  function r.GetUserInputs(_title, _num_inputs, _captions_csv, _retvals_csv)
    return r._user_inputs_answer[1], r._user_inputs_answer[2]
  end

  -- Track info extensions
  local base_get_track_val = r.GetMediaTrackInfo_Value
  function r.GetMediaTrackInfo_Value(tr, key)
    if not tr then return 0 end
    if key == "I_FOLDERDEPTH" then
      return tr.folderdepth or 0
    elseif key == "D_VOL" then
      return tr.vol or 1.0
    end
    return base_get_track_val(tr, key)
  end

  function r.SetMediaTrackInfo_Value(tr, key, val)
    if not tr then return false end
    if key == "I_FOLDERDEPTH" then
      tr.folderdepth = val
      return true
    elseif key == "D_VOL" then
      tr.vol = val
      return true
    elseif key == "I_CUSTOMCOLOR" then
      tr.color = val
      return true
    end
    return true
  end

  -- Item & Take creation/property extensions
  function r.AddMediaItemToTrack(tr)
    local it = {
      guid = string.format("{NEW-ITEM-%04d}", #tr.items + 1),
      position = 0.0,
      length = 0.0,
      vol = 1.0,
      loopsrc = 0,
      beatattachmode = -1, -- default project timebase (NOT 0 until explicitly set!)
      takes = {},
      track = tr,
    }
    tr.items[#tr.items + 1] = it
    return it
  end

  function r.AddTakeToMediaItem(it)
    local tk = {
      item = it,
      name = "",
      is_midi = false,
      startoffs = 0.0,
      playrate = 1.0,
      pitch = 0.0,
      fx_count = 0,
      stretch_markers = 0,
      source = nil,
    }
    it.takes[#it.takes + 1] = tk
    return tk
  end

  function r.PCM_Source_CreateFromFile(filename)
    if r._inject_error_on_pcm_source then
      error("Injected PCM_Source_CreateFromFile failure")
    end
    local src = {
      filename = filename,
      channels = 2,
      samplerate = 48000,
      length = 2.0,
      source_type = "WAVE",
    }
    r._created_sources[#r._created_sources + 1] = src
    return src
  end

  function r.SetMediaItemTake_Source(tk, src)
    if not tk then return false end
    tk.source = src
    return true
  end

  local base_get_item_val = r.GetMediaItemInfo_Value
  function r.GetMediaItemInfo_Value(it, key)
    if not it then return 0 end
    if key == "B_LOOPSRC" then
      return it.loopsrc or 0
    elseif key == "C_BEATATTACHMODE" then
      return it.beatattachmode ~= nil and it.beatattachmode or -1
    end
    return base_get_item_val(it, key)
  end

  function r.SetMediaItemInfo_Value(it, key, val)
    if not it then return false end
    if key == "D_POSITION" then
      it.position = val
    elseif key == "D_LENGTH" then
      it.length = val
    elseif key == "B_LOOPSRC" then
      it.loopsrc = val
    elseif key == "C_BEATATTACHMODE" then
      it.beatattachmode = val
    elseif key == "D_VOL" then
      it.vol = val
    end
    return true
  end

  local base_get_take_val = r.GetMediaItemTakeInfo_Value
  function r.GetMediaItemTakeInfo_Value(tk, key)
    if not tk then return 0 end
    if key == "D_PITCH" then
      return tk.pitch or 0.0
    end
    return base_get_take_val(tk, key)
  end

  function r.SetMediaItemTakeInfo_Value(tk, key, val)
    if not tk then return false end
    if key == "D_STARTOFFS" then
      tk.startoffs = val
    elseif key == "D_PLAYRATE" then
      tk.playrate = val
    elseif key == "D_PITCH" then
      tk.pitch = val
    end
    return true
  end

  function r.GetSetMediaItemTakeInfo_String(tk, parmname, val, set_new)
    if not tk then return false, "" end
    if parmname == "P_NAME" then
      if set_new then tk.name = val end
      return true, tk.name or ""
    end
    return false, ""
  end

  function r.GetMediaSourceType(src)
    return (src and src.source_type) or "WAVE"
  end

  function r.TakeFX_GetCount(tk)
    return (tk and tk.fx_count) or 0
  end

  function r.GetTakeNumStretchMarkers(tk)
    return (tk and tk.stretch_markers) or 0
  end

  function r.UpdateItemInProject(_it) end

  return r
end

-- Attach an in-memory ReaImGui mock for testing ImGui UI flows
local function attach_imgui_mock(r, cfg)
  cfg = cfg or {}
  local state = {
    contexts_created = 0,
    context_flags = {},
    frames = 0,
    texts = {},
    buttons_seen = {},
    password_flags_seen = {},
    tables_rendered = {},
    progress_values = {},
    combo_open_for = nil,
    combo_items = {},
    combo_previews = {},
  }
  r._imgui = state

  function r.ImGui_ConfigFlags_DockingEnable()
    return 128
  end

  function r.ImGui_Cond_FirstUseEver()
    return 4
  end

  function r.ImGui_InputTextFlags_Password()
    return 32
  end

  function r.ImGui_TableFlags_Borders()
    return 1920
  end

  function r.ImGui_TableFlags_RowBg()
    return 64
  end

  function r.ImGui_CreateContext(name, config_flags)
    state.contexts_created = state.contexts_created + 1
    state.context_flags[#state.context_flags + 1] = config_flags or 0
    return { _name = name, _flags = config_flags or 0 }
  end

  function r.ImGui_SetNextWindowSize(_ctx, _w, _h, _cond) end

  function r.ImGui_Begin(_ctx, _name, p_open, _flags)
    state.frames = state.frames + 1
    local open = p_open ~= false
    if cfg.close_on_frame and state.frames >= cfg.close_on_frame then
      open = false
    end
    return true, open
  end

  function r.ImGui_End(_ctx) end
  function r.ImGui_Separator(_ctx) end
  function r.ImGui_Spacing(_ctx) end
  function r.ImGui_SameLine(_ctx) end

  function r.ImGui_Text(_ctx, text)
    state.texts[#state.texts + 1] = tostring(text)
  end

  function r.ImGui_TextWrapped(_ctx, text)
    state.texts[#state.texts + 1] = tostring(text)
  end

  function r.ImGui_ProgressBar(_ctx, frac, _w, _h, _overlay)
    state.progress_values[#state.progress_values + 1] = frac
  end

  function r.ImGui_Button(_ctx, label)
    state.buttons_seen[label] = (state.buttons_seen[label] or 0) + 1
    if cfg.click_buttons and cfg.click_buttons[label] then
      local trigger_frame = cfg.click_buttons[label]
      if trigger_frame == true or state.frames == trigger_frame then
        return true
      end
    end
    return false
  end

  function r.ImGui_RadioButton(_ctx, label, _active)
    if cfg.click_radios and cfg.click_radios[label] == state.frames then
      return true
    end
    return false
  end

  function r.ImGui_Checkbox(_ctx, label, v)
    if cfg.checkbox_overrides and cfg.checkbox_overrides[label] ~= nil and state.frames == 1 then
      return true, cfg.checkbox_overrides[label]
    end
    return false, v
  end

  function r.ImGui_InputText(_ctx, label, buf, flags)
    state.password_flags_seen[label] = flags or 0
    if cfg.input_text and cfg.input_text[label] ~= nil and state.frames == 1 then
      return true, cfg.input_text[label]
    end
    return false, buf
  end

  function r.ImGui_InputDouble(_ctx, label, v, _step, _step_fast, _fmt)
    if cfg.input_double and cfg.input_double[label] ~= nil and state.frames == 1 then
      return true, cfg.input_double[label]
    end
    return false, v
  end

  function r.ImGui_SliderDouble(_ctx, label, v, _vmin, _vmax, _fmt)
    if cfg.input_double and cfg.input_double[label] ~= nil and state.frames == 1 then
      return true, cfg.input_double[label]
    end
    return false, v
  end

  function r.ImGui_BeginCombo(_ctx, label, preview)
    state.combo_previews[label] = tostring(preview or "")
    local want_select = cfg.combo_select and cfg.combo_select[label] and state.frames == 1
    local want_inspect = cfg.inspect_combos and cfg.inspect_combos[label] and state.frames == 1
    if want_select or want_inspect then
      state.combo_open_for = label
      state.combo_items[label] = {}
      return true
    end
    return false
  end

  function r.ImGui_Selectable(_ctx, label, _selected)
    if state.combo_open_for then
      local bucket = state.combo_items[state.combo_open_for]
      bucket[#bucket + 1] = tostring(label)
      if cfg.combo_select and cfg.combo_select[state.combo_open_for] == label then
        return true
      end
    end
    return false
  end

  function r.ImGui_SetItemDefaultFocus(_ctx) end

  function r.ImGui_EndCombo(_ctx)
    state.combo_open_for = nil
  end

  function r.ImGui_BeginTable(_ctx, str_id, _cols, _flags)
    state.tables_rendered[str_id] = true
    return true
  end

  function r.ImGui_TableSetupColumn(_ctx, _label) end
  function r.ImGui_TableHeadersRow(_ctx) end
  function r.ImGui_TableNextRow(_ctx) end
  function r.ImGui_TableSetColumnIndex(_ctx, _col) end
  function r.ImGui_EndTable(_ctx) end

  function r.ImGui_SetClipboardText(_ctx, text)
    r._clipboard = tostring(text)
  end

  return state
end

-- Simulate REAPER tempo-map change: beats-attached items shift, time-based (C_BEATATTACHMODE==0) stay exact!
local function simulate_tempo_map_change(r, tempo_scale)
  for _, tr in ipairs(r._tracks) do
    for _, it in ipairs(tr.items) do
      if (it.beatattachmode or -1) ~= 0 then
        it.position = it.position * tempo_scale
        it.length = it.length * tempo_scale
      end
    end
  end
end

-- Helper to extract --job-dir from ExecProcess command string
local function parse_job_dir(cmd)
  return tostring(cmd):match('%-%-job%-dir%s+"([^"]+)"')
end

-- Helper to build realistic MasterReceipt JSON for mock worker completion
local function build_master_receipt_json(out_wav, profile_name, in_lufs, out_lufs, in_tp, out_tp)
  local dkjson = dofile("Libraries/lib/dkjson.lua")
  local receipt = {
    schema_version = "1.0.0",
    profile = profile_name,
    input_metrics = {
      schema_version = "1.0.0",
      lufs_i = in_lufs,
      lufs_s_max = in_lufs + 2.0,
      true_peak_dbtp = in_tp,
      sample_peak_dbfs = in_tp - 0.1,
      dc_offset = 0.0001,
      noise_floor_p10_db = -62.0,
      float_overs_count = 0,
      hard_clip_events = dkjson.array({}),
      acceptable = true,
      rejection_reasons = dkjson.array({}),
    },
    output_metrics = {
      schema_version = "1.0.0",
      lufs_i = out_lufs,
      lufs_s_max = out_lufs + 1.5,
      true_peak_dbtp = out_tp,
      sample_peak_dbfs = out_tp - 0.1,
      dc_offset = 0.0,
      noise_floor_p10_db = -58.0,
      float_overs_count = 0,
      hard_clip_events = dkjson.array({}),
      acceptable = true,
      rejection_reasons = dkjson.array({}),
    },
    stems_metrics = {},
    output_wav = out_wav,
    sample_count_match = true,
    sample_rate = 48000,
  }
  return assert(dkjson.encode(receipt))
end

-- ============================================================================
-- 1. Non-Destructive Item Extraction Guard Tests
-- ============================================================================

run_test("Guard: Stem Split rejects empty selection, nil take, and MIDI item before undo block", function()
  -- Empty selection
  local r1 = new_extended_reaper()
  local err1 = mock.run_script(r1, SPLIT_SCRIPT)
  assert_eq(err1, nil, "empty selection should not error")
  assert_eq(r1._undo_begin_count, 0, "0 undo blocks on empty selection")
  assert_eq(#r1._tracks, 0, "0 tracks created on empty selection")
  assert_eq(#r1._exec_calls, 0, "0 worker launches on empty selection")
  assert_true(#r1._mb_prompts >= 1, "clear user message shown on empty selection")

  -- MIDI item
  local r2 = new_extended_reaper()
  local tr2 = mock.add_track(r2, "Synth MIDI")
  local midi_item = mock.add_item_to_track(r2, tr2, { is_midi = true, take_name = "Lead MIDI" })
  mock.select_items(r2, { midi_item })
  local err2 = mock.run_script(r2, SPLIT_SCRIPT)
  assert_eq(err2, nil, "MIDI item rejection should not error")
  assert_eq(r2._undo_begin_count, 0, "0 undo blocks on MIDI item")
  assert_eq(#r2._tracks, 1, "no new tracks created on MIDI item")
  assert_eq(#r2._exec_calls, 0, "0 worker launches on MIDI item")
  assert_true(#r2._mb_prompts >= 1 and r2._mb_prompts[1].text:lower():find("midi") ~= nil, "message mentions MIDI")

  -- Empty item (no takes)
  local r3 = new_extended_reaper()
  local tr3 = mock.add_track(r3, "Empty")
  local empty_item = mock.add_item_to_track(r3, tr3, { take_name = "Empty" })
  empty_item.takes = {}
  mock.select_items(r3, { empty_item })
  local err3 = mock.run_script(r3, SPLIT_SCRIPT)
  assert_eq(err3, nil, "empty item rejection should not error")
  assert_eq(r3._undo_begin_count, 0, "0 undo blocks on empty item")
  assert_eq(#r3._exec_calls, 0, "0 worker launches on empty item")
end)

run_test("Guard: Masterer rejects MIDI/empty items before undo block", function()
  local r = new_extended_reaper()
  local tr = mock.add_track(r, "MIDI Bus")
  local midi_item = mock.add_item_to_track(r, tr, { is_midi = true, take_name = "Chords" })
  mock.select_items(r, { midi_item })
  local err = mock.run_script(r, MASTER_SCRIPT)
  assert_eq(err, nil, "MIDI rejection should not crash")
  assert_eq(r._undo_begin_count, 0, "0 undo blocks on MIDI item")
  assert_eq(#r._exec_calls, 0, "0 worker launches")
end)

run_test("Guard: Unmodified WAV passes [D_STARTOFFS, D_LENGTH] slice directly to JobRequest", function()
  local tmp = make_temp_dir("sgm_guard_unmod")
  local src_wav = write_pcm16_wav(tmp .. "/clean_source.wav", 48000, 2, 5.0, 440.0, 0.25)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  local tr = mock.add_track(r, "Full Mix")
  local item = mock.add_item_to_track(r, tr, {
    filename = src_wav,
    position = 12.5,
    length = 2.25,
    startoffs = 1.5,
    playrate = 1.0,
    samplerate = 48000,
    channels = 2,
    take_name = "Mix Slice",
  })
  item.loopsrc = 0
  mock.select_items(r, { item })

  local captured_job_dir = nil
  local stem_files = {}
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "ExecProcess MUST be non-blocking (-1)")
    captured_job_dir = parse_job_dir(cmd)
    for _, nm in ipairs({ "drums", "bass", "vocals", "other" }) do
      stem_files[nm] = write_pcm16_wav(captured_job_dir .. "/stem_" .. nm .. ".wav", 48000, 2, 2.25, 220.0, 0.1)
    end
    local dkjson = dofile("Libraries/lib/dkjson.lua")
    write_file(captured_job_dir .. "/status.json", dkjson.encode({
      job_id = "test-unmod",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 1234,
      heartbeat_ts = 1001.0,
      outputs = { stems = stem_files },
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, SPLIT_SCRIPT)
  assert_eq(err, nil, "split run should succeed")
  assert_true(captured_job_dir ~= nil, "job_dir captured")
  assert_eq(r._accessors_created, 0, "unmodified WAV should NOT invoke AudioAccessor export")

  local dkjson = dofile("Libraries/lib/dkjson.lua")
  local req = assert(dkjson.decode(assert(read_file(captured_job_dir .. "/request.json"))))
  assert_eq(req.input_wav, src_wav, "unmodified WAV passed directly without temp copy")
  assert_near(req.slice_start_sec, 1.5, 1e-6, "exact D_STARTOFFS passed")
  assert_near(req.slice_len_sec, 2.25, 1e-6, "exact D_LENGTH passed")
  assert_eq(req.sample_rate, 48000, "exact sample_rate passed")
end)

run_test("Guard: Modified item (playrate/TakeFX/compressed) exports 32-bit float temp WAV cleanly", function()
  local tmp = make_temp_dir("sgm_guard_mod")
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  local tr = mock.add_track(r, "Stretched Guitar")
  local sr = 48000
  local samples = gen_stereo_sine(sr, 0.25, 0.3, 440.0)
  local item = mock.add_item_to_track(r, tr, {
    filename = tmp .. "/guitar_compressed.mp3",
    position = 4.0,
    length = 0.25,
    startoffs = 0.5,
    playrate = 1.15,
    samplerate = sr,
    channels = 2,
    samples = samples,
    take_name = "Guitar FX",
  })
  item.takes[1].fx_count = 2
  item.takes[1].source.source_type = "MP3"
  item.loopsrc = 1
  mock.select_items(r, { item })

  local captured_job_dir = nil
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "ExecProcess MUST be non-blocking (-1)")
    captured_job_dir = parse_job_dir(cmd)
    local stems = {}
    for _, nm in ipairs({ "drums", "bass", "vocals", "other" }) do
      stems[nm] = write_pcm16_wav(captured_job_dir .. "/stem_" .. nm .. ".wav", sr, 2, 0.25, 330.0, 0.1)
    end
    local dkjson = dofile("Libraries/lib/dkjson.lua")
    write_file(captured_job_dir .. "/status.json", dkjson.encode({
      job_id = "test-mod",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 4321,
      heartbeat_ts = 1002.0,
      outputs = { stems = stems },
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, SPLIT_SCRIPT)
  assert_eq(err, nil, "modified item split should succeed")
  assert_true(r._accessors_created >= 1, "AudioAccessor export invoked for modified item")
  assert_eq(mock.active_accessor_count(r), 0, "0 AudioAccessor leaks after export")

  local dkjson = dofile("Libraries/lib/dkjson.lua")
  local req = assert(dkjson.decode(assert(read_file(captured_job_dir .. "/request.json"))))
  assert_true(req.input_wav:find(tmp .. "/res/Data/SGM_Luthier/jobs", 1, true) ~= nil, "temp WAV anchored to jobs dir")
  assert_true(req.input_wav:lower():find("c:/temp", 1, true) == nil, "no hardcoded C:/Temp")
  assert_near(req.slice_start_sec, 0.0, 1e-6, "rendered temp WAV starts at 0.0")
  assert_near(req.slice_len_sec, 0.25, 1e-6, "rendered temp WAV has item length")

  -- Verify 32-bit IEEE float RIFF/WAVE binary header (format tag = 3, bits_per_sample = 32)
  local fh = assert(io.open(req.input_wav, "rb"))
  local hdr = fh:read(44)
  fh:close()
  local riff, _, wave, fmt_id, _, audio_fmt, num_ch, wav_sr =
    string.unpack("<c4I4c4c4I4I2I2I4", hdr)
  assert_eq(riff, "RIFF", "valid RIFF header")
  assert_eq(wave, "WAVE", "valid WAVE header")
  assert_eq(fmt_id, "fmt ", "valid fmt chunk")
  assert_eq(audio_fmt, 3, "IEEE 32-bit float format tag (3)")
  assert_eq(num_ch, 2, "stereo channels")
  assert_eq(wav_sr, 48000, "exact 48000 Hz sample rate")

  -- Cross-verify 32-bit float WAV with Python soundfile if backend venv is present
  local py_bin = "backend/.venv/bin/python"
  local fh_py = io.open(py_bin, "r")
  if fh_py then
    fh_py:close()
    local sf_cmd = string.format(
      "%s -c \"import soundfile as sf; i = sf.info('%s'); assert i.subtype == 'FLOAT' and i.samplerate == 48000 "
        .. "and i.channels == 2 and i.frames == 12000, i; print('SF_FLOAT32_OK')\" 2>&1",
      py_bin, req.input_wav
    )
    local p = assert(io.popen(sf_cmd, "r"))
    local out = p:read("*a")
    local ok_sf = p:close()
    assert_true(ok_sf == true and out:find("SF_FLOAT32_OK", 1, true) ~= nil, "soundfile check: " .. tostring(out))
  end
end)

-- ============================================================================
-- 2. Stem Split Tests: Fallback, Folder Depth Sum, Timebase, Cancel Mid-Job
-- ============================================================================

run_test("Stem Split: Missing ReaImGui fallback (0 nil crashes), folder depth sum==0, tempo-map immunity", function()
  local tmp = make_temp_dir("sgm_split_ok")
  local src_wav = write_pcm16_wav(tmp .. "/song.wav", 48000, 2, 4.0, 440.0, 0.25)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  assert_eq(r.ImGui_CreateContext, nil, "ReaImGui intentionally absent")

  local src_tr = mock.add_track(r, "Original Mix")
  local item = mock.add_item_to_track(r, src_tr, {
    filename = src_wav,
    position = 16.75,
    length = 4.0,
    startoffs = 0.0,
    playrate = 1.0,
    samplerate = 48000,
    channels = 2,
    take_name = "Song Mix",
  })
  mock.select_items(r, { item })

  local job_dir = nil
  local dkjson = dofile("Libraries/lib/dkjson.lua")
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "non-blocking ExecProcess")
    job_dir = parse_job_dir(cmd)
    write_file(job_dir .. "/status.json", dkjson.encode({
      job_id = "split-1",
      state = "running",
      progress_pct = 45.0,
      stage = "separating_stems",
      pid = 999,
      heartbeat_ts = 1001.0,
      outputs = {},
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, SPLIT_SCRIPT, {
    on_step = function(step, rr)
      rr._now = rr._now + 0.1
      if step == 3 and job_dir then
        local stems = {}
        for _, nm in ipairs({ "drums", "bass", "vocals", "other" }) do
          stems[nm] = write_pcm16_wav(job_dir .. "/stem_" .. nm .. ".wav", 48000, 2, 4.0, 220.0, 0.1)
        end
        write_file(job_dir .. "/status.json", dkjson.encode({
          job_id = "split-1",
          state = "done",
          progress_pct = 100.0,
          stage = "done",
          pid = 999,
          heartbeat_ts = 1002.0,
          outputs = { stems = stems },
          error = dkjson.null,
        }))
      end
    end,
  })

  assert_eq(err, nil, "missing ReaImGui fallback must complete with 0 errors")
  -- 1 original track + 1 parent folder + 4 child stem tracks = 6 tracks total
  assert_eq(#r._tracks, 6, "parent folder + 4 child tracks created")

  local parent = r._tracks[2]
  local c1, c2, c3, c4 = r._tracks[3], r._tracks[4], r._tracks[5], r._tracks[6]
  assert_eq(parent.folderdepth, 1, "parent folder I_FOLDERDEPTH == 1")
  assert_eq(c1.folderdepth, 0, "Drums I_FOLDERDEPTH == 0")
  assert_eq(c2.folderdepth, 0, "Bass I_FOLDERDEPTH == 0")
  assert_eq(c3.folderdepth, 0, "Vocals I_FOLDERDEPTH == 0")
  assert_eq(c4.folderdepth, -1, "Other (last track) I_FOLDERDEPTH == -1")

  local depth_sum = parent.folderdepth + c1.folderdepth + c2.folderdepth + c3.folderdepth + c4.folderdepth
  assert_eq(depth_sum, 0, "exact folder depth sum (1 + 0 + 0 + 0 + (-1) == 0)")

  local expected_names = { "Drums", "Bass", "Vocals", "Other" }
  local child_tracks = { c1, c2, c3, c4 }
  for i = 1, 4 do
    assert_true(child_tracks[i].name:find(expected_names[i], 1, true) ~= nil, "child track named " .. expected_names[i])
    assert_eq(#child_tracks[i].items, 1, "1 stem item placed on " .. expected_names[i])
    local st_item = child_tracks[i].items[1]
    assert_near(st_item.position, 16.75, 1e-6, "exact D_POSITION on " .. expected_names[i])
    assert_near(st_item.length, 4.0, 1e-6, "exact D_LENGTH on " .. expected_names[i])
    assert_eq(st_item.beatattachmode, 0, "C_BEATATTACHMODE == 0 on " .. expected_names[i])
    assert_near(st_item.takes[1].playrate, 1.0, 1e-6, "D_PLAYRATE == 1.0 on " .. expected_names[i])
  end

  -- Simulate tempo-map change (120 BPM -> 150 BPM) and verify zero drift
  simulate_tempo_map_change(r, 1.25)
  for i = 1, 4 do
    local st_item = child_tracks[i].items[1]
    assert_near(st_item.position, 16.75, 1e-6, "position immune to tempo-map change")
    assert_near(st_item.length, 4.0, 1e-6, "length immune to tempo-map change")
  end

  -- Single atomic undo block + balanced UI refresh + UI sync calls
  assert_eq(r._undo_begin_count, 1, "single Undo_BeginBlock2")
  assert_eq(r._undo_end_count, 1, "single Undo_EndBlock2")
  assert_eq(r._undo_history[1].desc, "SGM: Neural Stem Split", "exact undo description")
  assert_eq(r._undo_history[1].extraflags, 1 | 2, "undo flags == 1 | 2")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balanced to 0")
  assert_true(r._ui_sync_calls.arrange >= 1, "UpdateArrange called")
  assert_true(r._ui_sync_calls.tracklist >= 1, "TrackList_AdjustWindows called")
  assert_true(r._ui_sync_calls.timeline >= 1, "UpdateTimeline called")
  assert_true(#r._toggle_states >= 2, "toggle state set and cleared")
  assert_eq(r._toggle_states[#r._toggle_states].state, 0, "toggle state restored to 0 on exit")
end)

run_test("Stem Split: Cancel mid-job creates 0 tracks, 0 items, 0 undo blocks, writes cancel.flag", function()
  local tmp = make_temp_dir("sgm_split_cancel")
  local src_wav = write_pcm16_wav(tmp .. "/song.wav", 48000, 2, 2.0, 440.0, 0.25)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  attach_imgui_mock(r, {
    click_buttons = { ["Cancel"] = 3 },
  })

  local src_tr = mock.add_track(r, "Mix")
  local item = mock.add_item_to_track(r, src_tr, {
    filename = src_wav,
    position = 5.0,
    length = 2.0,
    samplerate = 48000,
    channels = 2,
  })
  mock.select_items(r, { item })

  local job_dir = nil
  local dkjson = dofile("Libraries/lib/dkjson.lua")
  r._on_exec = function(cmd)
    job_dir = parse_job_dir(cmd)
    write_file(job_dir .. "/status.json", dkjson.encode({
      job_id = "split-cancel",
      state = "running",
      progress_pct = 35.0,
      stage = "separating_stems",
      pid = 555,
      heartbeat_ts = 1001.0,
      outputs = {},
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, SPLIT_SCRIPT, {
    on_step = function(_step, rr)
      rr._now = rr._now + 0.1
    end,
  })
  assert_eq(err, nil, "cancel mid-job should exit cleanly")
  assert_eq(#r._tracks, 1, "0 new tracks created on cancel")
  assert_eq(#src_tr.items, 1, "0 new items created on cancel")
  assert_eq(r._undo_begin_count, 0, "0 undo blocks opened on cancel")
  assert_eq(r._undo_end_count, 0, "0 undo blocks closed on cancel")
  assert_true(job_dir ~= nil, "job_dir exists")
  assert_true(read_file(job_dir .. "/cancel.flag") ~= nil, "cancel.flag written on cancel")
end)

run_test("Stem Split: Error injected mid-placement still balances PreventUIRefresh==0 & Undo_EndBlock2", function()
  local tmp = make_temp_dir("sgm_split_err")
  local src_wav = write_pcm16_wav(tmp .. "/song.wav", 48000, 2, 2.0, 440.0, 0.25)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  r._inject_error_on_pcm_source = true

  local src_tr = mock.add_track(r, "Mix")
  local item = mock.add_item_to_track(r, src_tr, {
    filename = src_wav,
    position = 2.0,
    length = 2.0,
  })
  mock.select_items(r, { item })

  local dkjson = dofile("Libraries/lib/dkjson.lua")
  r._on_exec = function(cmd)
    local jdir = parse_job_dir(cmd)
    local stems = {}
    for _, nm in ipairs({ "drums", "bass", "vocals", "other" }) do
      stems[nm] = write_pcm16_wav(jdir .. "/stem_" .. nm .. ".wav", 48000, 2, 2.0, 220.0, 0.1)
    end
    write_file(jdir .. "/status.json", dkjson.encode({
      job_id = "split-err",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 777,
      heartbeat_ts = 1001.0,
      outputs = { stems = stems },
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, SPLIT_SCRIPT)
  assert_eq(err, nil, "error handled inside pcall")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balanced to 0 under error")
  assert_eq(r._undo_depth, 0, "Undo block closed under error")
end)

-- ============================================================================
-- 3. Mastering Script Tests: Profile/Ceiling, A/B Loudness Match, Receipt, Table
-- ============================================================================

run_test("Masterer: Fallback imports loudness-matched A/B track, saves MasterReceipt, prints table", function()
  local tmp = make_temp_dir("sgm_master_fallback")
  local src_wav = write_pcm16_wav(tmp .. "/premaster.wav", 48000, 2, 1.0, 440.0, 0.2)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  assert_eq(r.ImGui_CreateContext, nil, "ReaImGui intentionally absent")
  r._user_inputs_answer = { true, "Modern_Metal,-1.0,-8.0" }

  local src_tr = mock.add_track(r, "PreMaster")
  local item = mock.add_item_to_track(r, src_tr, {
    guid = "{PREMASTER-GUID-01}",
    filename = src_wav,
    position = 24.5,
    length = 1.0,
    startoffs = 0.0,
    playrate = 1.0,
    samplerate = 48000,
    channels = 2,
    take_name = "Album PreMaster",
  })
  mock.select_items(r, { item })

  local dkjson = dofile("Libraries/lib/dkjson.lua")
  local job_dir = nil
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "non-blocking ExecProcess")
    job_dir = parse_job_dir(cmd)
    local master_wav = write_pcm16_wav(job_dir .. "/master.wav", 48000, 2, 1.0, 880.0, 0.5)
    local receipt_json = build_master_receipt_json(master_wav, "Modern_Metal", -16.0, -8.0, -2.5, -1.0)
    write_file(job_dir .. "/receipt.json", receipt_json)
    write_file(job_dir .. "/status.json", dkjson.encode({
      job_id = "master-1",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 888,
      heartbeat_ts = 1001.0,
      outputs = {
        output_wav = master_wav,
        receipt_json = job_dir .. "/receipt.json",
        sample_count_match = true,
        sample_rate = 48000,
      },
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, MASTER_SCRIPT)
  assert_eq(err, nil, "master fallback should succeed with 0 errors")
  assert_eq(#r._tracks, 2, "1 dedicated A/B reference track added")

  local ab_track = r._tracks[2]
  assert_eq(ab_track.folderdepth, 0, "A/B track has neutral folder depth 0")
  -- Loudness match: input -16.0 LUFS vs output -8.0 LUFS => -8.0 dB gain => 10^(-8/20) ~= 0.398107
  assert_near(ab_track.vol, 10.0 ^ (-8.0 / 20.0), 1e-4, "loudness-matched A/B track D_VOL")
  assert_eq(#ab_track.items, 1, "master WAV placed on A/B track")

  local m_item = ab_track.items[1]
  assert_near(m_item.position, 24.5, 1e-6, "A/B master item aligned to exact D_POSITION")
  assert_near(m_item.length, 1.0, 1e-6, "A/B master item exact D_LENGTH")
  assert_eq(m_item.beatattachmode, 0, "A/B master item C_BEATATTACHMODE == 0")
  assert_near(m_item.takes[1].playrate, 1.0, 1e-6, "A/B master item D_PLAYRATE == 1.0")

  -- Tempo-map shift immunity
  simulate_tempo_map_change(r, 1.5)
  assert_near(m_item.position, 24.5, 1e-6, "A/B position immune to tempo-map change")

  -- MasterReceipt saved to SetProjExtState
  local retval, raw_receipt = r.GetProjExtState(0, "SGM_Luthier", "master_receipt_{PREMASTER-GUID-01}")
  assert_eq(retval, 1, "MasterReceipt stored in ProjExtState by item GUID")
  local saved = assert(dkjson.decode(raw_receipt))
  assert_eq(saved.profile, "Modern_Metal", "saved receipt profile")
  assert_near(saved.output_metrics.true_peak_dbtp, -1.0, 1e-4, "saved output true peak")

  -- Console table contains LUFS, PLR, Centroid, True Peak
  local console = mock.console(r)
  assert_true(console:find("LUFS", 1, true) ~= nil, "table includes LUFS")
  assert_true(console:find("PLR", 1, true) ~= nil, "table includes PLR")
  assert_true(console:find("Centroid", 1, true) ~= nil, "table includes Centroid")
  assert_true(console:find("True Peak", 1, true) ~= nil, "table includes True Peak")
  assert_eq(r._undo_begin_count, 1, "single atomic undo block")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balanced to 0")
end)

run_test("Masterer: ReaImGui renders Before/After table on completion", function()
  local tmp = make_temp_dir("sgm_master_imgui_done")
  local src_wav = write_pcm16_wav(tmp .. "/premaster.wav", 48000, 2, 0.5, 440.0, 0.25)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  local imgui_state = attach_imgui_mock(r, {
    combo_select = { ["Profile"] = "Modern_Metal" },
    input_double = { ["True Peak Ceiling (dBTP)"] = -1.0 },
    click_buttons = { ["Start Mastering"] = 1 },
    close_on_frame = 5,
  })

  local src_tr = mock.add_track(r, "PreMaster")
  local item = mock.add_item_to_track(r, src_tr, {
    guid = "{PREMASTER-IMGUI-01}",
    filename = src_wav,
    position = 8.0,
    length = 0.5,
  })
  mock.select_items(r, { item })

  local dkjson = dofile("Libraries/lib/dkjson.lua")
  r._on_exec = function(cmd)
    local jdir = parse_job_dir(cmd)
    local master_wav = write_pcm16_wav(jdir .. "/master.wav", 48000, 2, 0.5, 1000.0, 0.45)
    write_file(jdir .. "/receipt.json", build_master_receipt_json(master_wav, "Modern_Metal", -14.0, -8.0, -2.0, -1.0))
    write_file(jdir .. "/status.json", dkjson.encode({
      job_id = "master-imgui",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 701,
      heartbeat_ts = 1001.0,
      outputs = { output_wav = master_wav, receipt_json = jdir .. "/receipt.json" },
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, MASTER_SCRIPT, {
    on_step = function(_step, rr) rr._now = rr._now + 0.1 end,
  })
  assert_eq(err, nil, "ReaImGui master completion should not error")
  assert_true(imgui_state.tables_rendered["master_report_table"] == true, "Before/After ImGui table rendered")
  assert_eq(#r._tracks, 2, "A/B track created")
end)

run_test("Masterer: ReaImGui interactive flow & cancel mid-job creates 0 tracks/undo blocks", function()
  local tmp = make_temp_dir("sgm_master_imgui_cancel")
  local src_wav = write_pcm16_wav(tmp .. "/premaster.wav", 48000, 2, 1.0, 440.0, 0.2)
  local r = new_extended_reaper({ resource_path = tmp .. "/res" })
  attach_imgui_mock(r, {
    click_buttons = {
      ["Start Mastering"] = 1,
      ["Cancel"] = 3,
    },
  })

  local src_tr = mock.add_track(r, "PreMaster")
  local item = mock.add_item_to_track(r, src_tr, {
    filename = src_wav,
    position = 1.0,
    length = 1.0,
  })
  mock.select_items(r, { item })

  local job_dir = nil
  local dkjson = dofile("Libraries/lib/dkjson.lua")
  r._on_exec = function(cmd)
    job_dir = parse_job_dir(cmd)
    write_file(job_dir .. "/status.json", dkjson.encode({
      job_id = "master-cancel",
      state = "running",
      progress_pct = 55.0,
      stage = "rebalancing_stems",
      pid = 654,
      heartbeat_ts = 1001.0,
      outputs = {},
      error = dkjson.null,
    }))
    return "0"
  end

  local err = mock.run_script(r, MASTER_SCRIPT, {
    on_step = function(_step, rr) rr._now = rr._now + 0.1 end,
  })
  assert_eq(err, nil, "master cancel should exit cleanly")
  assert_eq(#r._tracks, 1, "0 new tracks created on master cancel")
  assert_eq(r._undo_begin_count, 0, "0 undo blocks on master cancel")
  assert_true(job_dir ~= nil and read_file(job_dir .. "/cancel.flag") ~= nil, "cancel.flag written")
end)

-- ============================================================================
-- 4. Settings / Diagnostics UI Tests
-- ============================================================================

run_test("Settings UI: Missing ReaImGui fallback crashes 0 times & names exact ReaPack package 'ReaImGui'", function()
  local r = new_extended_reaper()
  assert_eq(r.ImGui_CreateContext, nil, "ReaImGui absent")
  r._mb_answer = 2
  local err = mock.run_script(r, SETTINGS_SCRIPT)
  assert_eq(err, nil, "missing ReaImGui must not crash")
  assert_true(#r._mb_prompts >= 1, "user notified via MB")
  local combined = (r._mb_prompts[1].text or "") .. "\n" .. mock.console(r)
  assert_true(combined:find("ReaImGui", 1, true) ~= nil, "message tells user exact ReaPack package name 'ReaImGui'")
end)

run_test("Settings UI: Dockable ReaImGui, masked API key, health check, Copy Diagnostics (50 redacted)", function()
  local tmp = make_temp_dir("sgm_settings_ui")
  local res_dir = tmp .. "/res"
  local logs_dir = res_dir .. "/Data/SGM_Luthier/logs"
  local p = io.popen("mkdir -p '" .. logs_dir .. "'")
  if p then p:close() end

  local secret_key = "sgm_prod_secret_key_DO_NOT_LEAK_777"
  -- Seed 75 log lines (including raw secret attempts) to test last-50 truncation + redaction
  local log_lines = {}
  for i = 1, 75 do
    if i == 70 then
      log_lines[i] = string.format(
        "2026-11-28T10:00:%02d [INFO] line %d Authorization: Bearer %s", i % 60, i, secret_key
      )
    elseif i == 72 then
      log_lines[i] = string.format("2026-11-28T10:00:%02d [WARN] line %d api_key=%s", i % 60, i, secret_key)
    else
      log_lines[i] = string.format("2026-11-28T10:00:%02d [INFO] diagnostic_entry_%03d", i % 60, i)
    end
  end
  write_file(logs_dir .. "/sgm_luthier_lua.log", table.concat(log_lines, "\n") .. "\n")

  local r = new_extended_reaper({
    resource_path = res_dir,
    app_version = "7.22/linux",
    os = "Other",
  })

  local health_out_written = false
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "health check MUST be non-blocking (-1)")
    assert_true(tostring(cmd):find(secret_key, 1, true) == nil, "API key MUST NEVER appear on command line")
    local out_path = tostring(cmd):match('>%s*"([^"]+)"') or tostring(cmd):match('%-o%s+"([^"]+)"')
    local done_path = tostring(cmd):match('touch%s+"([^"]+)"')
    if out_path then
      local dkjson = dofile("Libraries/lib/dkjson.lua")
      write_file(out_path, dkjson.encode({
        status = "ok",
        version = "1.0.0",
        device = "cpu",
        profiles = { "Modern_Metal", "Cinematic_Pop", "Streaming_Clean" },
      }))
      health_out_written = true
    end
    if done_path then
      write_file(done_path, "done\n")
    end
    return "0"
  end

  local imgui_state = attach_imgui_mock(r, {
    input_text = {
      ["CLI Binary Path"] = "/usr/local/bin/sgm-luthier",
      ["Remote GPU API URL"] = "https://gpu.sgm-audio.example",
      ["API Key"] = secret_key,
    },
    click_buttons = {
      ["Save Settings"] = 1,
      ["Test Connection / Health Check"] = 2,
      ["Copy Diagnostics"] = 4,
    },
    close_on_frame = 5,
  })

  local err = mock.run_script(r, SETTINGS_SCRIPT, {
    on_step = function(_step, rr) rr._now = rr._now + 0.1 end,
  })
  assert_eq(err, nil, "settings UI should run and close cleanly")
  assert_eq(imgui_state.contexts_created, 1, "1 ReaImGui context created")
  assert_true((imgui_state.context_flags[1] & 128) ~= 0, "docking config flag enabled")
  assert_true((imgui_state.password_flags_seen["API Key"] & 32) ~= 0, "API Key uses ImGui_InputTextFlags_Password()")

  -- Config persisted to ExtState
  assert_eq(r.GetExtState("SGM_Luthier", "cli_path"), "/usr/local/bin/sgm-luthier", "cli_path persisted")
  assert_eq(r.GetExtState("SGM_Luthier", "remote_url"), "https://gpu.sgm-audio.example", "remote_url persisted")
  assert_eq(r.GetExtState("SGM_Luthier", "api_token"), secret_key, "api_token persisted in ExtState")
  assert_true(health_out_written, "health check launched and completed asynchronously")

  -- Zero unmasked secrets in console or UI text or clipboard diagnostics
  local console = mock.console(r)
  assert_true(console:find(secret_key, 1, true) == nil, "API key MUST NOT appear in console")
  for _, txt in ipairs(imgui_state.texts) do
    assert_true(txt:find(secret_key, 1, true) == nil, "API key MUST NOT appear in rendered ImGui text")
  end

  assert_true(r._clipboard ~= nil and #r._clipboard > 0, "Copy Diagnostics populated clipboard")
  assert_true(r._clipboard:find("7.22/linux", 1, true) ~= nil, "diagnostics contains REAPER version")
  assert_true(r._clipboard:find("Other", 1, true) ~= nil, "diagnostics contains OS")
  assert_true(r._clipboard:find("local", 1, true) ~= nil, "diagnostics contains mode")
  assert_true(r._clipboard:find(secret_key, 1, true) == nil, "diagnostics MUST NOT leak unmasked API key")
  assert_true(r._clipboard:find("[REDACTED]", 1, true) ~= nil, "diagnostics contains [REDACTED]")
  -- Verify last-50 truncation: line 75 present, line 10 excluded
  assert_true(r._clipboard:find("diagnostic_entry_075", 1, true) ~= nil, "last log line included")
  assert_true(r._clipboard:find("diagnostic_entry_010", 1, true) == nil, "lines older than last 50 excluded")
end)

run_test("Settings UI: Remote GPU API health check uses curl -K (never token on CLI) & cleans auth cfg", function()
  local tmp = make_temp_dir("sgm_settings_remote")
  local res_dir = tmp .. "/res"
  local secret_key = "sgm_remote_gpu_token_SUPERSECRET_99"
  local r = new_extended_reaper({ resource_path = res_dir })
  r.SetExtState("SGM_Luthier", "mode", "remote", true)
  r.SetExtState("SGM_Luthier", "remote_url", "https://gpu.sgm.internal", true)
  r.SetExtState("SGM_Luthier", "api_token", secret_key, true)

  local auth_cfg_seen = nil
  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "remote health check MUST be non-blocking (-1)")
    assert_true(tostring(cmd):find(secret_key, 1, true) == nil, "Bearer token MUST NOT appear on command line")
    auth_cfg_seen = tostring(cmd):match('%-K%s+"([^"]+)"')
    local out_path = tostring(cmd):match('%-o%s+"([^"]+)"')
    local done_path = tostring(cmd):match('touch%s+"([^"]+)"')
    if out_path then
      local dkjson = dofile("Libraries/lib/dkjson.lua")
      write_file(out_path, dkjson.encode({
        status = "healthy",
        version = "1.0.0",
        gpu_available = true,
        device = "cuda",
      }))
    end
    if done_path then
      write_file(done_path, "done\n")
    end
    return "0"
  end

  attach_imgui_mock(r, {
    click_buttons = { ["Test Connection / Health Check"] = 1 },
    close_on_frame = 4,
  })

  local err = mock.run_script(r, SETTINGS_SCRIPT, {
    on_step = function(_step, rr) rr._now = rr._now + 0.1 end,
  })
  assert_eq(err, nil, "remote health check should complete cleanly")
  assert_true(auth_cfg_seen ~= nil, "curl -K auth config used")
  assert_eq(read_file(auth_cfg_seen), nil, "temporary curl -K auth config deleted after check")
end)

-- ============================================================================
-- 5. Cross-Language Validation: Lua-emitted JobRequest -> Python jsonschema
-- ============================================================================

run_test("Cross-Language: Lua JobRequest (split & master) validates against contracts/schemas.json", function()
  local tmp = make_temp_dir("sgm_cross_lang")
  local src_wav = write_pcm16_wav(tmp .. "/input.wav", 48000, 2, 1.5, 440.0, 0.25)
  local dkjson = dofile("Libraries/lib/dkjson.lua")
  local emitted_requests = {}

  -- 1) Capture split JobRequest
  do
    local r = new_extended_reaper({ resource_path = tmp .. "/res_split" })
    local tr = mock.add_track(r, "Mix")
    local it = mock.add_item_to_track(r, tr, {
      filename = src_wav,
      position = 2.0,
      length = 1.5,
      startoffs = 0.25,
      samplerate = 48000,
      channels = 2,
    })
    mock.select_items(r, { it })
    r._on_exec = function(cmd)
      local jdir = parse_job_dir(cmd)
      emitted_requests[#emitted_requests + 1] = jdir .. "/request.json"
      write_file(jdir .. "/status.json", dkjson.encode({
        job_id = "xlang-split",
        state = "cancelled",
        progress_pct = 0.0,
        stage = "cancelled",
        pid = 101,
        heartbeat_ts = 1001.0,
        outputs = {},
        error = dkjson.null,
      }))
      return "0"
    end
    assert_eq(mock.run_script(r, SPLIT_SCRIPT), nil, "split capture run")
  end

  -- 2) Capture master JobRequest
  do
    local r = new_extended_reaper({ resource_path = tmp .. "/res_master" })
    r._user_inputs_answer = { true, "Streaming_Clean,-1.0,-14.0" }
    local tr = mock.add_track(r, "Mix")
    local it = mock.add_item_to_track(r, tr, {
      filename = src_wav,
      position = 0.0,
      length = 1.5,
      startoffs = 0.0,
      samplerate = 48000,
      channels = 2,
    })
    mock.select_items(r, { it })
    r._on_exec = function(cmd)
      local jdir = parse_job_dir(cmd)
      emitted_requests[#emitted_requests + 1] = jdir .. "/request.json"
      write_file(jdir .. "/status.json", dkjson.encode({
        job_id = "xlang-master",
        state = "cancelled",
        progress_pct = 0.0,
        stage = "cancelled",
        pid = 102,
        heartbeat_ts = 1001.0,
        outputs = {},
        error = dkjson.null,
      }))
      return "0"
    end
    assert_eq(mock.run_script(r, MASTER_SCRIPT), nil, "master capture run")
  end

  assert_eq(#emitted_requests, 2, "captured both split and master request.json files")

  local py_bin = "backend/.venv/bin/python"
  local fh_py = io.open(py_bin, "r")
  if fh_py then
    fh_py:close()
  else
    py_bin = "python3"
  end

  local py_script = [[
import json, sys
from pathlib import Path
from jsonschema import Draft202012Validator

schema_root = json.loads(Path("contracts/schemas.json").read_text(encoding="utf-8"))
subschema = {
    "$schema": schema_root["$schema"],
    "$defs": schema_root["$defs"],
    "$ref": "#/$defs/JobRequest",
}
validator = Draft202012Validator(subschema)
for req_path in sys.argv[1:]:
    payload = json.loads(Path(req_path).read_text(encoding="utf-8"))
    validator.validate(payload)
print(f"VALIDATED {len(sys.argv) - 1} JobRequest payloads against contracts/schemas.json")
]]
  local validator_path = tmp .. "/validate_requests.py"
  write_file(validator_path, py_script)
  local cmd = string.format(
    "%s '%s' '%s' '%s' 2>&1",
    py_bin, validator_path, emitted_requests[1], emitted_requests[2]
  )
  local proc = assert(io.popen(cmd, "r"))
  local out = proc:read("*a")
  local ok_proc = proc:close()
  assert_true(ok_proc == true, "Python jsonschema validation failed: " .. tostring(out))
  assert_true(out:find("VALIDATED 2 JobRequest payloads", 1, true) ~= nil, "expected validation banner: " .. out)
end)

-- ============================================================================
-- 6. DRIFT-01: Lua/Python PROFILE_REGISTRY Parity & Health-Cache Authority
-- ============================================================================

run_test("Cross-Language: Lua Master & Settings default profiles match Python PROFILE_REGISTRY exactly", function()
  local tmp = make_temp_dir("sgm_profile_parity")
  local src_wav = write_pcm16_wav(tmp .. "/mix.wav", 48000, 2, 0.5, 440.0, 0.2)
  local dkjson = dofile("Libraries/lib/dkjson.lua")

  -- 1) Capture default profile dropdown items from SGM_Spectral_Luthier_Master.lua
  local r_master = new_extended_reaper({ resource_path = tmp .. "/res_master" })
  local master_imgui = attach_imgui_mock(r_master, {
    inspect_combos = { ["Profile"] = true },
    close_on_frame = 2,
  })
  local tr = mock.add_track(r_master, "Mix")
  local it = mock.add_item_to_track(r_master, tr, {
    filename = src_wav,
    position = 0.0,
    length = 0.5,
  })
  mock.select_items(r_master, { it })
  assert_eq(mock.run_script(r_master, MASTER_SCRIPT), nil, "master inspect run")
  local master_profiles = master_imgui.combo_items["Profile"] or {}
  assert_true(#master_profiles > 0, "master dropdown rendered profiles")

  -- 2) Capture default profile dropdown items from SGM_Luthier_Settings.lua
  local r_settings = new_extended_reaper({ resource_path = tmp .. "/res_settings" })
  local settings_imgui = attach_imgui_mock(r_settings, {
    inspect_combos = { ["Default Profile"] = true },
    close_on_frame = 2,
  })
  assert_eq(mock.run_script(r_settings, SETTINGS_SCRIPT), nil, "settings inspect run")
  local settings_profiles = settings_imgui.combo_items["Default Profile"] or {}
  assert_true(#settings_profiles > 0, "settings dropdown rendered profiles")

  -- Explicitly ensure non-existent profiles are absent in both Lua UIs
  for _, p in ipairs(master_profiles) do
    assert_true(p ~= "Streaming_Pop", "Master UI must not expose non-existent Streaming_Pop")
    assert_true(p ~= "Acoustic_Dynamic", "Master UI must not expose non-existent Acoustic_Dynamic")
  end
  for _, p in ipairs(settings_profiles) do
    assert_true(p ~= "Streaming_Pop", "Settings UI must not expose non-existent Streaming_Pop")
    assert_true(p ~= "Acoustic_Dynamic", "Settings UI must not expose non-existent Acoustic_Dynamic")
  end

  -- 3) Cross-language check against Python backend PROFILE_REGISTRY
  local py_bin = "backend/.venv/bin/python"
  local fh_py = io.open(py_bin, "r")
  if fh_py then
    fh_py:close()
  else
    py_bin = "python3"
  end

  local payload_path = tmp .. "/lua_profiles.json"
  write_file(payload_path, assert(dkjson.encode({
    master = master_profiles,
    settings = settings_profiles,
  })))

  local py_script = [[
import ast, json, sys
from pathlib import Path

sys.path.insert(0, str(Path("backend/src").resolve()))
try:
    from sgm_luthier.profiles import PROFILE_REGISTRY, get_profile
    backend_profiles = list(PROFILE_REGISTRY.keys())
    runtime_verified = True
except ModuleNotFoundError:
    tree = ast.parse(Path("backend/src/sgm_luthier/profiles.py").read_text(encoding="utf-8"))
    backend_profiles = None
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "PROFILE_REGISTRY"
        ):
            backend_profiles = [k.value for k in node.value.keys]
            break
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "PROFILE_REGISTRY":
                    backend_profiles = [k.value for k in node.value.keys]
                    break
    assert backend_profiles, "Failed to extract PROFILE_REGISTRY from profiles.py"
    runtime_verified = False

lua_data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
master_list = lua_data["master"]
settings_list = lua_data["settings"]

assert len(master_list) == len(set(master_list)), f"Duplicate profiles in Master UI: {master_list}"
assert len(settings_list) == len(set(settings_list)), f"Duplicate profiles in Settings UI: {settings_list}"
assert set(master_list) == set(backend_profiles), (
    f"Master UI profiles {sorted(master_list)} != backend PROFILE_REGISTRY {sorted(backend_profiles)}"
)
assert set(settings_list) == set(backend_profiles), (
    f"Settings UI profiles {sorted(settings_list)} != backend PROFILE_REGISTRY {sorted(backend_profiles)}"
)
if runtime_verified:
    for pname in set(master_list) | set(settings_list):
        resolved = get_profile(pname)
        assert resolved.name == pname
print(f"PROFILE_PARITY_OK backend={sorted(backend_profiles)} runtime={runtime_verified}")
]]
  local parity_script = tmp .. "/check_profile_parity.py"
  write_file(parity_script, py_script)
  local cmd = string.format("%s -B '%s' '%s' 2>&1", py_bin, parity_script, payload_path)
  local proc = assert(io.popen(cmd, "r"))
  local out = proc:read("*a")
  local ok_proc = proc:close()
  assert_true(ok_proc == true, "Python PROFILE_REGISTRY parity failed: " .. tostring(out))
  assert_true(out:find("PROFILE_PARITY_OK", 1, true) ~= nil, "expected PROFILE_PARITY_OK banner: " .. tostring(out))
end)

run_test("DRIFT-01: Cached available_profiles is authoritative (no defaults appended, stale snapped)", function()
  local tmp = make_temp_dir("sgm_profile_cache")
  local src_wav = write_pcm16_wav(tmp .. "/mix.wav", 48000, 2, 0.5, 440.0, 0.2)
  local cached_json = '["Modern_Metal","Streaming_Clean"]'

  -- 1) Master UI respects cached available_profiles exclusively and ignores stale default_profile
  local r_master = new_extended_reaper({ resource_path = tmp .. "/res_master" })
  r_master.SetExtState("SGM_Luthier", "available_profiles", cached_json, true)
  r_master.SetExtState("SGM_Luthier", "default_profile", "Streaming_Pop", true)
  local master_imgui = attach_imgui_mock(r_master, {
    inspect_combos = { ["Profile"] = true },
    close_on_frame = 2,
  })
  local tr = mock.add_track(r_master, "Mix")
  local it = mock.add_item_to_track(r_master, tr, {
    filename = src_wav,
    position = 0.0,
    length = 0.5,
  })
  mock.select_items(r_master, { it })
  assert_eq(mock.run_script(r_master, MASTER_SCRIPT), nil, "master cached inspect run")
  local m_items = master_imgui.combo_items["Profile"] or {}
  assert_eq(#m_items, 2, "Master UI must only list cached available_profiles without appending defaults")
  assert_eq(m_items[1], "Modern_Metal", "Master UI first cached profile")
  assert_eq(m_items[2], "Streaming_Clean", "Master UI second cached profile")
  assert_eq(master_imgui.combo_previews["Profile"], "Modern_Metal", "Master UI snaps stale default to valid profile")

  -- 2) Settings UI respects cached available_profiles exclusively and snaps stale default_profile
  local r_settings = new_extended_reaper({ resource_path = tmp .. "/res_settings" })
  r_settings.SetExtState("SGM_Luthier", "available_profiles", cached_json, true)
  r_settings.SetExtState("SGM_Luthier", "default_profile", "Streaming_Pop", true)
  local settings_imgui = attach_imgui_mock(r_settings, {
    inspect_combos = { ["Default Profile"] = true },
    close_on_frame = 2,
  })
  assert_eq(mock.run_script(r_settings, SETTINGS_SCRIPT), nil, "settings cached inspect run")
  local s_items = settings_imgui.combo_items["Default Profile"] or {}
  assert_eq(#s_items, 2, "Settings UI must only list cached available_profiles without appending defaults")
  assert_eq(s_items[1], "Modern_Metal", "Settings UI first cached profile")
  assert_eq(s_items[2], "Streaming_Clean", "Settings UI second cached profile")
  assert_eq(
    settings_imgui.combo_previews["Default Profile"],
    "Modern_Metal",
    "Settings UI snaps stale default to valid profile"
  )
end)

-- Summary
io.write(string.format("\nSummary: %d passed, %d failed\n", passed, failed))
if failed > 0 then
  os.exit(1)
end
os.exit(0)
