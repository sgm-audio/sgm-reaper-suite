-- @license MIT (c) 2026 Scott Mills / SGM Studios
-- Comprehensive Lua 5.4 test suite for SGM_Luthier_Core, dkjson, worker_client, and SGM_Audio_QC_Auditor.

local mock = require("tests.lua.reaper_mock")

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

local function with_reaper(r, fn)
  local prev = rawget(_G, "reaper")
  _G.reaper = r
  local results = table.pack(pcall(fn))
  _G.reaper = prev
  if not results[1] then error(results[2], 2) end
  return table.unpack(results, 2, results.n)
end

local function load_core(r)
  return with_reaper(r, function()
    package.loaded["Libraries.SGM_Luthier_Core"] = nil
    return dofile("Libraries/SGM_Luthier_Core.lua")
  end)
end

-- Deterministic waveform generators (stereo interleaved)
local function gen_clean_sine(sr, duration_sec, amplitude, freq)
  local n_frames = math.floor(sr * duration_sec)
  local samples = {}
  local idx = 1
  local omega = 2.0 * math.pi * (freq or 440.0) / sr
  for f = 0, n_frames - 1 do
    local s = amplitude * math.sin(omega * f)
    samples[idx] = s
    samples[idx + 1] = s
    idx = idx + 2
  end
  return samples
end

local function gen_silence(sr, duration_sec)
  local n_frames = math.floor(sr * duration_sec)
  local samples = {}
  for i = 1, n_frames * 2 do
    samples[i] = 0.0
  end
  return samples
end

local function gen_dc_and_hard_clip(sr, duration_sec, dc_val, clip_at_sec, clip_frames)
  local samples = gen_clean_sine(sr, duration_sec, 0.25, 220.0)
  for i = 1, #samples do
    samples[i] = samples[i] + dc_val
  end
  local start_frame = math.floor(clip_at_sec * sr)
  for f = 0, clip_frames - 1 do
    local base = (start_frame + f) * 2
    samples[base + 1] = 0.9998
  end
  return samples
end

local function gen_float_overs(sr, duration_sec, peak_val)
  local samples = gen_clean_sine(sr, duration_sec, 0.25, 440.0)
  -- Smooth unclipped float excursion strictly above 1.0 (not flat-top at <= 1.0)
  local center = math.floor(0.5 * sr)
  samples[center * 2 + 1] = peak_val
  samples[(center + 1) * 2 + 1] = peak_val + 0.05
  samples[(center + 2) * 2 + 1] = peak_val + 0.10
  samples[(center + 3) * 2 + 1] = peak_val + 0.03
  return samples
end

-- ============================================================================
-- 1. Core Library Tests: Version Guard, Paths, ExtState, JSON, Secret Redaction
-- ============================================================================

run_test("Core: REAPER >= 7.0 version guard accepts 7.x and rejects 6.x", function()
  local r7 = mock.new({ app_version = "7.22/macOS-arm64" })
  local core7 = load_core(r7)
  local ok7, ver7 = with_reaper(r7, function() return core7.check_reaper_version() end)
  assert_true(ok7, "REAPER 7.22 should pass version guard")
  assert_eq(ver7, "7.22/macOS-arm64", "returned version")

  local r6 = mock.new({ app_version = "6.82/win64" })
  local core6 = load_core(r6)
  local ok6, err6 = with_reaper(r6, function() return core6.check_reaper_version() end)
  assert_eq(ok6, false, "REAPER 6.82 must be rejected")
  assert_true(tostring(err6):find("7%.0") ~= nil, "error mentions REAPER 7.0")
end)

run_test("Core: Forward-slash paths anchored to reaper.GetResourcePath()", function()
  local r = mock.new({ resource_path = "C:\\Users\\Studio\\AppData\\Roaming\\REAPER\\" })
  local core = load_core(r)
  with_reaper(r, function()
    assert_eq(core.normalize_path("C:\\foo\\bar\\"), "C:/foo/bar", "normalize backslash and trailing slash")
    assert_eq(core.get_resource_path(), "C:/Users/Studio/AppData/Roaming/REAPER", "resource path normalized")
    assert_eq(
      core.get_data_dir(),
      "C:/Users/Studio/AppData/Roaming/REAPER/Data/SGM_Luthier",
      "data dir anchored to resource path"
    )
  end)
end)

run_test("Core: Persistent ExtState & Project ExtState roundtrip under SGM_Luthier", function()
  local r = mock.new()
  local core = load_core(r)
  with_reaper(r, function()
    core.set_config("mode", "remote")
    assert_eq(core.get_config("mode", "local"), "remote", "config roundtrip")
    assert_eq(r.GetExtState("SGM_Luthier", "mode"), "remote", "stored under SGM_Luthier")

    local payload = { schema_version = "1.0.0", acceptable = true }
    core.set_proj_json("last_audit", payload)
    local decoded = core.get_proj_json("last_audit")
    assert_eq(decoded.schema_version, "1.0.0", "proj json schema_version")
    assert_eq(decoded.acceptable, true, "proj json acceptable")
    local retval, raw = r.GetProjExtState(0, "SGM_Luthier", "last_audit")
    assert_eq(retval, 1, "proj extstate stored")
    assert_true(raw:find('"schema_version"') ~= nil, "raw json present")
  end)
end)

run_test("Core: dkjson handles null, empty arrays [], Unicode, and rejects NaN/Inf", function()
  local r = mock.new()
  local core = load_core(r)
  local json = core.json

  local obj = {
    schema_version = "1.0.0",
    lufs_i = json.null,
    hard_clip_events = json.array({}),
    rejection_reasons = json.array({}),
    note = "Café — SGM Audio",
  }
  local encoded = assert(json.encode(obj))
  assert_true(encoded:find('"lufs_i"%s*:%s*null') ~= nil, "null encoded")
  assert_true(encoded:find('"hard_clip_events"%s*:%s*%[%]') ~= nil, "empty array encoded as []")
  assert_true(encoded:find('"rejection_reasons"%s*:%s*%[%]') ~= nil, "empty rejection_reasons encoded as []")

  local decoded = assert(json.decode(encoded))
  assert_eq(decoded.schema_version, "1.0.0", "decoded schema_version")
  assert_eq(decoded.lufs_i, nil, "decoded null is nil")
  assert_eq(type(decoded.hard_clip_events), "table", "decoded array is table")
  assert_eq(#decoded.hard_clip_events, 0, "decoded empty array length 0")
  assert_eq(decoded.note, "Café — SGM Audio", "decoded UTF-8 string")

  local bad_nan = json.encode({ x = 0 / 0 })
  assert_eq(bad_nan, nil, "NaN must be rejected by JSON encoder")
  local bad_inf = json.encode({ x = math.huge })
  assert_eq(bad_inf, nil, "Inf must be rejected by JSON encoder")
end)

run_test("Core: Secret redaction strips Bearer tokens & ExtState API keys from console and diagnostics log", function()
  local tmp_res = make_temp_dir("sgm_secret_test")
  local r = mock.new({ resource_path = tmp_res })
  local core = load_core(r)
  local secret_token = "sgm_live_super_secret_token_987654321"

  with_reaper(r, function()
    core.set_config("api_token", secret_token)
    core.set_config("log_enabled", "1")
    core.log("INFO", "Auth header: Authorization: Bearer " .. secret_token .. " api_key=rawkey_123456")
    core.log("WARN", "Raw leak attempt: " .. secret_token)
  end)

  local console_out = mock.console(r)
  assert_true(console_out:find(secret_token, 1, true) == nil, "secret token MUST NOT appear in console")
  assert_true(console_out:find("rawkey_123456", 1, true) == nil, "raw api_key MUST NOT appear in console")
  assert_true(console_out:find("[REDACTED]", 1, true) ~= nil, "console contains [REDACTED]")

  local log_path = tmp_res .. "/Data/SGM_Luthier/logs/sgm_luthier_lua.log"
  local log_text = read_file(log_path)
  assert_true(log_text ~= nil and #log_text > 0, "diagnostics log file written")
  assert_true(log_text:find(secret_token, 1, true) == nil, "secret token MUST NOT appear in diagnostics log")
  assert_true(log_text:find("rawkey_123456", 1, true) == nil, "raw api_key MUST NOT appear in diagnostics log")
  assert_true(log_text:find("[REDACTED]", 1, true) ~= nil, "diagnostics log contains [REDACTED]")
end)

-- ============================================================================
-- 2. Worker Client Tests: macOS PATH, Windows Hidden Launcher, Async Poll,
--    Stale Heartbeat >15s, Cancel Flag in atexit(), Remote HTTPS curl
-- ============================================================================

run_test("WorkerClient: macOS Finder PATH probing finds Homebrew/local binaries", function()
  local r = mock.new({ os = "macOS-arm64", app_version = "7.22/macOS-arm64" })
  r._existing_files["/opt/homebrew/bin/sgm-luthier"] = true
  local core = load_core(r)
  local resolved = with_reaper(r, function()
    return core.worker.resolve_cli_binary("sgm-luthier")
  end)
  assert_eq(resolved, "/opt/homebrew/bin/sgm-luthier", "probed Homebrew path on macOS")

  local r2 = mock.new({ os = "OSX64", app_version = "7.22/OSX64" })
  r2._existing_files["/opt/homebrew/bin/sgm-luthier"] = false
  r2._existing_files["/usr/local/bin/sgm-luthier"] = true
  local core2 = load_core(r2)
  local resolved2 = with_reaper(r2, function()
    return core2.worker.resolve_cli_binary("sgm-luthier")
  end)
  assert_eq(resolved2, "/usr/local/bin/sgm-luthier", "fell back to /usr/local/bin on macOS")
end)

run_test("WorkerClient: Windows hidden-window launcher avoids cmd.exe and uses timeout -1", function()
  local tmp_res = make_temp_dir("sgm_win_test")
  local r = mock.new({ os = "Win64", app_version = "7.22/win64", resource_path = tmp_res })
  r._existing_files["C:/Tools/sgm-luthier.exe"] = true
  local core = load_core(r)

  with_reaper(r, function()
    core.set_config("cli_path", "C:/Tools/sgm-luthier.exe")
    local handle = core.worker.submit_local_job({
      job_id = "win_job_01",
      op = "audit",
      input_wav = "C:/Audio/Test Mix.wav",
      sample_rate = 48000,
      channels = 2,
      on_complete = function() end,
      on_error = function() end,
    })
    assert_true(handle ~= nil, "job handle returned")
    assert_eq(#r._exec_calls, 1, "ExecProcess called once")
    local call = r._exec_calls[1]
    assert_eq(call.timeout, -1, "ExecProcess MUST use timeout -1 (non-blocking)")
    assert_true(call.cmd:lower():find("cmd%.exe") == nil, "Windows launcher MUST NOT invoke cmd.exe")
    assert_true(call.cmd:lower():find("wscript%.exe") ~= nil, "Windows launcher uses wscript.exe hidden runner")
    local vbs = read_file(handle.job_dir .. "/launch.vbs")
    assert_true(vbs ~= nil and vbs:find("WScript.Shell", 1, true) ~= nil, "launch.vbs generated")
    assert_true(vbs:find(", 0, False", 1, true) ~= nil, "launch.vbs runs with window style 0 (hidden)")
  end)
end)

run_test("WorkerClient: Async defer poll tracks status.json and detects stale heartbeat (>15s)", function()
  local tmp_res = make_temp_dir("sgm_stale_test")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 100.0 })
  r._existing_files["/usr/local/bin/sgm-luthier"] = true
  local core = load_core(r)

  local err_received = nil
  local job_dir = nil
  with_reaper(r, function()
    local handle = core.worker.submit_local_job({
      job_id = "stale_job_01",
      op = "audit",
      input_wav = "/tmp/sample.wav",
      sample_rate = 48000,
      channels = 2,
      stale_timeout_sec = 15.0,
      on_complete = function() error("should not complete") end,
      on_error = function(msg) err_received = msg end,
    })
    job_dir = handle.job_dir
    -- Write one initial heartbeat at t=100, then freeze it while clock advances past 15s
    write_file(job_dir .. "/status.json", assert(core.json.encode({
      job_id = "stale_job_01",
      state = "running",
      progress_pct = 20.0,
      stage = "auditing",
      pid = 4321,
      heartbeat_ts = 100.0,
      outputs = {},
      error = core.json.null,
    })))
    mock.drain_defer(r, 40, function(_step, rr)
      rr._now = rr._now + 1.0
    end)
  end)

  assert_true(err_received ~= nil, "stale heartbeat must trigger on_error")
  assert_true(tostring(err_received):lower():find("stale") ~= nil, "error message mentions stale heartbeat")
  assert_true(read_file(job_dir .. "/cancel.flag") ~= nil, "cancel.flag written when heartbeat goes stale")
end)

run_test("WorkerClient: atexit writes cancel.flag for in-flight job, not for completed job", function()
  local tmp_res = make_temp_dir("sgm_atexit_test")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 500.0 })
  r._existing_files["/usr/local/bin/sgm-luthier"] = true
  local core = load_core(r)

  -- Case A: script exits mid-job -> cancel.flag MUST be written
  local active_dir = nil
  with_reaper(r, function()
    local handle = core.worker.submit_local_job({
      job_id = "abort_job_01",
      op = "audit",
      input_wav = "/tmp/sample.wav",
      sample_rate = 48000,
      channels = 2,
      on_complete = function() end,
      on_error = function() end,
    })
    active_dir = handle.job_dir
    -- Simulate REAPER terminating the script before completion
    mock.run_atexit(r)
  end)
  assert_true(read_file(active_dir .. "/cancel.flag") ~= nil, "atexit must write cancel.flag for active job")

  -- Case B: job finishes normally -> cancel.flag MUST NOT be written
  local r2 = mock.new({ os = "Other", resource_path = tmp_res, start_time = 600.0 })
  r2._existing_files["/usr/local/bin/sgm-luthier"] = true
  local core2 = load_core(r2)
  local done_status = nil
  local done_dir = nil
  with_reaper(r2, function()
    local handle = core2.worker.submit_local_job({
      job_id = "done_job_01",
      op = "audit",
      input_wav = "/tmp/sample.wav",
      sample_rate = 48000,
      channels = 2,
      on_complete = function(st) done_status = st end,
      on_error = function(e) error("unexpected error: " .. tostring(e)) end,
    })
    done_dir = handle.job_dir
    write_file(done_dir .. "/status.json", assert(core2.json.encode({
      job_id = "done_job_01",
      state = "done",
      progress_pct = 100.0,
      stage = "done",
      pid = 9999,
      heartbeat_ts = 601.0,
      outputs = { receipt_json = done_dir .. "/receipt.json" },
      error = core2.json.null,
    })))
    mock.drain_defer(r2, 20, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)
  assert_true(done_status ~= nil and done_status.state == "done", "job completed normally")
  assert_eq(read_file(done_dir .. "/cancel.flag"), nil, "no cancel.flag after normal completion")
end)

run_test("WorkerClient: Remote HTTPS mode uses curl -K with ExtState Bearer token (never in cmd/logs)", function()
  local tmp_res = make_temp_dir("sgm_remote_test")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 200.0 })
  local core = load_core(r)
  local secret = "sgm_remote_bearer_xyz_secret_777"
  local completed = nil

  -- Reject plain HTTP to remote host
  with_reaper(r, function()
    core.set_config("remote_url", "http://evil.example.com")
    core.set_config("api_token", secret)
    local ok, err = pcall(function()
      core.worker.submit_remote_job({
        op = "audit",
        input_wav = "/tmp/audio.wav",
        on_complete = function() end,
        on_error = function() end,
      })
    end)
    assert_eq(ok, false, "plain HTTP remote URL must be rejected")
    assert_true(tostring(err):lower():find("https") ~= nil, "error requires HTTPS")
  end)

  -- Valid HTTPS submission + poll + receipt download
  local r2 = mock.new({ os = "Other", resource_path = tmp_res, start_time = 200.0 })
  local core2 = load_core(r2)
  r2._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "remote curl ExecProcess MUST be non-blocking (-1)")
    assert_true(cmd:find(secret, 1, true) == nil, "Bearer token MUST NOT appear in curl command line")
    assert_true(cmd:find("-K", 1, true) ~= nil, "curl uses -K config file for Authorization header")
    -- Inspect output path (-o "...") and sentinel (.done) from command to simulate curl result
    local out_path = cmd:match('%-o "([^"]+)"')
    local done_path = cmd:match('touch "([^"]+)"')
    if out_path and out_path:find("submit_resp.json", 1, true) then
      write_file(out_path, '{"job_id":"audit-remote01","state":"queued","progress_pct":0,"stage":"queued",'
        .. '"pid":101,"heartbeat_ts":201.0,"outputs":{},"error":null}')
    elseif out_path and out_path:find("status.json", 1, true) then
      write_file(out_path, '{"job_id":"audit-remote01","state":"done","progress_pct":100,"stage":"done",'
        .. '"pid":101,"heartbeat_ts":202.0,"outputs":{"files":["receipt.json"]},"error":null}')
    elseif out_path and out_path:find("receipt.json", 1, true) then
      write_file(out_path, '{"schema_version":"1.0.0","lufs_i":-14.0,"lufs_s_max":-13.5,'
        .. '"true_peak_dbtp":-1.5,"sample_peak_dbfs":-1.6,"dc_offset":0.0,'
        .. '"noise_floor_p10_db":-72.0,"float_overs_count":0,"hard_clip_events":[],'
        .. '"acceptable":true,"rejection_reasons":[]}')
    end
    if done_path then
      write_file(done_path, "200")
    end
    return "0"
  end

  local job_dir = nil
  with_reaper(r2, function()
    core2.set_config("remote_url", "https://gpu.sgm-audio.dev")
    core2.set_config("api_token", secret)
    core2.set_config("log_enabled", "1")
    local handle = core2.worker.submit_remote_job({
      op = "audit",
      input_wav = "/tmp/audio.wav",
      on_complete = function(st, receipt) completed = { status = st, receipt = receipt } end,
      on_error = function(e) error("remote job error: " .. tostring(e)) end,
    })
    job_dir = handle.job_dir
    mock.drain_defer(r2, 50, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)

  assert_true(completed ~= nil, "remote HTTPS job completed")
  assert_eq(completed.status.state, "done", "remote job reached done")
  assert_true(completed.receipt ~= nil and completed.receipt.acceptable == true, "receipt downloaded")
  assert_eq(read_file(job_dir .. "/.curl_auth.cfg"), nil, "auth cfg file cleaned up after completion")
  local console_out = mock.console(r2)
  assert_true(console_out:find(secret, 1, true) == nil, "Bearer token NEVER logged to console")
  local log_text = read_file(tmp_res .. "/Data/SGM_Luthier/logs/sgm_luthier_lua.log") or ""
  assert_true(log_text:find(secret, 1, true) == nil, "Bearer token NEVER written to diagnostics log")
end)

run_test("WorkerClient: DRIFT-02 remote master forwards target_lufs/ceiling, downloads master.wav & rewrites paths",
function()
  local tmp_res = make_temp_dir("sgm_remote_master")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 250.0 })
  local core = load_core(r)
  local secret = "sgm_remote_master_secret_111"
  local completed = nil
  local submit_cmd = nil
  local downloaded_urls = {}

  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "remote master curl ExecProcess MUST be non-blocking (-1)")
    assert_true(cmd:find(secret, 1, true) == nil, "Bearer token MUST NOT appear in curl command line")
    local out_path = cmd:match('%-o "([^"]+)"')
    local done_path = cmd:match('touch "([^"]+)"')
    if out_path and out_path:find("submit_resp.json", 1, true) then
      submit_cmd = cmd
      write_file(out_path, '{"job_id":"master-r01","state":"queued","progress_pct":0,"stage":"queued",'
        .. '"pid":201,"heartbeat_ts":251.0,"outputs":{},"error":null}')
    elseif out_path and out_path:find("status.json", 1, true) then
      write_file(out_path, '{"job_id":"master-r01","state":"done","progress_pct":100,"stage":"done",'
        .. '"pid":201,"heartbeat_ts":252.0,"outputs":{'
        .. '"output_wav":"/srv/remote_gpu/jobs/master-r01/master.wav",'
        .. '"receipt_json":"/srv/remote_gpu/jobs/master-r01/receipt.json",'
        .. '"files":["master.wav","receipt.json"]},"error":null}')
    elseif out_path and out_path:find("receipt.json", 1, true) then
      downloaded_urls[#downloaded_urls + 1] = cmd
      write_file(out_path, '{"schema_version":"1.0.0","profile":"Modern_Metal",'
        .. '"output_wav":"/srv/remote_gpu/jobs/master-r01/master.wav",'
        .. '"sample_count_match":true,"sample_rate":48000,'
        .. '"input_metrics":{"lufs_i":-14.0,"true_peak_dbtp":-1.5},'
        .. '"output_metrics":{"lufs_i":-8.5,"true_peak_dbtp":-0.5}}')
    elseif out_path and out_path:find("master.wav", 1, true) then
      downloaded_urls[#downloaded_urls + 1] = cmd
      write_file(out_path, "RIFF....WAVEfmt ")
    end
    if done_path then
      write_file(done_path, "200")
    end
    return "0"
  end

  local job_dir = nil
  with_reaper(r, function()
    core.set_config("remote_url", "https://gpu.sgm-audio.dev")
    core.set_config("api_token", secret)
    local handle = core.worker.submit_remote_job({
      op = "master",
      input_wav = "/tmp/mix.wav",
      profile = "Modern_Metal",
      target_lufs = -8.5,
      true_peak_ceiling_dbtp = -0.5,
      slice_start_sec = 1.25,
      slice_len_sec = 4.0,
      on_complete = function(st, receipt) completed = { status = st, receipt = receipt } end,
      on_error = function(e) error("remote master error: " .. tostring(e)) end,
    })
    job_dir = handle.job_dir
    mock.drain_defer(r, 80, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)

  assert_true(submit_cmd ~= nil, "POST /jobs/master executed")
  assert_true(submit_cmd:find('profile=Modern_Metal', 1, true) ~= nil, "profile forwarded on POST /jobs/master")
  assert_true(submit_cmd:find('target_lufs=-8.5', 1, true) ~= nil, "target_lufs forwarded on POST /jobs/master")
  assert_true(
    submit_cmd:find('true_peak_ceiling_dbtp=-0.5', 1, true) ~= nil,
    "true_peak_ceiling_dbtp forwarded on POST /jobs/master"
  )
  assert_true(submit_cmd:find('slice_start_sec=1.25', 1, true) ~= nil, "slice_start_sec forwarded")
  assert_true(submit_cmd:find('slice_len_sec=4.0', 1, true) ~= nil, "slice_len_sec forwarded")

  assert_true(completed ~= nil, "remote master completed")
  local expected_wav = job_dir .. "/master.wav"
  local expected_receipt = job_dir .. "/receipt.json"
  assert_true(read_file(expected_wav) ~= nil, "master.wav downloaded into local job_dir")
  assert_eq(completed.status.outputs.output_wav, expected_wav, "status.outputs.output_wav rewritten to local path")
  assert_eq(
    completed.status.outputs.receipt_json,
    expected_receipt,
    "status.outputs.receipt_json rewritten to local path"
  )
  assert_eq(completed.receipt.output_wav, expected_wav, "receipt.output_wav rewritten to local path")
  local disk_receipt = read_file(expected_receipt) or ""
  assert_true(
    disk_receipt:find("/srv/remote_gpu", 1, true) == nil,
    "local receipt.json must not retain remote server path"
  )
  assert_eq(read_file(job_dir .. "/.curl_auth.cfg"), nil, "auth cfg cleaned up after remote master completion")
end)

run_test("WorkerClient: DRIFT-02 remote split downloads all 4 stem WAVs and rewrites status/receipt paths", function()
  local tmp_res = make_temp_dir("sgm_remote_split")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 260.0 })
  local core = load_core(r)
  local secret = "sgm_remote_split_secret_222"
  local completed = nil
  local downloaded_files = {}

  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "remote split curl ExecProcess MUST be non-blocking (-1)")
    assert_true(cmd:find(secret, 1, true) == nil, "Bearer token MUST NOT appear in curl command line")
    local out_path = cmd:match('%-o "([^"]+)"')
    local done_path = cmd:match('touch "([^"]+)"')
    if out_path and out_path:find("submit_resp.json", 1, true) then
      write_file(out_path, '{"job_id":"split-r01","state":"queued","progress_pct":0,"stage":"queued",'
        .. '"pid":301,"heartbeat_ts":261.0,"outputs":{},"error":null}')
    elseif out_path and out_path:find("status.json", 1, true) then
      write_file(out_path, '{"job_id":"split-r01","state":"done","progress_pct":100,"stage":"done",'
        .. '"pid":301,"heartbeat_ts":262.0,"outputs":{'
        .. '"receipt_json":"/srv/remote_gpu/jobs/split-r01/receipt.json",'
        .. '"stems":{'
        .. '"drums":"/srv/remote_gpu/jobs/split-r01/stem_drums.wav",'
        .. '"bass":"/srv/remote_gpu/jobs/split-r01/stem_bass.wav",'
        .. '"vocals":"/srv/remote_gpu/jobs/split-r01/stem_vocals.wav",'
        .. '"other":"/srv/remote_gpu/jobs/split-r01/stem_other.wav"},'
        .. '"files":["stem_drums.wav","stem_bass.wav","stem_vocals.wav","stem_other.wav","receipt.json"]}'
        .. ',"error":null}')
    elseif out_path and out_path:find("receipt.json", 1, true) then
      downloaded_files["receipt.json"] = true
      write_file(out_path, '{"schema_version":"1.0.0","op":"split","sample_rate":48000,"input_frames":96000,'
        .. '"stems":{'
        .. '"drums":"/srv/remote_gpu/jobs/split-r01/stem_drums.wav",'
        .. '"bass":"/srv/remote_gpu/jobs/split-r01/stem_bass.wav",'
        .. '"vocals":"/srv/remote_gpu/jobs/split-r01/stem_vocals.wav",'
        .. '"other":"/srv/remote_gpu/jobs/split-r01/stem_other.wav"}}')
    elseif out_path and out_path:match("stem_[a-z]+%.wav$") then
      local fname = out_path:match("([^/]+)$")
      downloaded_files[fname] = true
      assert_true(
        cmd:find("/jobs/split-r01/files/" .. fname, 1, true) ~= nil,
        "stem downloaded from /jobs/{id}/files/" .. fname
      )
      write_file(out_path, "RIFF....WAVEfmt ")
    end
    if done_path then
      write_file(done_path, "200")
    end
    return "0"
  end

  local job_dir = nil
  with_reaper(r, function()
    core.set_config("remote_url", "https://gpu.sgm-audio.dev")
    core.set_config("api_token", secret)
    local handle = core.worker.submit_remote_job({
      op = "split",
      input_wav = "/tmp/mix.wav",
      on_complete = function(st, receipt) completed = { status = st, receipt = receipt } end,
      on_error = function(e) error("remote split error: " .. tostring(e)) end,
    })
    job_dir = handle.job_dir
    mock.drain_defer(r, 120, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)

  assert_true(completed ~= nil, "remote split completed")
  local stems = { "drums", "bass", "vocals", "other" }
  for i = 1, #stems do
    local s = stems[i]
    local fname = "stem_" .. s .. ".wav"
    local expected_local = job_dir .. "/" .. fname
    assert_true(downloaded_files[fname], fname .. " must be downloaded via GET /jobs/{id}/files/{name}")
    assert_true(read_file(expected_local) ~= nil, fname .. " must exist in local job_dir")
    assert_eq(completed.status.outputs.stems[s], expected_local, "status stem path rewritten for " .. s)
    assert_eq(completed.receipt.stems[s], expected_local, "receipt stem path rewritten for " .. s)
  end
  assert_eq(read_file(job_dir .. "/.curl_auth.cfg"), nil, "auth cfg cleaned up after remote split completion")
end)

run_test("WorkerClient: DRIFT-02 remote cancel defers auth_cfg cleanup until async DELETE finishes", function()
  -- Subcase 1: POSIX async cancel keeps auth_cfg alive until delete.done appears
  local tmp_posix = make_temp_dir("sgm_remote_cancel_posix")
  local r = mock.new({ os = "Other", resource_path = tmp_posix, start_time = 300.0 })
  local core = load_core(r)
  local secret = "sgm_cancel_race_secret_333"
  local delete_cmd = nil
  local delete_done_path = nil

  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "cancel curl ExecProcess MUST be non-blocking (-1)")
    assert_true(cmd:find(secret, 1, true) == nil, "Bearer token MUST NOT appear in cancel curl cmdline")
    local out_path = cmd:match('%-o "([^"]+)"')
    local done_path = cmd:match('touch "([^"]+)"')
    if out_path and out_path:find("submit_resp.json", 1, true) then
      write_file(out_path, '{"job_id":"split-cancel01","state":"queued","progress_pct":0,"stage":"queued",'
        .. '"pid":401,"heartbeat_ts":301.0,"outputs":{},"error":null}')
      if done_path then write_file(done_path, "200") end
    elseif cmd:find("-X DELETE", 1, true) then
      -- Simulate async DELETE still in-flight: do NOT touch delete.done yet
      delete_cmd = cmd
      delete_done_path = done_path
    elseif out_path and out_path:find("status.json", 1, true) then
      write_file(out_path, '{"job_id":"split-cancel01","state":"running","progress_pct":25,"stage":"separating",'
        .. '"pid":401,"heartbeat_ts":302.0,"outputs":{},"error":null}')
      if done_path then write_file(done_path, "200") end
    end
    return "0"
  end

  local job_dir = nil
  local auth_cfg_path = nil
  with_reaper(r, function()
    core.set_config("remote_url", "https://gpu.sgm-audio.dev")
    core.set_config("api_token", secret)
    local handle = core.worker.submit_remote_job({
      op = "split",
      input_wav = "/tmp/mix.wav",
      on_complete = function() error("cancelled job must not complete") end,
      on_error = function() end,
    })
    job_dir = handle.job_dir
    auth_cfg_path = job_dir .. "/.curl_auth.cfg"

    -- Pump two defer ticks so submit completes and remote_job_id is populated
    for _ = 1, 2 do
      local fn = table.remove(r._defer_queue, 1)
      if fn then fn() end
    end
    assert_eq(handle.remote_job_id, "split-cancel01", "remote_job_id acquired before cancel")

    handle.cancel("user_cancel")
    assert_true(delete_cmd ~= nil, "async DELETE launched")
    assert_true(delete_cmd:find("-K", 1, true) ~= nil, "DELETE uses -K auth_cfg")
    assert_true(
      delete_cmd:find("rm -f", 1, true) ~= nil,
      "POSIX async DELETE command removes auth_cfg only after curl exits"
    )
    assert_true(
      read_file(auth_cfg_path) ~= nil,
      "auth_cfg MUST NOT be deleted synchronously before async DELETE finishes"
    )

    -- Pump 2 ticks while DELETE is still in-flight (delete.done missing): auth_cfg must remain
    for _ = 1, 2 do
      r._now = r._now + 0.5
      local fn = table.remove(r._defer_queue, 1)
      if fn then fn() end
    end
    assert_true(read_file(auth_cfg_path) ~= nil, "auth_cfg must remain while delete.done is absent")

    -- Simulate async DELETE finishing by writing delete.done
    assert_true(delete_done_path ~= nil, "delete.done sentinel path present")
    write_file(delete_done_path, "0")
    mock.drain_defer(r, 20, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)
  assert_eq(read_file(auth_cfg_path), nil, "auth_cfg MUST be cleaned up once async DELETE finishes")

  -- Subcase 2: Windows hidden VBS waits for curl.exe (True) before deleting auth_cfg, and atexit preserves it
  local tmp_win = make_temp_dir("sgm_remote_cancel_win")
  local rw = mock.new({ os = "Win64", app_version = "7.22/win64", resource_path = tmp_win, start_time = 400.0 })
  local corew = load_core(rw)
  local win_auth_cfg = nil
  local win_job_dir = nil

  rw._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "Windows remote curl ExecProcess MUST be non-blocking (-1)")
    if cmd:find("curl_submit.vbs", 1, true) then
      local dir = cmd:match('"([^"]+)/curl_submit%.vbs"')
      if dir then
        write_file(dir .. "/submit_resp.json", '{"job_id":"master-win01","state":"queued","progress_pct":0,'
          .. '"stage":"queued","pid":501,"heartbeat_ts":401.0,"outputs":{},"error":null}')
        write_file(dir .. "/submit.done", "0")
      end
    end
    return "0"
  end

  with_reaper(rw, function()
    corew.set_config("remote_url", "https://gpu.sgm-audio.dev")
    corew.set_config("api_token", secret)
    local handle = corew.worker.submit_remote_job({
      op = "master",
      input_wav = "C:/Audio/mix.wav",
      on_complete = function() end,
      on_error = function() end,
    })
    win_job_dir = handle.job_dir
    win_auth_cfg = win_job_dir .. "/.curl_auth.cfg"
    local fn = table.remove(rw._defer_queue, 1)
    if fn then fn() end
    assert_eq(handle.remote_job_id, "master-win01", "Windows remote_job_id acquired")

    -- Simulate script termination via atexit while job is active
    mock.run_atexit(rw)
    assert_true(
      read_file(win_auth_cfg) ~= nil,
      "Windows atexit cancel MUST NOT synchronously delete auth_cfg before wscript DELETE reads it"
    )
    local vbs = read_file(win_job_dir .. "/curl_delete.vbs") or ""
    assert_true(vbs:find("sh.Run(", 1, true) ~= nil and vbs:find(", 0, True)", 1, true) ~= nil,
      "curl_delete.vbs waits for curl.exe synchronously in background")
    assert_true(vbs:find("DeleteFile", 1, true) ~= nil, "curl_delete.vbs deletes auth_cfg after curl.exe exits")
    assert_true(
      vbs:find("sh.Run(", 1, true) < vbs:find("DeleteFile", 1, true),
      "curl_delete.vbs deletes auth_cfg strictly AFTER sh.Run completes"
    )
  end)
end)

run_test("WorkerClient: DRIFT-02 missing remote WAV artifact fails cleanly instead of leaking remote path", function()
  local tmp_res = make_temp_dir("sgm_remote_dl_fail")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 500.0 })
  local core = load_core(r)
  local secret = "sgm_dl_fail_secret_444"
  local err_msg = nil
  local completed = false

  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "remote curl ExecProcess MUST be non-blocking (-1)")
    local out_path = cmd:match('%-o "([^"]+)"')
    local done_path = cmd:match('touch "([^"]+)"')
    if out_path and out_path:find("submit_resp.json", 1, true) then
      write_file(out_path, '{"job_id":"master-fail01","state":"queued","progress_pct":0,"stage":"queued",'
        .. '"pid":601,"heartbeat_ts":501.0,"outputs":{},"error":null}')
    elseif out_path and out_path:find("status.json", 1, true) then
      write_file(out_path, '{"job_id":"master-fail01","state":"done","progress_pct":100,"stage":"done",'
        .. '"pid":601,"heartbeat_ts":502.0,"outputs":{'
        .. '"output_wav":"/srv/remote_gpu/jobs/master-fail01/master.wav",'
        .. '"files":["master.wav","receipt.json"]},"error":null}')
    elseif out_path and out_path:find("receipt.json", 1, true) then
      write_file(out_path, '{"schema_version":"1.0.0","output_wav":"/srv/remote_gpu/jobs/master-fail01/master.wav"}')
    end
    -- Intentionally do NOT write master.wav to simulate HTTP 404 / curl -f failure
    if done_path then
      write_file(done_path, "22")
    end
    return "0"
  end

  local job_dir = nil
  with_reaper(r, function()
    core.set_config("remote_url", "https://gpu.sgm-audio.dev")
    core.set_config("api_token", secret)
    local handle = core.worker.submit_remote_job({
      op = "master",
      input_wav = "/tmp/mix.wav",
      on_complete = function() completed = true end,
      on_error = function(e) err_msg = e end,
    })
    job_dir = handle.job_dir
    mock.drain_defer(r, 80, function(_step, rr) rr._now = rr._now + 0.5 end)
  end)

  assert_eq(completed, false, "on_complete MUST NOT fire when master.wav download fails")
  assert_true(err_msg ~= nil and err_msg:find("master.wav", 1, true) ~= nil, "on_error reports missing master.wav")
  assert_eq(read_file(job_dir .. "/.curl_auth.cfg"), nil, "auth cfg cleaned up after download failure")
end)

-- ============================================================================
-- 3. Pure-Lua Audio QC Auditor Tests (Zero Python, Atomic Undo, UI Freeze, Leaks)
-- ============================================================================

run_test("QC Auditor: Invalid selection (0 items) opens 0 undo blocks, 0 UI imbalance, 0 accessor leaks", function()
  local r = mock.new()
  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "script should exit cleanly without runtime error")
  assert_eq(r._undo_begin_count, 0, "0 undo blocks opened on empty selection")
  assert_eq(r._undo_end_count, 0, "0 undo blocks closed on empty selection")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balance == 0")
  assert_eq(r._accessors_created, 0, "0 audio accessors created")
  assert_eq(mock.active_accessor_count(r), 0, "0 audio accessors leaked")
end)

run_test("QC Auditor: MIDI-only take selection opens 0 undo blocks and leaks 0 accessors", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Synth MIDI")
  local it = mock.add_item_to_track(r, tr, { is_midi = true, take_name = "MIDI Clip" })
  mock.select_items(r, { it })

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "script handles MIDI-only selection cleanly")
  assert_eq(r._undo_begin_count, 0, "0 undo blocks opened for MIDI-only selection")
  assert_eq(r._undo_end_count, 0, "0 undo blocks closed")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balance == 0")
  assert_eq(mock.active_accessor_count(r), 0, "0 accessors leaked")
end)

run_test("QC Auditor: Clean audio passes offline QC, emits schema-valid AuditReceipt, 1 atomic undo (1|8)", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Master Bus")
  local sr = 48000
  -- Clean quiet sine with a silent lead-in so p10 noise floor is well below -40 dBFS
  local samples = gen_clean_sine(sr, 3.5, 0.25, 440.0)
  -- Make first 0.5s low-level room tone (-70 dBFS) so 10th percentile noise floor is ~-70 dBFS
  for i = 1, math.floor(0.5 * sr) * 2 do
    samples[i] = 0.0003 * math.sin(i * 0.1)
  end
  local it = mock.add_item_to_track(r, tr, {
    samplerate = sr,
    channels = 2,
    position = 10.0,
    samples = samples,
    norm_metrics = {
      lufs_i = -14.2,
      lufs_s_max = -12.8,
      true_peak_dbtp = -1.8,
      sample_peak_dbfs = -12.04,
    },
  })
  mock.select_items(r, { it })

  local err, steps = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "clean audit completed without error")
  assert_true(steps >= 1, "chunked AudioAccessor ran inside defer()")

  -- Undo & UI balance checks
  assert_eq(r._undo_begin_count, 1, "exactly 1 Undo_BeginBlock2")
  assert_eq(r._undo_end_count, 1, "exactly 1 Undo_EndBlock2")
  assert_eq(r._undo_depth, 0, "undo depth balanced to 0")
  assert_eq(r._undo_history[1].desc, "SGM: Audio QC Audit", "exact undo description")
  assert_eq(r._undo_history[1].extraflags, (1 | 8), "undo flags 1 | 8")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balance == 0")

  -- Accessor lifecycle
  assert_eq(r._accessors_created, 1, "1 accessor created")
  assert_eq(r._accessors_destroyed, 1, "1 accessor destroyed")
  assert_eq(mock.active_accessor_count(r), 0, "0 accessors leaked")

  -- Track color & markers
  assert_true(tr.color ~= nil and tr.color ~= 0, "track PASS color applied")
  assert_eq(#r._markers, 0, "no clip markers dropped on clean audio")

  -- Saved AuditReceipt JSON in ProjExtState
  local retval, raw_json = r.GetProjExtState(0, "SGM_Luthier", "audit_receipt_" .. it.guid)
  assert_eq(retval, 1, "AuditReceipt saved via SetProjExtState")
  assert_true(raw_json:find('"hard_clip_events"%s*:%s*%[%]') ~= nil, "empty hard_clip_events serialized as []")
  assert_true(raw_json:find('"rejection_reasons"%s*:%s*%[%]') ~= nil, "empty rejection_reasons serialized as []")

  local core = load_core(r)
  local receipt = assert(core.json.decode(raw_json))
  assert_eq(receipt.schema_version, "1.0.0", "schema_version == 1.0.0")
  assert_near(receipt.lufs_i, -14.2, 0.05, "lufs_i from CalculateNormalization")
  assert_near(receipt.lufs_s_max, -12.8, 0.05, "lufs_s_max from CalculateNormalization")
  assert_near(receipt.true_peak_dbtp, -1.8, 0.05, "true_peak_dbtp from CalculateNormalization")
  assert_near(receipt.dc_offset, 0.0, 0.002, "dc_offset near 0")
  assert_true(receipt.noise_floor_p10_db < -50.0, "10th-percentile noise floor accurately reflects quiet frames")
  assert_eq(receipt.float_overs_count, 0, "0 float overs")
  assert_eq(#receipt.hard_clip_events, 0, "0 hard clip events")
  assert_eq(receipt.acceptable, true, "clean audio marked acceptable=true")
end)

run_test("QC Auditor: Detects DC offset, flat-top hard clip burst, drops clip marker & FAIL color", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Clipped Guitar")
  local sr = 48000
  local samples = gen_dc_and_hard_clip(sr, 1.5, 0.05, 0.5, 12)
  local it = mock.add_item_to_track(r, tr, {
    samplerate = sr,
    channels = 2,
    position = 4.0,
    samples = samples,
    norm_metrics = {
      lufs_i = -11.5,
      true_peak_dbtp = -0.01,
    },
  })
  mock.select_items(r, { it })

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "audit completed cleanly")
  assert_eq(r._undo_begin_count, r._undo_end_count, "undo balanced")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balanced")
  assert_eq(r._accessors_created, r._accessors_destroyed, "0 accessor leaks")

  local _, raw_json = r.GetProjExtState(0, "SGM_Luthier", "audit_receipt_" .. it.guid)
  local core = load_core(r)
  local receipt = assert(core.json.decode(raw_json))
  assert_eq(receipt.acceptable, false, "clipped + DC audio rejected")
  assert_near(receipt.dc_offset, 0.05, 0.005, "DC offset measured accurately")
  assert_eq(#receipt.hard_clip_events, 1, "1 flat-top hard clip event detected")
  assert_near(receipt.hard_clip_events[1].time_sec, 0.5, 0.002, "clip timestamp accurate")
  assert_eq(receipt.hard_clip_events[1].channel, 0, "clip channel is 0-indexed")
  assert_true(receipt.hard_clip_events[1].duration_ms > 0.2, "clip duration_ms positive")

  -- Project marker placed at item.position + clip.time_sec = 4.5s
  assert_eq(#r._markers, 1, "1 clip marker dropped")
  assert_near(r._markers[1].pos, 4.5, 0.005, "clip marker placed at item position + offset")
end)

run_test("QC Auditor: Floating-point overs (>1.0) counted without misclassifying as hard_clip_events", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Float Bus")
  local sr = 48000
  local samples = gen_float_overs(sr, 1.0, 1.25)
  local it = mock.add_item_to_track(r, tr, {
    samplerate = sr,
    channels = 2,
    samples = samples,
    norm_metrics = {
      lufs_i = -12.0,
      true_peak_dbtp = 2.6,
    },
  })
  mock.select_items(r, { it })

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "audit completed cleanly")

  local _, raw_json = r.GetProjExtState(0, "SGM_Luthier", "audit_receipt_" .. it.guid)
  local core = load_core(r)
  local receipt = assert(core.json.decode(raw_json))
  assert_eq(receipt.float_overs_count, 4, "4 floating-point overs counted")
  assert_eq(#receipt.hard_clip_events, 0, "unclipped float overs MUST NOT be classified as hard_clip_events")
  assert_eq(receipt.acceptable, false, "float overs fail QC")
end)

run_test("QC Auditor: Silence & short audio emit deterministic -120 dB floors and JSON null LUFS (no NaN)", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Silent Short")
  local sr = 48000
  local samples = gen_silence(sr, 0.2)
  local it = mock.add_item_to_track(r, tr, {
    samplerate = sr,
    channels = 2,
    samples = samples,
  })
  mock.select_items(r, { it })

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "audit completed cleanly")

  local _, raw_json = r.GetProjExtState(0, "SGM_Luthier", "audit_receipt_" .. it.guid)
  assert_true(raw_json:find('"lufs_i"%s*:%s*null') ~= nil, "lufs_i is JSON null")
  assert_true(raw_json:find('"lufs_s_max"%s*:%s*null') ~= nil, "lufs_s_max is JSON null")
  local core = load_core(r)
  local receipt = assert(core.json.decode(raw_json))
  assert_eq(receipt.true_peak_dbtp, -120.0, "true peak floored at -120.0")
  assert_eq(receipt.sample_peak_dbfs, -120.0, "sample peak floored at -120.0")
  assert_eq(receipt.noise_floor_p10_db, -120.0, "noise floor floored at -120.0")
  assert_eq(receipt.acceptable, false, "silence/short clip rejected")
end)

run_test("QC Auditor: Error injected mid-AudioAccessor destroys accessor (0 leaks) & keeps UI balance 0", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Error Scan")
  local sr = 48000
  local samples = gen_clean_sine(sr, 2.0, 0.25, 440.0)
  local it = mock.add_item_to_track(r, tr, { samplerate = sr, channels = 2, samples = samples })
  mock.select_items(r, { it })
  r._inject_error_on_accessor_call = 2

  mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_true(r._accessors_created >= 1, "accessor was created before failure")
  assert_eq(r._accessors_created, r._accessors_destroyed, "DestroyAudioAccessor called despite mid-scan error")
  assert_eq(mock.active_accessor_count(r), 0, "0 audio accessors leaked on error")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balance == 0")
  assert_eq(r._undo_begin_count, r._undo_end_count, "undo block balance == 0")
end)

run_test("QC Auditor: AudioAccessorValidateState invalidation aborts cleanly with 0 accessor leaks", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Invalidated Take")
  local sr = 48000
  local samples = gen_clean_sine(sr, 2.0, 0.25, 440.0)
  local it = mock.add_item_to_track(r, tr, { samplerate = sr, channels = 2, samples = samples })
  mock.select_items(r, { it })
  r._accessor_state_change_on_call = 1

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "invalidated state handled gracefully without crash")
  assert_eq(r._accessors_created, r._accessors_destroyed, "accessor destroyed on state invalidation")
  assert_eq(mock.active_accessor_count(r), 0, "0 accessors leaked")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh balance == 0")
  assert_eq(r._undo_begin_count, r._undo_end_count, "undo block balance == 0")
end)

run_test("QC Auditor: Error injected mid-mutation still balances PreventUIRefresh==0 & Undo_EndBlock2", function()
  local r = mock.new()
  local tr = mock.add_track(r, "Mutation Error")
  local sr = 48000
  local samples = gen_clean_sine(sr, 1.0, 0.25, 440.0)
  local it = mock.add_item_to_track(r, tr, { samplerate = sr, channels = 2, samples = samples })
  mock.select_items(r, { it })
  r._inject_error_on_set_track_color = true

  mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(r._ui_refresh, 0, "PreventUIRefresh MUST be 0 even when SetTrackColor errors")
  assert_eq(r._undo_begin_count, r._undo_end_count, "Undo_BeginBlock2 == Undo_EndBlock2 even on error")
  assert_eq(r._undo_depth, 0, "undo depth == 0")
  assert_eq(mock.active_accessor_count(r), 0, "0 accessors leaked")
end)

run_test("QC Auditor: Optional deep mode delegates to sgm-luthier audit asynchronously (-1)", function()
  local tmp_res = make_temp_dir("sgm_deep_qc")
  local r = mock.new({ os = "Other", resource_path = tmp_res, start_time = 300.0 })
  r._existing_files["/usr/local/bin/sgm-luthier"] = true
  r.SetExtState("SGM_Luthier", "deep_qc_enabled", "1", true)

  local tr = mock.add_track(r, "Deep Mix")
  local it = mock.add_item_to_track(r, tr, {
    samplerate = 48000,
    channels = 2,
    length = 2.0,
    position = 2.0,
    filename = "/tmp/deep_mix.wav",
  })
  mock.select_items(r, { it })

  r._on_exec = function(cmd, timeout)
    assert_eq(timeout, -1, "deep mode ExecProcess MUST use -1")
    assert_true(cmd:find("audit", 1, true) ~= nil, "delegates to sgm-luthier audit")
    local job_dir = cmd:match('%-%-job%-dir "([^"]+)"')
    assert_true(job_dir ~= nil, "job-dir passed to CLI")
    local receipt_path = job_dir .. "/receipt.json"
    write_file(receipt_path, '{"schema_version":"1.0.0","lufs_i":-14.0,"lufs_s_max":-13.1,'
      .. '"true_peak_dbtp":-1.2,"sample_peak_dbfs":-1.4,"dc_offset":0.0001,'
      .. '"noise_floor_p10_db":-68.5,"float_overs_count":0,'
      .. '"hard_clip_events":[{"time_sec":0.75,"duration_ms":0.25,"channel":0}],'
      .. '"acceptable":false,"rejection_reasons":["Hard clipping detected: 1 flat-top burst(s) >= 0.999 FS"]}')
    write_file(job_dir .. "/status.json", '{"job_id":"deep_1","state":"done","progress_pct":100,'
      .. '"stage":"done","pid":1234,"heartbeat_ts":301.0,'
      .. '"outputs":{"receipt_json":"' .. receipt_path .. '"},"error":null}')
    return "0"
  end

  local err = mock.run_script(r, "Quality Control/SGM_Audio_QC_Auditor.lua")
  assert_eq(err, nil, "deep mode completed cleanly")
  assert_eq(#r._exec_calls, 1, "invoked sgm-luthier audit once")
  assert_eq(r._undo_begin_count, 1, "1 atomic undo block applied")
  assert_eq(r._undo_end_count, 1, "1 atomic undo block closed")
  assert_eq(r._ui_refresh, 0, "UI refresh balanced")
  assert_eq(#r._markers, 1, "clip marker dropped from deep audit receipt")
  assert_near(r._markers[1].pos, 2.75, 0.005, "clip marker at item.position + 0.75s")
  local retval, raw_json = r.GetProjExtState(0, "SGM_Luthier", "audit_receipt_" .. it.guid)
  assert_eq(retval, 1, "deep AuditReceipt persisted to ProjExtState")
  assert_true(raw_json:find('"lufs_i":-14', 1, true) ~= nil, "deep receipt metrics preserved")
end)

io.write(string.format("\nSummary: %d passed, %d failed\n", passed, failed))
if failed > 0 then
  for _, f in ipairs(failures) do
    io.write(string.format("  FAILURE: %s -> %s\n", f.name, f.err))
  end
  os.exit(1)
end
os.exit(0)
