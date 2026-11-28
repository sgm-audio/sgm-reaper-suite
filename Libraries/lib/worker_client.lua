-- @noindex
-- @license MIT (c) 2026 Scott Mills / SGM Studios
-- Non-blocking local CLI & remote HTTPS worker client for SGM Spectral Luthier (REAPER >= 7.0 / Lua 5.4).
-- Zero blocking ExecProcess calls (always timeout -1), macOS Finder PATH probing,
-- Windows hidden-window launcher (zero cmd.exe flash), stale-heartbeat detection (>15s),
-- cancel.flag cleanup in reaper.atexit(), and secret-safe curl -K Bearer auth.

local M = {}

local DEFAULT_STALE_HEARTBEAT_SEC = 15.0
local DEFAULT_REMOTE_POLL_INTERVAL_SEC = 0.5

local function read_text_file(path)
  local fh = io.open(path, "r")
  if not fh then
    return nil
  end
  local data = fh:read("*a")
  fh:close()
  return data
end

local function write_text_file(path, content)
  local fh, err = io.open(path, "w")
  if not fh then
    return false, err
  end
  fh:write(content)
  fh:close()
  return true
end

local function shell_quote_posix(arg)
  return '"' .. tostring(arg):gsub('\\', '\\\\'):gsub('"', '\\"') .. '"'
end

local function vbs_escape(str)
  return tostring(str):gsub('"', '""')
end

local function generate_job_id(op)
  local t = math.floor((reaper.time_precise() or os.time()) * 1000)
  local r = math.random(1000, 9999)
  return string.format("%s-%d-%d", tostring(op or "job"), t, r)
end

function M.bind(core)
  local client = {}

  function client.detect_os()
    local os_str = tostring(reaper.GetOS() or "")
    if os_str:match("^Win") then
      return "windows"
    elseif os_str:match("^OSX") or os_str:match("^macOS") then
      return "macos"
    end
    return "linux"
  end

  function client.resolve_cli_binary(binary_name)
    local bin = binary_name or "sgm-luthier"
    local configured = core.get_config("cli_path", "")
    if configured ~= "" then
      local norm_cfg = core.normalize_path(configured)
      if reaper.file_exists(norm_cfg) then
        return norm_cfg
      end
    end

    local os_kind = client.detect_os()
    local home = core.normalize_path(os.getenv("HOME") or os.getenv("USERPROFILE") or "")
    local candidates = {}

    if os_kind == "macos" then
      -- macOS Finder launches REAPER with minimal PATH; probe Homebrew and user bins explicitly.
      candidates = {
        "/opt/homebrew/bin/" .. bin,
        "/usr/local/bin/" .. bin,
      }
      if home ~= "" then
        candidates[#candidates + 1] = home .. "/.local/bin/" .. bin
        candidates[#candidates + 1] = home .. "/.venvs/sgm-reaper-suite/bin/" .. bin
      end
    elseif os_kind == "windows" then
      local exe = bin:match("%.exe$") and bin or (bin .. ".exe")
      local local_app = core.normalize_path(os.getenv("LOCALAPPDATA") or "")
      if local_app ~= "" then
        candidates[#candidates + 1] = local_app .. "/sgm-luthier/bin/" .. exe
      end
      if home ~= "" then
        candidates[#candidates + 1] = home .. "/.local/bin/" .. exe
        candidates[#candidates + 1] = home .. "/.venvs/sgm-reaper-suite/Scripts/" .. exe
      end
      for i = 1, #candidates do
        if reaper.file_exists(candidates[i]) then
          return candidates[i]
        end
      end
      return exe
    else
      if home ~= "" then
        candidates[#candidates + 1] = home .. "/.local/bin/" .. bin
        candidates[#candidates + 1] = home .. "/.venvs/sgm-reaper-suite/bin/" .. bin
      end
      candidates[#candidates + 1] = "/usr/local/bin/" .. bin
      candidates[#candidates + 1] = "/usr/bin/" .. bin
    end

    for i = 1, #candidates do
      if reaper.file_exists(candidates[i]) then
        return candidates[i]
      end
    end
    return bin
  end

  function client.resolve_curl_binary()
    local os_kind = client.detect_os()
    if os_kind == "windows" then
      return "curl.exe"
    elseif os_kind == "macos" then
      if reaper.file_exists("/usr/bin/curl") then
        return "/usr/bin/curl"
      end
      if reaper.file_exists("/opt/homebrew/opt/curl/bin/curl") then
        return "/opt/homebrew/opt/curl/bin/curl"
      end
      return "curl"
    end
    if reaper.file_exists("/usr/bin/curl") then
      return "/usr/bin/curl"
    end
    return "curl"
  end

  function client.build_windows_hidden_launcher(job_dir, raw_cmd, script_name)
    local vbs_path = core.join_path(job_dir, script_name or "launch.vbs")
    local vbs_body = table.concat({
      'Set sh = CreateObject("WScript.Shell")',
      'sh.Run "' .. vbs_escape(raw_cmd) .. '", 0, False',
    }, "\r\n") .. "\r\n"
    local ok, err = write_text_file(vbs_path, vbs_body)
    if not ok then
      return nil, "Failed to write Windows hidden launcher: " .. tostring(err)
    end
    return 'wscript.exe //B //NoLogo "' .. vbs_path .. '"', vbs_path
  end

  function client.launch_async(job_dir, raw_cmd, script_name)
    local cmd_to_run = raw_cmd
    if client.detect_os() == "windows" then
      local win_cmd, err = client.build_windows_hidden_launcher(job_dir, raw_cmd, script_name)
      if not win_cmd then
        return false, err
      end
      cmd_to_run = win_cmd
    end
    -- Non-blocking asynchronous launch (timeout MUST be -1; never block REAPER main thread).
    reaper.ExecProcess(cmd_to_run, -1)
    return true, cmd_to_run
  end

  function client.write_cancel_flag(job_dir, reason)
    local flag_path = core.join_path(job_dir, "cancel.flag")
    local payload = string.format("cancelled_at=%.3f reason=%s\n", reaper.time_precise() or 0.0, tostring(reason or ""))
    return write_text_file(flag_path, payload)
  end

  local function read_receipt_if_present(job_dir, status)
    local receipt_path = nil
    if status and type(status.outputs) == "table" and type(status.outputs.receipt_json) == "string" then
      receipt_path = status.outputs.receipt_json
    end
    if not receipt_path or not reaper.file_exists(receipt_path) then
      receipt_path = core.join_path(job_dir, "receipt.json")
    end
    local raw = read_text_file(receipt_path)
    if not raw then
      return nil
    end
    local decoded = core.json.decode(raw)
    return decoded
  end

  function client.submit_local_job(opts)
    assert(type(opts) == "table", "opts table required")
    local op = opts.op or "audit"
    assert(op == "audit" or op == "split" or op == "master", "invalid op: " .. tostring(op))
    assert(type(opts.input_wav) == "string" and opts.input_wav ~= "", "input_wav required")

    local job_id = opts.job_id or generate_job_id(op)
    local job_dir = core.normalize_path(opts.job_dir or core.join_path(core.get_jobs_dir(), job_id))
    core.ensure_dir(job_dir)

    local request_payload = {
      job_id = job_id,
      op = op,
      input_wav = core.normalize_path(opts.input_wav),
      output_dir = job_dir,
      profile = opts.profile or core.json.null,
      sample_rate = math.floor(opts.sample_rate or 48000),
      channels = math.floor(opts.channels or 2),
      slice_start_sec = opts.slice_start_sec or 0.0,
      slice_len_sec = opts.slice_len_sec or core.json.null,
      true_peak_ceiling_dbtp = opts.true_peak_ceiling_dbtp or -1.0,
      target_lufs = opts.target_lufs or -14.0,
    }

    local req_json, req_err = core.json.encode(request_payload)
    if not req_json then
      error("Failed to encode JobRequest: " .. tostring(req_err))
    end
    local req_path = core.join_path(job_dir, "request.json")
    local ok_req, w_err = write_text_file(req_path, req_json)
    if not ok_req then
      error("Failed to write request.json: " .. tostring(w_err))
    end

    local cli_bin = client.resolve_cli_binary("sgm-luthier")
    local parts = {
      shell_quote_posix(cli_bin),
      op,
      "--job-dir", shell_quote_posix(job_dir),
      "--job-request", shell_quote_posix(req_path),
      "--log-dir", shell_quote_posix(core.get_logs_dir()),
    }
    if op == "master" and opts.profile then
      parts[#parts + 1] = "--profile"
      parts[#parts + 1] = shell_quote_posix(opts.profile)
    end
    local raw_cmd = table.concat(parts, " ")
    local ok_launch, launch_err = client.launch_async(job_dir, raw_cmd)
    if not ok_launch then
      error("Failed to launch local worker: " .. tostring(launch_err))
    end

    local stale_timeout = opts.stale_timeout_sec
      or core.get_number_config("stale_heartbeat_sec", DEFAULT_STALE_HEARTBEAT_SEC)
    local status_path = core.join_path(job_dir, "status.json")
    local start_ts = reaper.time_precise() or 0.0

    local handle = {
      job_id = job_id,
      job_dir = job_dir,
      active = true,
      cancelled = false,
      last_heartbeat_ts = nil,
      last_heartbeat_seen_at = start_ts,
    }

    function handle.cancel(reason)
      if not handle.active then
        return
      end
      handle.cancelled = true
      handle.active = false
      client.write_cancel_flag(job_dir, reason or "user_cancel")
    end

    reaper.atexit(function()
      if handle.active then
        handle.active = false
        client.write_cancel_flag(job_dir, "script_atexit")
      end
    end)

    local function poll()
      if not handle.active then
        return
      end
      local now = reaper.time_precise() or start_ts
      local raw = read_text_file(status_path)
      if raw and #raw > 0 then
        local status = core.json.decode(raw)
        if type(status) == "table" then
          if type(status.heartbeat_ts) == "number" and status.heartbeat_ts ~= handle.last_heartbeat_ts then
            handle.last_heartbeat_ts = status.heartbeat_ts
            handle.last_heartbeat_seen_at = now
          end
          if opts.on_progress then
            pcall(opts.on_progress, status)
          end
          if status.state == "done" then
            handle.active = false
            local receipt = read_receipt_if_present(job_dir, status)
            if opts.on_complete then
              opts.on_complete(status, receipt)
            end
            return
          elseif status.state == "failed" then
            handle.active = false
            local err_msg = core.redact_secrets(tostring(status.error or "Worker job failed"))
            if opts.on_error then
              opts.on_error(err_msg, status)
            end
            return
          elseif status.state == "cancelled" then
            handle.active = false
            if opts.on_cancel then
              opts.on_cancel(status)
            elseif opts.on_error then
              opts.on_error("Worker job cancelled", status)
            end
            return
          end
        end
      end

      if (now - handle.last_heartbeat_seen_at) > stale_timeout then
        handle.active = false
        client.write_cancel_flag(job_dir, "stale_heartbeat_timeout")
        local msg = string.format("Worker heartbeat stale (>%.1fs)", stale_timeout)
        core.log("ERROR", msg)
        if opts.on_error then
          opts.on_error(msg)
        end
        return
      end

      reaper.defer(poll)
    end

    reaper.defer(poll)
    return handle
  end

  local function validate_remote_url(url, allow_http_localhost)
    if type(url) ~= "string" or url == "" then
      return nil, "Remote worker URL is not configured (ExtState SGM_Luthier/remote_url)"
    end
    local clean = url:gsub("/+$", "")
    if clean:match("^https://") then
      return clean, nil
    end
    if allow_http_localhost and (clean:match("^http://127%.0%.0%.1[:/]") or clean:match("^http://localhost[:/]")
        or clean == "http://127.0.0.1" or clean == "http://localhost") then
      return clean, nil
    end
    return nil, "Remote worker URL must use HTTPS (got: " .. core.redact_secrets(clean) .. ")"
  end

  local function shell_quote_single(arg)
    return "'" .. tostring(arg):gsub("'", "'\\''") .. "'"
  end

  local STEM_ORDER = { "drums", "bass", "vocals", "other" }

  local function extract_safe_filename(path_or_name)
    if type(path_or_name) ~= "string" or path_or_name == "" then
      return nil
    end
    local norm = path_or_name:gsub("\\", "/")
    if norm:find("..", 1, true) or norm:find("[%z\r\n]") then
      return nil
    end
    local name = norm:match("([^/]+)$")
    if not name or name == "" or name == "." or name:sub(1, 1) == "." then
      return nil
    end
    return name
  end

  local function collect_remote_artifacts(job_op, status)
    local queue = {}
    local seen = {}
    local has_wav = false

    local function add_name(raw_name)
      local name = extract_safe_filename(raw_name)
      if not name or seen[name] then
        return
      end
      seen[name] = true
      queue[#queue + 1] = name
      if name:lower():match("%.wav$") then
        has_wav = true
      end
    end

    -- Always download receipt.json first so any extra artifact names inside it can be discovered
    add_name("receipt.json")

    local outputs = type(status) == "table" and type(status.outputs) == "table" and status.outputs or nil
    if outputs then
      if type(outputs.files) == "table" then
        for i = 1, #outputs.files do
          add_name(outputs.files[i])
        end
      end
      if type(outputs.output_wav) == "string" then
        add_name(outputs.output_wav)
      end
      if type(outputs.stems) == "table" then
        for i = 1, #STEM_ORDER do
          add_name(outputs.stems[STEM_ORDER[i]])
        end
        local extra_keys = {}
        for k in pairs(outputs.stems) do
          if k ~= "drums" and k ~= "bass" and k ~= "vocals" and k ~= "other" then
            extra_keys[#extra_keys + 1] = tostring(k)
          end
        end
        table.sort(extra_keys)
        for i = 1, #extra_keys do
          add_name(outputs.stems[extra_keys[i]])
        end
      end
    end

    if not has_wav then
      if job_op == "master" then
        add_name("master.wav")
      elseif job_op == "split" then
        for i = 1, #STEM_ORDER do
          add_name("stem_" .. STEM_ORDER[i] .. ".wav")
        end
      end
    end

    return queue, seen
  end

  local function map_local_artifact(raw_path, downloaded_files)
    local name = extract_safe_filename(raw_path)
    if name and downloaded_files[name] then
      return downloaded_files[name]
    end
    return nil
  end

  local function rewrite_status_paths(job_op, status, downloaded_files)
    if type(status) ~= "table" then
      return false
    end
    local changed = false
    if type(status.outputs) ~= "table" then
      status.outputs = {}
    end
    local out = status.outputs
    if downloaded_files["receipt.json"] and out.receipt_json ~= downloaded_files["receipt.json"] then
      out.receipt_json = downloaded_files["receipt.json"]
      changed = true
    end
    if type(out.output_wav) == "string" then
      local mapped = map_local_artifact(out.output_wav, downloaded_files)
      if mapped and mapped ~= out.output_wav then
        out.output_wav = mapped
        changed = true
      end
    elseif job_op == "master" and downloaded_files["master.wav"] then
      out.output_wav = downloaded_files["master.wav"]
      changed = true
    end
    if type(out.stems) == "table" then
      for k, v in pairs(out.stems) do
        local mapped = map_local_artifact(v, downloaded_files)
        if mapped and mapped ~= v then
          out.stems[k] = mapped
          changed = true
        end
      end
    elseif job_op == "split" then
      local stems_map = {}
      local any_stem = false
      for i = 1, #STEM_ORDER do
        local key = STEM_ORDER[i]
        local fname = "stem_" .. key .. ".wav"
        if downloaded_files[fname] then
          stems_map[key] = downloaded_files[fname]
          any_stem = true
        end
      end
      if any_stem then
        out.stems = stems_map
        changed = true
      end
    end
    return changed
  end

  local function rewrite_receipt_paths(job_op, receipt, downloaded_files)
    if type(receipt) ~= "table" then
      return false
    end
    local changed = false
    if type(receipt.output_wav) == "string" then
      local mapped = map_local_artifact(receipt.output_wav, downloaded_files)
      if mapped and mapped ~= receipt.output_wav then
        receipt.output_wav = mapped
        changed = true
      end
    elseif job_op == "master" and downloaded_files["master.wav"] then
      receipt.output_wav = downloaded_files["master.wav"]
      changed = true
    end
    if type(receipt.stems) == "table" then
      for k, v in pairs(receipt.stems) do
        local mapped = map_local_artifact(v, downloaded_files)
        if mapped and mapped ~= v then
          receipt.stems[k] = mapped
          changed = true
        end
      end
    end
    return changed
  end

  local function persist_rewritten_json(file_path, raw_json, rewrite_fn)
    if type(raw_json) ~= "string" or raw_json == "" then
      return
    end
    -- Decode with json.null preserved so re-encoding never drops nullable contract fields
    local copy = core.json.decode(raw_json, 1, core.json.null)
    if type(copy) == "table" and rewrite_fn(copy) then
      local encoded = core.json.encode(copy)
      if encoded then
        write_text_file(file_path, encoded)
      end
    end
  end

  local function build_curl_shell_cmd(curl_bin, args_list, done_sentinel, post_cleanup_path)
    local cmd = shell_quote_posix(curl_bin) .. " " .. table.concat(args_list, " ")
    if client.detect_os() == "windows" then
      -- PowerShell-free & cmd-free: write done sentinel via a two-step VBScript helper.
      return cmd, done_sentinel
    end
    local tail = ""
    if type(post_cleanup_path) == "string" and post_cleanup_path ~= "" then
      tail = " ; rm -f " .. shell_quote_posix(post_cleanup_path)
    end
    return "/bin/sh -c " .. shell_quote_single(cmd .. tail .. " ; touch " .. shell_quote_posix(done_sentinel))
  end

  local function launch_curl_async(job_dir, curl_bin, args_list, done_sentinel, vbs_name, post_cleanup_path)
    os.remove(done_sentinel)
    if client.detect_os() == "windows" then
      local curl_cmd = shell_quote_posix(curl_bin) .. " " .. table.concat(args_list, " ")
      local vbs_path = core.join_path(job_dir, vbs_name or "curl_step.vbs")
      local vbs_lines = {
        'Set sh = CreateObject("WScript.Shell")',
        'rc = sh.Run("' .. vbs_escape(curl_cmd) .. '", 0, True)',
        'Set fso = CreateObject("Scripting.FileSystemObject")',
      }
      if type(post_cleanup_path) == "string" and post_cleanup_path ~= "" then
        vbs_lines[#vbs_lines + 1] = 'If fso.FileExists("' .. vbs_escape(post_cleanup_path) .. '") Then'
        vbs_lines[#vbs_lines + 1] = '  fso.DeleteFile "' .. vbs_escape(post_cleanup_path) .. '", True'
        vbs_lines[#vbs_lines + 1] = "End If"
      end
      vbs_lines[#vbs_lines + 1] = 'Set f = fso.CreateTextFile("' .. vbs_escape(done_sentinel) .. '", True)'
      vbs_lines[#vbs_lines + 1] = "f.WriteLine CStr(rc)"
      vbs_lines[#vbs_lines + 1] = "f.Close"
      write_text_file(vbs_path, table.concat(vbs_lines, "\r\n") .. "\r\n")
      reaper.ExecProcess('wscript.exe //B //NoLogo "' .. vbs_path .. '"', -1)
      return true
    end
    local sh_cmd = build_curl_shell_cmd(curl_bin, args_list, done_sentinel, post_cleanup_path)
    reaper.ExecProcess(sh_cmd, -1)
    return true
  end

  function client.submit_remote_job(opts)
    assert(type(opts) == "table", "opts table required")
    local op = opts.op or "audit"
    assert(op == "audit" or op == "split" or op == "master", "invalid op: " .. tostring(op))
    assert(type(opts.input_wav) == "string" and opts.input_wav ~= "", "input_wav required")

    local base_url, url_err = validate_remote_url(
      opts.remote_url or core.get_config("remote_url", ""),
      opts.allow_http_localhost == true
    )
    if not base_url then
      error(url_err)
    end

    -- Read Bearer token from ExtState; NEVER pass on command line or write to console/logs.
    local token = opts.api_token or core.get_config("api_token", "")
    if type(token) ~= "string" or token == "" then
      error("Remote API Bearer token not configured (ExtState SGM_Luthier/api_token)")
    end

    local local_id = opts.job_id or generate_job_id("remote-" .. op)
    local job_dir = core.normalize_path(opts.job_dir or core.join_path(core.get_jobs_dir(), local_id))
    core.ensure_dir(job_dir)

    local auth_cfg = core.join_path(job_dir, ".curl_auth.cfg")
    local sanitized_token = token:gsub('["\r\n]', "")
    local ok_cfg, cfg_err = write_text_file(auth_cfg, 'header = "Authorization: Bearer ' .. sanitized_token .. '"\n')
    if not ok_cfg then
      error("Failed to create curl auth config: " .. tostring(cfg_err))
    end

    local curl_bin = client.resolve_curl_binary()
    local submit_resp = core.join_path(job_dir, "submit_resp.json")
    local submit_done = core.join_path(job_dir, "submit.done")
    local status_file = core.join_path(job_dir, "status.json")
    local poll_done = core.join_path(job_dir, "poll.done")
    local receipt_file = core.join_path(job_dir, "receipt.json")
    local dl_done = core.join_path(job_dir, "download.done")

    local stale_timeout = opts.stale_timeout_sec
      or core.get_number_config("stale_heartbeat_sec", DEFAULT_STALE_HEARTBEAT_SEC)
    local poll_interval = opts.poll_interval_sec or DEFAULT_REMOTE_POLL_INTERVAL_SEC
    local start_ts = reaper.time_precise() or 0.0

    local handle = {
      job_id = local_id,
      remote_job_id = nil,
      job_dir = job_dir,
      active = true,
      delete_pending = false,
      phase = "submitting",
      last_heartbeat_ts = nil,
      last_heartbeat_seen_at = start_ts,
      next_poll_at = start_ts,
      poll_in_flight = false,
      final_status = nil,
      final_status_raw = nil,
      download_queue = {},
      download_seen = {},
      download_index = 1,
      downloaded_files = {},
      download_started_at = start_ts,
    }

    local function cleanup_auth()
      os.remove(auth_cfg)
    end

    function handle.cancel(reason)
      if not handle.active then
        if not handle.delete_pending then
          cleanup_auth()
        end
        return
      end
      handle.active = false
      client.write_cancel_flag(job_dir, reason or "remote_cancel")
      if handle.remote_job_id then
        handle.delete_pending = true
        local del_done = core.join_path(job_dir, "delete.done")
        local cancel_ts = reaper.time_precise() or start_ts
        -- Pass auth_cfg as post_cleanup_path so OS shell/VBS removes it strictly after curl exits
        -- (even if REAPER terminates immediately on atexit), and also poll delete.done via defer().
        launch_curl_async(job_dir, curl_bin, {
          "-sS",
          "-K", shell_quote_posix(auth_cfg),
          "-X", "DELETE",
          shell_quote_posix(base_url .. "/jobs/" .. handle.remote_job_id),
        }, del_done, "curl_delete.vbs", auth_cfg)

        local function wait_delete_cleanup()
          if not handle.delete_pending then
            return
          end
          local now = reaper.time_precise() or cancel_ts
          if reaper.file_exists(del_done) or (now - cancel_ts) > stale_timeout then
            handle.delete_pending = false
            cleanup_auth()
            return
          end
          reaper.defer(wait_delete_cleanup)
        end
        reaper.defer(wait_delete_cleanup)
      else
        cleanup_auth()
      end
    end

    reaper.atexit(function()
      if handle.active then
        handle.cancel("script_atexit")
      elseif not handle.delete_pending then
        cleanup_auth()
      end
    end)

    -- Launch initial POST /jobs/<op>
    local submit_args = {
      "-sS",
      "-K", shell_quote_posix(auth_cfg),
      "-X", "POST",
      "-F", shell_quote_posix("file=@" .. core.normalize_path(opts.input_wav)),
      "-F", shell_quote_posix("slice_start_sec=" .. tostring(opts.slice_start_sec or 0.0)),
    }
    if opts.slice_len_sec ~= nil then
      submit_args[#submit_args + 1] = "-F"
      submit_args[#submit_args + 1] = shell_quote_posix("slice_len_sec=" .. tostring(opts.slice_len_sec))
    end
    if op == "master" then
      if opts.profile then
        submit_args[#submit_args + 1] = "-F"
        submit_args[#submit_args + 1] = shell_quote_posix("profile=" .. tostring(opts.profile))
      end
      if opts.target_lufs ~= nil then
        submit_args[#submit_args + 1] = "-F"
        submit_args[#submit_args + 1] = shell_quote_posix("target_lufs=" .. tostring(opts.target_lufs))
      end
      if opts.true_peak_ceiling_dbtp ~= nil then
        submit_args[#submit_args + 1] = "-F"
        submit_args[#submit_args + 1] = shell_quote_posix(
          "true_peak_ceiling_dbtp=" .. tostring(opts.true_peak_ceiling_dbtp)
        )
      end
      if opts.export_stems ~= nil then
        submit_args[#submit_args + 1] = "-F"
        submit_args[#submit_args + 1] = shell_quote_posix(
          "export_stems=" .. (opts.export_stems and "true" or "false")
        )
      end
    end
    if (op == "split" or op == "master") and opts.separator then
      submit_args[#submit_args + 1] = "-F"
      submit_args[#submit_args + 1] = shell_quote_posix("separator=" .. tostring(opts.separator))
    end
    if (op == "split" or op == "master") and opts.demucs_model then
      submit_args[#submit_args + 1] = "-F"
      submit_args[#submit_args + 1] = shell_quote_posix("demucs_model=" .. tostring(opts.demucs_model))
    end
    submit_args[#submit_args + 1] = "-o"
    submit_args[#submit_args + 1] = shell_quote_posix(submit_resp)
    submit_args[#submit_args + 1] = shell_quote_posix(base_url .. "/jobs/" .. op)

    core.log("INFO", "Submitting remote " .. op .. " job to " .. base_url)
    launch_curl_async(job_dir, curl_bin, submit_args, submit_done, "curl_submit.vbs")

    local function fail_remote(msg, status)
      handle.active = false
      cleanup_auth()
      local safe = core.redact_secrets(tostring(msg))
      core.log("ERROR", safe)
      if opts.on_error then
        opts.on_error(safe, status)
      end
    end

    local function start_artifact_download(cur_now)
      local artifact_name = handle.download_queue[handle.download_index]
      local dest_path = core.join_path(job_dir, artifact_name)
      os.remove(dest_path)
      handle.download_started_at = cur_now
      launch_curl_async(job_dir, curl_bin, {
        "-fsS",
        "-K", shell_quote_posix(auth_cfg),
        "-o", shell_quote_posix(dest_path),
        shell_quote_posix(base_url .. "/jobs/" .. handle.remote_job_id .. "/files/" .. artifact_name),
      }, dl_done, "curl_download.vbs")
    end

    local function enqueue_receipt_artifacts(raw_receipt)
      local parsed = raw_receipt and core.json.decode(raw_receipt) or nil
      if type(parsed) ~= "table" then
        return
      end
      local function maybe_add(raw_path)
        local name = extract_safe_filename(raw_path)
        if name and not handle.download_seen[name] then
          handle.download_seen[name] = true
          handle.download_queue[#handle.download_queue + 1] = name
        end
      end
      if type(parsed.output_wav) == "string" then
        maybe_add(parsed.output_wav)
      end
      if type(parsed.stems) == "table" then
        for i = 1, #STEM_ORDER do
          maybe_add(parsed.stems[STEM_ORDER[i]])
        end
        for k, v in pairs(parsed.stems) do
          if k ~= "drums" and k ~= "bass" and k ~= "vocals" and k ~= "other" then
            maybe_add(v)
          end
        end
      end
    end

    local function step_remote()
      if not handle.active then
        return
      end
      local now = reaper.time_precise() or start_ts

      if handle.phase == "submitting" then
        if reaper.file_exists(submit_done) then
          local raw = read_text_file(submit_resp)
          local parsed = raw and core.json.decode(raw) or nil
          if type(parsed) ~= "table" or type(parsed.job_id) ~= "string" then
            fail_remote("Remote submit failed or returned invalid JSON")
            return
          end
          handle.remote_job_id = parsed.job_id
          handle.job_id = parsed.job_id
          if type(parsed.heartbeat_ts) == "number" then
            handle.last_heartbeat_ts = parsed.heartbeat_ts
          end
          handle.last_heartbeat_seen_at = now
          handle.phase = "polling"
          handle.next_poll_at = now
        elseif (now - handle.last_heartbeat_seen_at) > stale_timeout then
          fail_remote(string.format("Remote submit timed out (>%.1fs)", stale_timeout))
          return
        end
      elseif handle.phase == "polling" then
        if handle.poll_in_flight then
          if reaper.file_exists(poll_done) then
            handle.poll_in_flight = false
            handle.next_poll_at = now + poll_interval
            local raw = read_text_file(status_file)
            local status = raw and core.json.decode(raw) or nil
            if type(status) == "table" then
              if type(status.heartbeat_ts) == "number" and status.heartbeat_ts ~= handle.last_heartbeat_ts then
                handle.last_heartbeat_ts = status.heartbeat_ts
                handle.last_heartbeat_seen_at = now
              end
              if opts.on_progress then
                pcall(opts.on_progress, status)
              end
              if status.state == "done" then
                handle.final_status = status
                handle.final_status_raw = raw
                handle.download_queue, handle.download_seen = collect_remote_artifacts(op, status)
                handle.download_index = 1
                handle.downloaded_files = {}
                handle.phase = "downloading"
                start_artifact_download(now)
                reaper.defer(step_remote)
                return
              elseif status.state == "failed" then
                fail_remote(status.error or "Remote worker failed", status)
                return
              elseif status.state == "cancelled" then
                handle.active = false
                cleanup_auth()
                if opts.on_cancel then
                  opts.on_cancel(status)
                elseif opts.on_error then
                  opts.on_error("Remote worker job cancelled", status)
                end
                return
              end
            end
          end
        elseif now >= handle.next_poll_at then
          handle.poll_in_flight = true
          launch_curl_async(job_dir, curl_bin, {
            "-sS",
            "-K", shell_quote_posix(auth_cfg),
            "-o", shell_quote_posix(status_file),
            shell_quote_posix(base_url .. "/jobs/" .. handle.remote_job_id),
          }, poll_done, "curl_poll.vbs")
        end

        if (now - handle.last_heartbeat_seen_at) > stale_timeout then
          fail_remote(string.format("Remote worker heartbeat stale (>%.1fs)", stale_timeout))
          return
        end
      elseif handle.phase == "downloading" then
        if reaper.file_exists(dl_done) then
          local artifact_name = handle.download_queue[handle.download_index]
          local dest_path = core.normalize_path(core.join_path(job_dir, artifact_name))
          if reaper.file_exists(dest_path) then
            handle.downloaded_files[artifact_name] = dest_path
            if artifact_name == "receipt.json" then
              enqueue_receipt_artifacts(read_text_file(dest_path))
            end
          elseif artifact_name:lower():match("%.wav$") then
            fail_remote("Failed to download remote audio artifact: " .. artifact_name, handle.final_status)
            return
          end

          handle.download_index = handle.download_index + 1
          if handle.download_index <= #handle.download_queue then
            start_artifact_download(now)
            reaper.defer(step_remote)
            return
          end

          handle.active = false
          cleanup_auth()
          local raw_receipt = read_text_file(receipt_file)
          local receipt = raw_receipt and core.json.decode(raw_receipt) or nil

          local status_changed = rewrite_status_paths(op, handle.final_status, handle.downloaded_files)
          local receipt_changed = rewrite_receipt_paths(op, receipt, handle.downloaded_files)
          if status_changed then
            persist_rewritten_json(status_file, handle.final_status_raw, function(st_copy)
              return rewrite_status_paths(op, st_copy, handle.downloaded_files)
            end)
          end
          if receipt_changed then
            persist_rewritten_json(receipt_file, raw_receipt, function(rec_copy)
              return rewrite_receipt_paths(op, rec_copy, handle.downloaded_files)
            end)
          end

          if opts.on_complete then
            opts.on_complete(handle.final_status, receipt)
          end
          return
        elseif (now - handle.download_started_at) > stale_timeout then
          local artifact_name = handle.download_queue[handle.download_index] or "artifact"
          fail_remote("Remote artifact download timed out (" .. artifact_name .. ")")
          return
        end
      end

      reaper.defer(step_remote)
    end

    reaper.defer(step_remote)
    return handle
  end

  function client.submit_job(opts)
    local mode = (opts and opts.mode) or core.get_config("mode", "local")
    if mode == "remote" then
      return client.submit_remote_job(opts)
    end
    return client.submit_local_job(opts)
  end

  return client
end

return M
