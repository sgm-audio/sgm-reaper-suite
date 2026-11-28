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

  local function build_curl_shell_cmd(curl_bin, args_list, done_sentinel)
    local cmd = shell_quote_posix(curl_bin) .. " " .. table.concat(args_list, " ")
    if client.detect_os() == "windows" then
      -- PowerShell-free & cmd-free: write done sentinel via a two-step VBScript helper.
      return cmd, done_sentinel
    end
    return "/bin/sh -c " .. shell_quote_single(cmd .. " ; touch " .. shell_quote_posix(done_sentinel))
  end

  local function launch_curl_async(job_dir, curl_bin, args_list, done_sentinel, vbs_name)
    os.remove(done_sentinel)
    if client.detect_os() == "windows" then
      local curl_cmd = shell_quote_posix(curl_bin) .. " " .. table.concat(args_list, " ")
      local vbs_path = core.join_path(job_dir, vbs_name or "curl_step.vbs")
      local vbs_body = table.concat({
        'Set sh = CreateObject("WScript.Shell")',
        'rc = sh.Run("' .. vbs_escape(curl_cmd) .. '", 0, True)',
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        'Set f = fso.CreateTextFile("' .. vbs_escape(done_sentinel) .. '", True)',
        'f.WriteLine CStr(rc)',
        'f.Close',
      }, "\r\n") .. "\r\n"
      write_text_file(vbs_path, vbs_body)
      reaper.ExecProcess('wscript.exe //B //NoLogo "' .. vbs_path .. '"', -1)
      return true
    end
    local sh_cmd = build_curl_shell_cmd(curl_bin, args_list, done_sentinel)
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
      phase = "submitting",
      last_heartbeat_ts = nil,
      last_heartbeat_seen_at = start_ts,
      next_poll_at = start_ts,
      poll_in_flight = false,
      final_status = nil,
    }

    local function cleanup_auth()
      os.remove(auth_cfg)
    end

    function handle.cancel(reason)
      if not handle.active then
        cleanup_auth()
        return
      end
      handle.active = false
      client.write_cancel_flag(job_dir, reason or "remote_cancel")
      if handle.remote_job_id then
        local del_done = core.join_path(job_dir, "delete.done")
        launch_curl_async(job_dir, curl_bin, {
          "-sS",
          "-K", shell_quote_posix(auth_cfg),
          "-X", "DELETE",
          shell_quote_posix(base_url .. "/jobs/" .. handle.remote_job_id),
        }, del_done, "curl_delete.vbs")
      end
      cleanup_auth()
    end

    reaper.atexit(function()
      if handle.active then
        handle.cancel("script_atexit")
      else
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
      "-o", shell_quote_posix(submit_resp),
      shell_quote_posix(base_url .. "/jobs/" .. op),
    }
    if opts.slice_len_sec then
      table.insert(submit_args, #submit_args - 2, "-F")
      table.insert(submit_args, #submit_args - 2, shell_quote_posix("slice_len_sec=" .. tostring(opts.slice_len_sec)))
    end
    if op == "master" and opts.profile then
      table.insert(submit_args, #submit_args - 2, "-F")
      table.insert(submit_args, #submit_args - 2, shell_quote_posix("profile=" .. tostring(opts.profile)))
    end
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
                handle.phase = "downloading"
                launch_curl_async(job_dir, curl_bin, {
                  "-sS",
                  "-K", shell_quote_posix(auth_cfg),
                  "-o", shell_quote_posix(receipt_file),
                  shell_quote_posix(base_url .. "/jobs/" .. handle.remote_job_id .. "/files/receipt.json"),
                }, dl_done, "curl_download.vbs")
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
          handle.active = false
          cleanup_auth()
          local raw_receipt = read_text_file(receipt_file)
          local receipt = raw_receipt and core.json.decode(raw_receipt) or nil
          if opts.on_complete then
            opts.on_complete(handle.final_status, receipt)
          end
          return
        elseif (now - handle.last_heartbeat_seen_at) > stale_timeout then
          fail_remote("Remote receipt download timed out")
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
