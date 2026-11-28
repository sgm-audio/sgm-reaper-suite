-- @description SGM Spectral Luthier Settings & Diagnostics UI
-- @author Scott Mills / SGM Studios
-- @version 1.0.0
-- @changelog
--   - Initial release of dockable ReaImGui settings & diagnostics window with missing-ReaImGui fallback,
--     masked API key entry, non-blocking Local/Remote health check, and redacted Copy Diagnostics.
-- @about
--   # SGM Spectral Luthier Settings & Diagnostics
--   Dockable ReaImGui configuration and diagnostics panel for REAPER >= 7.0 (Lua 5.4).
--   - Gracefully falls back when ReaImGui is not installed, directing the user to the exact ReaPack
--     package name `ReaImGui`.
--   - Configures Local CLI vs Remote GPU API mode, CLI binary path, Remote GPU API URL, masked API key,
--     default mastering profile, default ceiling, and diagnostics logging.
--   - Includes non-blocking Test Connection / Health Check (ExecProcess timeout -1) and Copy Diagnostics
--     (REAPER version, OS, mode, and last 50 secret-redacted log lines).

local DEFAULT_PROFILE_LIST = {
  "Streaming_Clean",
  "Modern_Metal",
  "Cinematic_Pop",
}

local HEALTH_TIMEOUT_SEC = 10.0
local DIAGNOSTICS_MAX_LOG_LINES = 50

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
  error("SGM_Luthier_Settings: SGM_Luthier_Core.lua not found. Install via ReaPack.")
end

local Core = load_core()

local function read_text_file(path)
  local fh = io.open(path, "r")
  if not fh then return nil end
  local data = fh:read("*a")
  fh:close()
  return data
end

local function write_text_file(path, content)
  local fh, err = io.open(path, "w")
  if not fh then return false, err end
  fh:write(content)
  fh:close()
  return true
end

local function shell_quote_posix(arg)
  return '"' .. tostring(arg):gsub('\\', '\\\\'):gsub('"', '\\"') .. '"'
end

local function shell_quote_single(arg)
  return "'" .. tostring(arg):gsub("'", "'\\''") .. "'"
end

local function vbs_escape(str)
  return tostring(str):gsub('"', '""')
end

local function clamp(val, lo, hi)
  if val < lo then return lo end
  if val > hi then return hi end
  return val
end

local function collect_last_redacted_log_lines(max_lines, extra_secrets)
  local logs_dir = Core.get_logs_dir()
  local files = {
    Core.join_path(logs_dir, "sgm_luthier_lua.log"),
    Core.join_path(logs_dir, "sgm_luthier.log"),
  }
  local all_lines = {}
  for f = 1, #files do
    local raw = read_text_file(files[f])
    if raw and #raw > 0 then
      for line in (raw .. "\n"):gmatch("([^\r\n]*)\r?\n") do
        if line ~= "" then
          all_lines[#all_lines + 1] = Core.redact_secrets(line, extra_secrets)
        end
      end
    end
  end

  local total = #all_lines
  local start_idx = math.max(1, total - max_lines + 1)
  local tail = {}
  for i = start_idx, total do
    tail[#tail + 1] = all_lines[i]
  end
  return tail
end

local function build_diagnostics_report(state)
  local extra = {}
  if type(state.api_token) == "string" and #state.api_token >= 4 then
    extra[#extra + 1] = state.api_token
  end

  local reaper_ver = reaper.GetAppVersion and tostring(reaper.GetAppVersion()) or "unknown"
  local os_name = reaper.GetOS and tostring(reaper.GetOS()) or "unknown"
  local cli_resolved = Core.worker.resolve_cli_binary("sgm-luthier")
  local token_status = (type(state.api_token) == "string" and #state.api_token > 0)
    and "configured (masked)" or "not set"

  local header = {
    "=== SGM Spectral Luthier Diagnostics ===",
    "Core Version: " .. tostring(Core.VERSION),
    "REAPER Version: " .. reaper_ver,
    "OS: " .. os_name,
    "Execution Mode: " .. tostring(state.mode),
    "Resolved CLI Path: " .. Core.redact_secrets(cli_resolved, extra),
    "Remote GPU API URL: " .. Core.redact_secrets(state.remote_url ~= "" and state.remote_url or "(unset)", extra),
    "API Key Status: " .. token_status,
    "Default Profile: " .. tostring(state.default_profile),
    "Default Ceiling (dBTP): " .. string.format("%.2f", tonumber(state.default_ceiling) or -1.0),
    "Health Status: " .. Core.redact_secrets(state.health_status, extra),
    "--- Last " .. tostring(DIAGNOSTICS_MAX_LOG_LINES) .. " Redacted Log Lines ---",
  }

  local tail = collect_last_redacted_log_lines(DIAGNOSTICS_MAX_LOG_LINES, extra)
  if #tail == 0 then
    header[#header + 1] = "(no log lines recorded)"
  else
    for i = 1, #tail do
      header[#header + 1] = tail[i]
    end
  end

  return Core.redact_secrets(table.concat(header, "\n"), extra)
end

-- Non-blocking asynchronous Health Check (Local CLI or Remote GPU API)
local function launch_health_check(state)
  if state.health_in_flight then
    return
  end

  local health_dir = Core.ensure_dir(Core.join_path(Core.get_data_dir(), "health_check"))
  local out_file = Core.join_path(health_dir, "health_out.json")
  local done_file = Core.join_path(health_dir, "health.done")
  local auth_cfg = Core.join_path(health_dir, ".health_auth.cfg")

  os.remove(out_file)
  os.remove(done_file)
  os.remove(auth_cfg)

  local os_kind = Core.worker.detect_os()
  local started_at = reaper.time_precise() or 0.0

  local function launch_shell_with_done(cmd_str, vbs_name)
    if os_kind == "windows" then
      local vbs_path = Core.join_path(health_dir, vbs_name)
      local vbs_body = table.concat({
        'Set sh = CreateObject("WScript.Shell")',
        'rc = sh.Run("cmd.exe /C ' .. vbs_escape(cmd_str) .. '", 0, True)',
        'Set fso = CreateObject("Scripting.FileSystemObject")',
        'Set f = fso.CreateTextFile("' .. vbs_escape(done_file) .. '", True)',
        'f.WriteLine CStr(rc)',
        'f.Close',
      }, "\r\n") .. "\r\n"
      write_text_file(vbs_path, vbs_body)
      reaper.ExecProcess('wscript.exe //B //NoLogo "' .. vbs_path .. '"', -1)
    else
      local sh_cmd = "/bin/sh -c " .. shell_quote_single(cmd_str .. " ; touch " .. shell_quote_posix(done_file))
      reaper.ExecProcess(sh_cmd, -1)
    end
  end

  if state.mode == "remote" then
    local url = tostring(state.remote_url or ""):gsub("/+$", "")
    if url == "" then
      state.health_status = "ERROR: Remote GPU API URL is empty."
      return
    end
    if not url:match("^https://") and not url:match("^http://127%.0%.0%.1") and not url:match("^http://localhost") then
      state.health_status = "ERROR: Remote URL must use HTTPS."
      return
    end

    local curl_bin = Core.worker.resolve_curl_binary()
    local args = { "-sS" }
    -- Pass optional Bearer token exclusively via curl -K config file (never on command line)
    if type(state.api_token) == "string" and state.api_token ~= "" then
      local clean_tok = state.api_token:gsub('["\r\n]', "")
      write_text_file(auth_cfg, 'header = "Authorization: Bearer ' .. clean_tok .. '"\n')
      args[#args + 1] = "-K"
      args[#args + 1] = shell_quote_posix(auth_cfg)
    end
    args[#args + 1] = "-o"
    args[#args + 1] = shell_quote_posix(out_file)
    args[#args + 1] = shell_quote_posix(url .. "/health")

    local cmd = shell_quote_posix(curl_bin) .. " " .. table.concat(args, " ")
    launch_shell_with_done(cmd, "health_remote.vbs")
  else
    local cli_bin = Core.worker.resolve_cli_binary("sgm-luthier")
    local cmd = shell_quote_posix(cli_bin) .. " health --json > " .. shell_quote_posix(out_file)
    launch_shell_with_done(cmd, "health_local.vbs")
  end

  state.health_in_flight = true
  state.health_status = "Checking (" .. state.mode .. ")..."

  local function finish_health(msg)
    state.health_in_flight = false
    os.remove(auth_cfg)
    state.health_status = Core.redact_secrets(msg)
  end

  reaper.atexit(function()
    os.remove(auth_cfg)
  end)

  local function poll_health()
    if not state.health_in_flight then
      return
    end
    local now = reaper.time_precise() or started_at
    if reaper.file_exists(done_file) then
      local raw = read_text_file(out_file)
      local parsed = raw and Core.json.decode(raw) or nil
      if type(parsed) == "table" and (parsed.status == "ok" or parsed.status == "healthy") then
        local ver = tostring(parsed.version or "?")
        local dev = tostring(parsed.device or "cpu")
        if type(parsed.profiles) == "table" and #parsed.profiles > 0 then
          local encoded_profs = Core.json.encode(Core.json.array(parsed.profiles))
          if encoded_profs then
            Core.set_config("available_profiles", encoded_profs)
          end
          state.profiles = parsed.profiles
          local found_cur = false
          for i = 1, #state.profiles do
            if state.profiles[i] == state.default_profile then
              found_cur = true
              break
            end
          end
          if not found_cur then
            state.default_profile = state.profiles[1]
          end
        end
        finish_health(string.format("OK (%s) | v%s | device=%s", state.mode, ver, dev))
        Core.log("INFO", "Health check passed: " .. state.health_status)
      else
        finish_health("FAILED: Health endpoint/CLI returned invalid or empty JSON.")
        Core.log("WARN", "Health check failed in " .. state.mode .. " mode.")
      end
      return
    end

    if (now - started_at) > HEALTH_TIMEOUT_SEC then
      finish_health(string.format("TIMEOUT: Health check exceeded %.0fs.", HEALTH_TIMEOUT_SEC))
      Core.log("WARN", state.health_status)
      return
    end

    reaper.defer(poll_health)
  end

  reaper.defer(poll_health)
end

local function load_profile_choices()
  local seen = {}
  local out = {}
  local function add(p)
    if type(p) == "string" and p ~= "" and not seen[p] then
      seen[p] = true
      out[#out + 1] = p
    end
  end

  local cached = Core.get_config("available_profiles", "")
  if cached ~= "" then
    local decoded = Core.json.decode(cached)
    if type(decoded) == "table" then
      for i = 1, #decoded do add(decoded[i]) end
    else
      for pname in cached:gmatch("[^,%s]+") do add(pname) end
    end
  end

  if #out == 0 then
    for i = 1, #DEFAULT_PROFILE_LIST do
      add(DEFAULT_PROFILE_LIST[i])
    end
  end
  return out
end

local function resolve_valid_default_profile(profiles, configured)
  for i = 1, #profiles do
    if profiles[i] == configured then
      return configured
    end
  end
  return profiles[1] or "Streaming_Clean"
end

local function save_settings(state)
  Core.set_config("mode", state.mode)
  Core.set_config("cli_path", Core.normalize_path(state.cli_path))
  Core.set_config("remote_url", tostring(state.remote_url or ""):gsub("/+$", ""))
  if state.api_token and state.api_token ~= "" then
    Core.set_config("api_token", state.api_token)
  else
    Core.delete_config("api_token")
  end
  Core.set_config("default_profile", state.default_profile)
  Core.set_config("default_ceiling_dbtp", string.format("%.2f", clamp(state.default_ceiling, -24.0, 0.0)))
  Core.set_config("log_enabled", state.log_enabled and "1" or "0")

  state.status_banner = "Settings saved to REAPER ExtState (SGM_Luthier)."
  Core.log("INFO", string.format(
    "Saved settings: mode=%s profile=%s ceiling=%.2f dBTP (API key stored securely in ExtState).",
    state.mode, state.default_profile, state.default_ceiling
  ))
end

local function run_missing_reaim_fallback()
  local msg = table.concat({
    "ReaImGui is required for the dockable SGM Spectral Luthier Settings & Diagnostics UI.",
    "",
    "Install the exact ReaPack package:",
    "  ReaImGui (ReaImGui: ReaScript binding for Dear ImGui) from ReaTeam Extensions.",
    "",
    "After installing ReaImGui via ReaPack, restart REAPER and re-run this script.",
  }, "\n")
  Core.log("WARN", "ReaImGui not found. Install ReaPack package 'ReaImGui' to open SGM_Luthier_Settings.")
  if reaper.MB then
    reaper.MB(msg, "SGM Spectral Luthier Settings — Install ReaImGui", 0)
  end
end

local function main()
  local ok_ver, ver_err = Core.check_reaper_version()
  if not ok_ver then
    Core.log("ERROR", ver_err)
    return
  end

  if reaper.ImGui_CreateContext == nil then
    run_missing_reaim_fallback()
    return
  end

  local config_flags = reaper.ImGui_ConfigFlags_DockingEnable and reaper.ImGui_ConfigFlags_DockingEnable() or 0
  local ok_ctx, ctx = pcall(reaper.ImGui_CreateContext, "SGM Spectral Luthier Settings", config_flags)
  if not ok_ctx or not ctx then
    ok_ctx, ctx = pcall(reaper.ImGui_CreateContext, "SGM Spectral Luthier Settings")
  end
  if not ok_ctx or not ctx then
    run_missing_reaim_fallback()
    return
  end

  local profiles = load_profile_choices()
  local state = {
    active = true,
    ctx = ctx,
    mode = Core.get_config("mode", "local"),
    cli_path = Core.get_config("cli_path", ""),
    remote_url = Core.get_config("remote_url", ""),
    api_token = Core.get_config("api_token", ""),
    default_profile = resolve_valid_default_profile(profiles, Core.get_config("default_profile", "Streaming_Clean")),
    default_ceiling = clamp(Core.get_number_config("default_ceiling_dbtp", -1.0), -24.0, 0.0),
    log_enabled = Core.get_bool_config("log_enabled", true),
    profiles = profiles,
    health_in_flight = false,
    health_status = "Not checked yet.",
    status_banner = "",
  }

  local function close_ui()
    state.active = false
    if state.ctx and reaper.ImGui_DestroyContext then
      pcall(reaper.ImGui_DestroyContext, state.ctx)
    end
    state.ctx = nil
  end

  reaper.atexit(function()
    close_ui()
  end)

  local function ui_loop()
    if not state.active or not state.ctx then
      return
    end
    local c = state.ctx
    if reaper.ImGui_SetNextWindowSize then
      local cond = reaper.ImGui_Cond_FirstUseEver and reaper.ImGui_Cond_FirstUseEver() or 0
      reaper.ImGui_SetNextWindowSize(c, 540, 420, cond)
    end

    local visible, open = reaper.ImGui_Begin(c, "SGM Spectral Luthier Settings", true)
    if visible then
      reaper.ImGui_Text(c, "Backend Execution Mode")
      if reaper.ImGui_RadioButton then
        if reaper.ImGui_RadioButton(c, "Local CLI", state.mode == "local") then
          state.mode = "local"
        end
        if reaper.ImGui_SameLine then reaper.ImGui_SameLine(c) end
        if reaper.ImGui_RadioButton(c, "Remote GPU API", state.mode == "remote") then
          state.mode = "remote"
        end
      end

      if reaper.ImGui_Separator then reaper.ImGui_Separator(c) end

      if reaper.ImGui_InputText then
        local ch_cli, new_cli = reaper.ImGui_InputText(c, "CLI Binary Path", state.cli_path, 0)
        if ch_cli then state.cli_path = new_cli end

        local ch_url, new_url = reaper.ImGui_InputText(c, "Remote GPU API URL", state.remote_url, 0)
        if ch_url then state.remote_url = new_url end

        local pwd_flags = reaper.ImGui_InputTextFlags_Password and reaper.ImGui_InputTextFlags_Password() or 0
        local ch_key, new_key = reaper.ImGui_InputText(c, "API Key", state.api_token, pwd_flags)
        if ch_key then state.api_token = new_key end
      end

      if reaper.ImGui_Separator then reaper.ImGui_Separator(c) end

      if reaper.ImGui_BeginCombo and reaper.ImGui_BeginCombo(c, "Default Profile", state.default_profile) then
        for i = 1, #state.profiles do
          local pname = state.profiles[i]
          local is_sel = (pname == state.default_profile)
          if reaper.ImGui_Selectable(c, pname, is_sel) then
            state.default_profile = pname
          end
          if is_sel and reaper.ImGui_SetItemDefaultFocus then
            reaper.ImGui_SetItemDefaultFocus(c)
          end
        end
        reaper.ImGui_EndCombo(c)
      end

      if reaper.ImGui_InputDouble then
        local ch_ceil, new_ceil = reaper.ImGui_InputDouble(
          c, "Default Ceiling (dBTP)", state.default_ceiling, 0.1, 0.5, "%.2f"
        )
        if ch_ceil then
          state.default_ceiling = clamp(new_ceil, -24.0, 0.0)
        end
      end

      if reaper.ImGui_Checkbox then
        local ch_log, new_log = reaper.ImGui_Checkbox(c, "Enable File Diagnostics Logging", state.log_enabled)
        if ch_log then state.log_enabled = new_log end
      end

      if reaper.ImGui_Spacing then reaper.ImGui_Spacing(c) end

      if reaper.ImGui_Button(c, "Save Settings") then
        save_settings(state)
      end
      if reaper.ImGui_SameLine then reaper.ImGui_SameLine(c) end
      if reaper.ImGui_Button(c, "Test Connection / Health Check") then
        save_settings(state)
        launch_health_check(state)
      end
      if reaper.ImGui_SameLine then reaper.ImGui_SameLine(c) end
      if reaper.ImGui_Button(c, "Copy Diagnostics") then
        local diag = build_diagnostics_report(state)
        if reaper.ImGui_SetClipboardText then
          reaper.ImGui_SetClipboardText(c, diag)
        elseif reaper.CF_SetClipboard then
          reaper.CF_SetClipboard(diag)
        end
        local logs_dir = Core.ensure_dir(Core.get_logs_dir())
        write_text_file(Core.join_path(logs_dir, "diagnostics_bundle.txt"), diag .. "\n")
        state.status_banner = "Redacted diagnostics copied to clipboard (last 50 log lines)."
        Core.log("INFO", state.status_banner)
      end

      if reaper.ImGui_Separator then reaper.ImGui_Separator(c) end
      reaper.ImGui_Text(c, "Health: " .. tostring(state.health_status))
      if state.status_banner ~= "" then
        reaper.ImGui_Text(c, "Status: " .. tostring(state.status_banner))
      end

      reaper.ImGui_End(c)
    end

    if not open then
      close_ui()
      return
    end
    if state.active then
      reaper.defer(ui_loop)
    end
  end

  reaper.defer(ui_loop)
end

main()
