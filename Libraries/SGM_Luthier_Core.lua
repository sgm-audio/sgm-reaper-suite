-- @description SGM Spectral Luthier Core Library
-- @author Scott Mills / SGM Studios
-- @version 1.0.0
-- @changelog
--   - Initial release of SGM Luthier Lua 5.4 core library, RFC 8259 JSON codec, and non-blocking worker client.
--   - Hardened remote GPU worker client: full split/master WAV downloads, master form fields,
--     and deferred curl auth config cleanup on cancel.
-- @provides
--   [nomain] SGM_Luthier_Core.lua
--   [nomain] lib/dkjson.lua
--   [nomain] lib/worker_client.lua
-- @about
--   # SGM Spectral Luthier Core Library
--   Shared Lua 5.4 runtime library for REAPER >= 7.0 providing:
--   - REAPER >= 7.0 / Lua 5.4 version guard
--   - Forward-slash paths anchored to reaper.GetResourcePath()
--   - Persistent ExtState & Project ExtState configuration ("SGM_Luthier")
--   - Secret-redacting diagnostics logger (console + rotating-safe file log)
--   - Atomic Undo_BeginBlock2 / Undo_EndBlock2 + balanced PreventUIRefresh helper
--   - Bundled dkjson codec and non-blocking local/HTTPS worker client

local Core = {
  VERSION = "1.0.0",
  EXT_SECTION = "SGM_Luthier",
  MIN_REAPER_MAJOR = 7,
  MIN_LUA_MAJOR = 5,
  MIN_LUA_MINOR = 4,
}

-- Path normalization (always forward slashes)
function Core.normalize_path(path)
  if type(path) ~= "string" then
    return ""
  end
  local norm = path:gsub("\\", "/"):gsub("//+", "/")
  if #norm > 1 and not norm:match("^[A-Za-z]:/$") then
    norm = norm:gsub("/+$", "")
  end
  return norm
end

function Core.join_path(...)
  local parts = { ... }
  local out = {}
  for i = 1, #parts do
    local p = parts[i]
    if type(p) == "string" and p ~= "" then
      local clean = p:gsub("\\", "/")
      if #out == 0 then
        clean = clean:gsub("/+$", "")
      else
        clean = clean:gsub("^/+", ""):gsub("/+$", "")
      end
      if clean ~= "" then
        out[#out + 1] = clean
      end
    end
  end
  return table.concat(out, "/")
end

local function get_script_dir()
  local info = debug.getinfo(1, "S")
  local src = info and info.source or ""
  if src:sub(1, 1) == "@" then
    src = src:sub(2)
  end
  src = Core.normalize_path(src)
  local dir = src:match("^(.*)/[^/]+$")
  return dir or "."
end

local function load_bundled_module(rel_path)
  local script_dir = get_script_dir()
  local candidates = {
    Core.join_path(script_dir, rel_path),
  }
  if reaper and reaper.GetResourcePath then
    local res = Core.normalize_path(reaper.GetResourcePath())
    candidates[#candidates + 1] = Core.join_path(res, "Scripts", "sgm-reaper-suite", "Libraries", rel_path)
  end
  candidates[#candidates + 1] = Core.join_path("Libraries", rel_path)

  for i = 1, #candidates do
    local path = candidates[i]
    local fh = io.open(path, "r")
    if fh then
      fh:close()
      return dofile(path)
    end
  end
  error("SGM_Luthier_Core: unable to locate bundled module " .. tostring(rel_path))
end

Core.json = load_bundled_module("lib/dkjson.lua")
local worker_mod = load_bundled_module("lib/worker_client.lua")

-- Version Guards (REAPER >= 7.0 & Lua 5.4)
function Core.check_lua_version()
  local ver_str = tostring(_VERSION or "")
  local maj, min = ver_str:match("Lua%s+(%d+)%.(%d+)")
  local maj_n = tonumber(maj)
  local min_n = tonumber(min)
  if not maj_n or not min_n then
    return false, "Unable to parse Lua runtime version: " .. ver_str
  end
  if maj_n < Core.MIN_LUA_MAJOR or (maj_n == Core.MIN_LUA_MAJOR and min_n < Core.MIN_LUA_MINOR) then
    return false, string.format("Lua >= %d.%d required (found %s)", Core.MIN_LUA_MAJOR, Core.MIN_LUA_MINOR, ver_str)
  end
  return true, ver_str
end

function Core.check_reaper_version()
  local ok_lua, lua_err = Core.check_lua_version()
  if not ok_lua then
    return false, lua_err
  end
  if not reaper or not reaper.GetAppVersion then
    return false, "REAPER API unavailable (reaper.GetAppVersion missing)"
  end
  local app_ver = tostring(reaper.GetAppVersion() or "")
  local major = tonumber(app_ver:match("^(%d+)"))
  if not major or major < Core.MIN_REAPER_MAJOR then
    return false, string.format(
      "REAPER >= %d.0 (Lua 5.4) is required (found %s)",
      Core.MIN_REAPER_MAJOR,
      app_ver ~= "" and app_ver or "unknown"
    )
  end
  return true, app_ver
end

function Core.assert_reaper_7()
  local ok, info = Core.check_reaper_version()
  if not ok then
    if reaper and reaper.MB then
      reaper.MB(info, "SGM Spectral Luthier — Unsupported REAPER Version", 0)
    end
    error(info, 2)
  end
  return info
end

-- Resource-anchored directories
function Core.get_resource_path()
  return Core.normalize_path(reaper.GetResourcePath())
end

function Core.get_data_dir()
  return Core.join_path(Core.get_resource_path(), "Data", "SGM_Luthier")
end

function Core.get_jobs_dir()
  return Core.join_path(Core.get_data_dir(), "jobs")
end

function Core.get_logs_dir()
  return Core.join_path(Core.get_data_dir(), "logs")
end

function Core.ensure_dir(path)
  local norm = Core.normalize_path(path)
  if norm ~= "" and reaper and reaper.RecursiveCreateDirectory then
    reaper.RecursiveCreateDirectory(norm, 0)
  end
  return norm
end

-- Persistent ExtState ("SGM_Luthier")
function Core.set_config(key, value)
  reaper.SetExtState(Core.EXT_SECTION, tostring(key), tostring(value), true)
end

function Core.get_config(key, default_val)
  local val = reaper.GetExtState(Core.EXT_SECTION, tostring(key))
  if val == nil or val == "" then
    return default_val
  end
  return val
end

function Core.delete_config(key)
  reaper.DeleteExtState(Core.EXT_SECTION, tostring(key), true)
end

function Core.get_bool_config(key, default_val)
  local raw = Core.get_config(key, "")
  if raw == "" then
    return default_val == true
  end
  local lowered = raw:lower()
  return lowered == "1" or lowered == "true" or lowered == "yes"
end

function Core.get_number_config(key, default_val)
  local raw = Core.get_config(key, "")
  local num = tonumber(raw)
  if not num then
    return default_val
  end
  return num
end

-- Project ExtState Metadata (0, "SGM_Luthier")
function Core.set_proj_meta(key, value, proj)
  return reaper.SetProjExtState(proj or 0, Core.EXT_SECTION, tostring(key), tostring(value or ""))
end

function Core.get_proj_meta(key, proj)
  local retval, val = reaper.GetProjExtState(proj or 0, Core.EXT_SECTION, tostring(key))
  if retval == 0 or val == "" then
    return nil
  end
  return val
end

function Core.set_proj_json(key, tbl, proj)
  local encoded, err = Core.json.encode(tbl)
  if not encoded then
    return false, err
  end
  Core.set_proj_meta(key, encoded, proj)
  return true, encoded
end

function Core.get_proj_json(key, proj)
  local raw = Core.get_proj_meta(key, proj)
  if not raw then
    return nil
  end
  local decoded, _, err = Core.json.decode(raw)
  if err then
    return nil, err
  end
  return decoded
end

-- Secret Redaction & Diagnostics Logging
local function escape_lua_pattern(str)
  return str:gsub("([%(%)%.%%%+%-%*%?%[%]%^%$])", "%%%1")
end

function Core.redact_secrets(text, extra_secrets)
  local out = tostring(text or "")
  -- Redact Bearer tokens (case-insensitive)
  out = out:gsub("([Bb][Ee][Aa][Rr][Ee][Rr]%s+)([A-Za-z0-9%._~%+/=%-]+)", "%1[REDACTED]")
  -- Redact common secret key=value or key: value pairs
  local key_patterns = {
    "SGM_API_KEY",
    "api_key",
    "api%-key",
    "api_token",
    "access_token",
    "auth_token",
    "secret_key",
    "password",
    "token",
    "secret",
  }
  for i = 1, #key_patterns do
    local kp = key_patterns[i]
    out = out:gsub("(" .. kp .. "%s*[:=]%s*[\"']?)([^\"'%s,;%]%}]+)", "%1[REDACTED]")
    out = out:gsub("(" .. kp:upper() .. "%s*[:=]%s*[\"']?)([^\"'%s,;%]%}]+)", "%1[REDACTED]")
  end

  -- Redact active ExtState api_token verbatim if configured
  if reaper and reaper.GetExtState then
    local live_token = reaper.GetExtState(Core.EXT_SECTION, "api_token")
    if type(live_token) == "string" and #live_token >= 4 then
      out = out:gsub(escape_lua_pattern(live_token), "[REDACTED]")
    end
  end

  if type(extra_secrets) == "table" then
    for i = 1, #extra_secrets do
      local sec = extra_secrets[i]
      if type(sec) == "string" and #sec >= 4 then
        out = out:gsub(escape_lua_pattern(sec), "[REDACTED]")
      end
    end
  end
  return out
end

function Core.log(level, message, opts)
  local lvl = tostring(level or "INFO"):upper()
  local safe_msg = Core.redact_secrets(message, opts and opts.extra_secrets)
  local line = string.format("[SGM_Luthier][%s] %s\n", lvl, safe_msg)

  if reaper and reaper.ShowConsoleMsg and (not opts or opts.console ~= false) then
    reaper.ShowConsoleMsg(line)
  end

  if Core.get_bool_config("log_enabled", false) or (opts and opts.force_file) then
    local log_dir = Core.ensure_dir(Core.get_logs_dir())
    local log_path = Core.join_path(log_dir, "sgm_luthier_lua.log")
    local fh = io.open(log_path, "a")
    if fh then
      fh:write(string.format("%s %s", os.date("%Y-%m-%dT%H:%M:%S"), line))
      fh:close()
    end
  end
  return safe_msg
end

-- Atomic Undo + Balanced UI Refresh Wrapper
function Core.with_atomic_undo(desc, undo_flags, fn)
  local flags = undo_flags or -1
  reaper.PreventUIRefresh(1)
  reaper.Undo_BeginBlock2(0)
  local ok, result = pcall(fn)
  reaper.Undo_EndBlock2(0, tostring(desc or "SGM: Action"), flags)
  reaper.PreventUIRefresh(-1)
  if reaper.UpdateArrange then
    reaper.UpdateArrange()
  end
  if reaper.TrackList_AdjustWindows then
    reaper.TrackList_AdjustWindows(false)
  end
  if reaper.UpdateTimeline then
    reaper.UpdateTimeline()
  end
  return ok, result
end

Core.worker = worker_mod.bind(Core)

return Core
