-- @noindex
-- @license MIT (c) 2026 Scott Mills / SGM Studios
-- Self-contained RFC 8259 JSON encoder/decoder (dkjson-compatible API) for Lua 5.4 / REAPER 7.
-- Strictly rejects non-finite numbers (NaN/Inf) and supports explicit empty JSON arrays via json.array({}).

local json = {
  version = "2.6-sgm-lua54",
}

json.null = setmetatable({}, {
  __tostring = function()
    return "null"
  end,
})

local ARRAY_MT = { __jsontype = "array" }
local OBJECT_MT = { __jsontype = "object" }

function json.array(tbl)
  local t = tbl or {}
  return setmetatable(t, ARRAY_MT)
end

function json.object(tbl)
  local t = tbl or {}
  return setmetatable(t, OBJECT_MT)
end

local ESCAPE_MAP = {
  ['"'] = '\\"',
  ["\\"] = "\\\\",
  ["\b"] = "\\b",
  ["\f"] = "\\f",
  ["\n"] = "\\n",
  ["\r"] = "\\r",
  ["\t"] = "\\t",
}

local function escape_char(ch)
  local mapped = ESCAPE_MAP[ch]
  if mapped then
    return mapped
  end
  return string.format("\\u%04x", string.byte(ch))
end

local function encode_string(str)
  return '"' .. str:gsub('[%z\1-\31\\"]', escape_char) .. '"'
end

local function is_finite_number(n)
  return n == n and n ~= math.huge and n ~= -math.huge
end

local function encode_number(n)
  if not is_finite_number(n) then
    return nil, "Cannot encode non-finite number (NaN or Inf)"
  end
  if n == 0 then
    return "0"
  end
  if math.type(n) == "integer" then
    return tostring(n)
  end
  local formatted = string.format("%.14g", n)
  if formatted == "-0" then
    return "0"
  end
  return formatted
end

local function classify_table(tbl)
  local mt = getmetatable(tbl)
  if mt and mt.__jsontype == "array" then
    return "array", #tbl
  end
  if mt and mt.__jsontype == "object" then
    return "object", 0
  end

  local count = 0
  local max_idx = 0
  for k in pairs(tbl) do
    if type(k) ~= "number" or math.type(k) ~= "integer" or k < 1 then
      return "object", 0
    end
    if k > max_idx then
      max_idx = k
    end
    count = count + 1
  end
  if count == 0 then
    return "object", 0
  end
  if count == max_idx then
    return "array", max_idx
  end
  return "object", 0
end

local function encode_value(val, seen)
  if val == nil or val == json.null then
    return "null"
  end
  local t = type(val)
  if t == "boolean" then
    return val and "true" or "false"
  elseif t == "number" then
    return encode_number(val)
  elseif t == "string" then
    return encode_string(val)
  elseif t == "table" then
    if seen[val] then
      return nil, "Circular table reference detected"
    end
    seen[val] = true

    local kind, arr_len = classify_table(val)
    local out = {}
    if kind == "array" then
      for i = 1, arr_len do
        local encoded_item, err = encode_value(val[i], seen)
        if not encoded_item then
          seen[val] = nil
          return nil, err
        end
        out[i] = encoded_item
      end
      seen[val] = nil
      return "[" .. table.concat(out, ",") .. "]"
    else
      local keys = {}
      for k in pairs(val) do
        if type(k) ~= "string" then
          seen[val] = nil
          return nil, "JSON object keys must be strings, got " .. type(k)
        end
        keys[#keys + 1] = k
      end
      table.sort(keys)
      for i = 1, #keys do
        local k = keys[i]
        local encoded_val, err = encode_value(val[k], seen)
        if not encoded_val then
          seen[val] = nil
          return nil, err
        end
        out[i] = encode_string(k) .. ":" .. encoded_val
      end
      seen[val] = nil
      return "{" .. table.concat(out, ",") .. "}"
    end
  end
  return nil, "Unsupported JSON value type: " .. t
end

function json.encode(value)
  local encoded, err = encode_value(value, {})
  if not encoded then
    return nil, err
  end
  return encoded
end

-- Decoder
local function skip_ws(str, pos)
  local _, next_pos = str:find("^[ \t\r\n]*", pos)
  return (next_pos or (pos - 1)) + 1
end

local UNESCAPE_MAP = {
  ['"'] = '"',
  ["\\"] = "\\",
  ["/"] = "/",
  b = "\b",
  f = "\f",
  n = "\n",
  r = "\r",
  t = "\t",
}

local function decode_string(str, pos)
  local i = pos + 1
  local len = #str
  local parts = {}
  local chunk_start = i

  while i <= len do
    local b = str:byte(i)
    if b == 34 then -- '"'
      if i > chunk_start then
        parts[#parts + 1] = str:sub(chunk_start, i - 1)
      end
      return table.concat(parts), i + 1, nil
    elseif b == 92 then -- '\\'
      if i > chunk_start then
        parts[#parts + 1] = str:sub(chunk_start, i - 1)
      end
      local esc = str:sub(i + 1, i + 1)
      if esc == "" then
        return nil, i, "Unterminated escape sequence"
      end
      if esc == "u" then
        local hex = str:sub(i + 2, i + 5)
        if #hex ~= 4 or not hex:match("^[0-9a-fA-F]+$") then
          return nil, i, "Invalid unicode escape \\u" .. hex
        end
        local code = tonumber(hex, 16)
        i = i + 6
        -- Handle UTF-16 surrogate pair
        if code >= 0xD800 and code <= 0xDBFF and str:sub(i, i + 1) == "\\u" then
          local hex2 = str:sub(i + 2, i + 5)
          local low = tonumber(hex2, 16)
          if low and low >= 0xDC00 and low <= 0xDFFF then
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00)
            i = i + 6
          end
        end
        parts[#parts + 1] = utf8.char(code)
      else
        local mapped = UNESCAPE_MAP[esc]
        if not mapped then
          return nil, i, "Invalid escape character: \\" .. esc
        end
        parts[#parts + 1] = mapped
        i = i + 2
      end
      chunk_start = i
    elseif b < 32 then
      return nil, i, "Unescaped control character in string"
    else
      i = i + 1
    end
  end
  return nil, pos, "Unterminated string"
end

local function decode_number(str, pos)
  local num_str = str:match("^-?%d+%.?%d*[eE]?[+-]?%d*", pos)
  if not num_str then
    return nil, pos, "Invalid number"
  end
  if not num_str:match("^-?(?:0|[1-9]%d*)") then
    -- Validate leading zero rule manually (Lua patterns have no non-capturing groups)
    local stripped = num_str:gsub("^-", "")
    if stripped:match("^0%d") then
      return nil, pos, "Invalid leading zero in number"
    end
  end
  local num = tonumber(num_str)
  if not num then
    return nil, pos, "Failed to parse number: " .. num_str
  end
  return num, pos + #num_str, nil
end

local decode_value

local function decode_array(str, pos, nullval)
  local arr = {}
  local idx = 1
  local p = skip_ws(str, pos + 1)
  if str:byte(p) == 93 then -- ']'
    return json.array(arr), p + 1, nil
  end
  while true do
    local val, next_p, err = decode_value(str, p, nullval)
    if err then
      return nil, next_p, err
    end
    arr[idx] = val
    idx = idx + 1
    p = skip_ws(str, next_p)
    local ch = str:byte(p)
    if ch == 93 then -- ']'
      return json.array(arr), p + 1, nil
    elseif ch == 44 then -- ','
      p = skip_ws(str, p + 1)
    else
      return nil, p, "Expected ',' or ']' in array"
    end
  end
end

local function decode_object(str, pos, nullval)
  local obj = {}
  local p = skip_ws(str, pos + 1)
  if str:byte(p) == 125 then -- '}'
    return obj, p + 1, nil
  end
  while true do
    if str:byte(p) ~= 34 then
      return nil, p, "Expected string key in object"
    end
    local key, after_key, kerr = decode_string(str, p)
    if kerr then
      return nil, after_key, kerr
    end
    p = skip_ws(str, after_key)
    if str:byte(p) ~= 58 then -- ':'
      return nil, p, "Expected ':' after object key"
    end
    p = skip_ws(str, p + 1)
    local val, next_p, verr = decode_value(str, p, nullval)
    if verr then
      return nil, next_p, verr
    end
    obj[key] = val
    p = skip_ws(str, next_p)
    local ch = str:byte(p)
    if ch == 125 then -- '}'
      return obj, p + 1, nil
    elseif ch == 44 then -- ','
      p = skip_ws(str, p + 1)
    else
      return nil, p, "Expected ',' or '}' in object"
    end
  end
end

decode_value = function(str, pos, nullval)
  local p = skip_ws(str, pos)
  if p > #str then
    return nil, p, "Unexpected end of JSON input"
  end
  local ch = str:byte(p)
  if ch == 123 then -- '{'
    return decode_object(str, p, nullval)
  elseif ch == 91 then -- '['
    return decode_array(str, p, nullval)
  elseif ch == 34 then -- '"'
    return decode_string(str, p)
  elseif ch == 45 or (ch >= 48 and ch <= 57) then
    return decode_number(str, p)
  elseif str:sub(p, p + 3) == "true" then
    return true, p + 4, nil
  elseif str:sub(p, p + 4) == "false" then
    return false, p + 5, nil
  elseif str:sub(p, p + 3) == "null" then
    return nullval, p + 4, nil
  end
  return nil, p, "Unexpected character at position " .. tostring(p)
end

function json.decode(str, pos, nullval)
  if type(str) ~= "string" then
    return nil, 1, "Expected JSON string"
  end
  local start_pos = pos or 1
  local val, next_pos, err = decode_value(str, start_pos, nullval)
  if err then
    return nil, next_pos, err
  end
  local after = skip_ws(str, next_pos)
  if after <= #str then
    return nil, after, "Trailing characters after JSON value"
  end
  return val, after, nil
end

return json
