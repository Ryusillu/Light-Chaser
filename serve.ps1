param(
  [int]$Port = 5500,
  [string]$Root = $PSScriptRoot
)

# 零依赖的静态服务器：不需要 Python / Node，MIME 类型按前端需要写死
$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($Root)) { $Root = (Get-Location).Path }
$Root = (Resolve-Path -LiteralPath $Root).Path

$mime = @{
  ".html" = "text/html; charset=utf-8"
  ".htm"  = "text/html; charset=utf-8"
  ".js"   = "text/javascript; charset=utf-8"
  ".mjs"  = "text/javascript; charset=utf-8"
  ".css"  = "text/css; charset=utf-8"
  ".json" = "application/json; charset=utf-8"
  ".map"  = "application/json; charset=utf-8"
  ".wasm" = "application/wasm"
  ".task" = "application/octet-stream"
  ".png"  = "image/png"
  ".jpg"  = "image/jpeg"
  ".jpeg" = "image/jpeg"
  ".gif"  = "image/gif"
  ".svg"  = "image/svg+xml"
  ".ico"  = "image/x-icon"
  ".txt"  = "text/plain; charset=utf-8"
}

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://127.0.0.1:$Port/")

try {
  $listener.Start()
} catch {
  Write-Host ""
  Write-Host "  端口 $Port 启动失败：$($_.Exception.Message)" -ForegroundColor Red
  Write-Host "  可能有另一个服务器还在用这个端口，先关掉它再试。" -ForegroundColor Yellow
  Write-Host ""
  exit 1
}

Write-Host ""
Write-Host "  Light Chaser 本地服务器" -ForegroundColor Cyan
Write-Host "    http://127.0.0.1:$Port/" -ForegroundColor Green
Write-Host "    根目录: $Root"
Write-Host "    关掉这个窗口即停止" -ForegroundColor DarkGray
Write-Host ""

function Send-Bytes($res, [byte[]]$bytes, [string]$type, [string]$cache = "public, max-age=86400") {
  $res.ContentType = $type
  $res.Headers.Add("Cache-Control", $cache)
  $res.ContentLength64 = $bytes.Length
  $res.OutputStream.Write($bytes, 0, $bytes.Length)
  $res.Close()
}

while ($listener.IsListening) {
  $ctx = $null
  try { $ctx = $listener.GetContext() } catch { break }
  if (-not $ctx) { break }

  $req = $ctx.Request
  $res = $ctx.Response

  try {
    $rel = [System.Uri]::UnescapeDataString($req.Url.AbsolutePath).TrimStart("/")
    if ([string]::IsNullOrWhiteSpace($rel)) { $rel = "index.html" }

    $full = [System.IO.Path]::GetFullPath((Join-Path $Root $rel))
    if (-not $full.StartsWith($Root, [System.StringComparison]::OrdinalIgnoreCase)) {
      $res.StatusCode = 403
      $res.Close()
      continue
    }
    if (Test-Path -LiteralPath $full -PathType Container) {
      $full = Join-Path $full "index.html"
    }
    if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
      $res.StatusCode = 404
      $msg = [System.Text.Encoding]::UTF8.GetBytes("404 Not Found: $rel")
      Send-Bytes $res $msg "text/plain; charset=utf-8" "no-cache"
      continue
    }

    $ext = [System.IO.Path]::GetExtension($full).ToLowerInvariant()
    $type = if ($mime.ContainsKey($ext)) { $mime[$ext] } else { "application/octet-stream" }

    # HTML 不缓存（改完刷新就生效），其余资源缓存 1 天：23 MB 只在第一次下载
    $cache = if ($ext -eq ".html" -or $ext -eq ".htm") { "no-cache" } else { "public, max-age=86400" }

    if ($req.HttpMethod -eq "HEAD") {
      $res.ContentType = $type
      $res.Headers.Add("Cache-Control", $cache)
      $res.ContentLength64 = 0
      $res.Close()
      continue
    }

    $bytes = [System.IO.File]::ReadAllBytes($full)
    Send-Bytes $res $bytes $type $cache
  } catch {
    try {
      $res.StatusCode = 500
      $res.Close()
    } catch {}
  }
}

try { $listener.Stop() } catch {}
Write-Host "服务器已停止。"
