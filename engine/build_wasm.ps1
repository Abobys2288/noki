# Сборка Ноки в WebAssembly для GitHub Pages.
#
# Требуется Emscripten (emsdk). Скрипт сам ищет emcc:
#   1) -EmsdkPath "C:\emsdk"
#   2) переменная окружения EMSDK
#   3) emcc в PATH
#   4) C:\emsdk, %LOCALAPPDATA%\emsdk
#
# Пример:
#   powershell -ExecutionPolicy Bypass -File engine\build_wasm.ps1
#   powershell -ExecutionPolicy Bypass -File engine\build_wasm.ps1 -EmsdkPath C:\emsdk
#
# Сборка СТРОГО однопоточная: без -pthread, SharedArrayBuffer и COOP/COEP.
# Основной артефакт использует SIMD128, дополнительно собирается scalar-фолбэк
# для старых WebView.

[CmdletBinding()]
param(
    [string]$EmsdkPath = "",
    [switch]$SkipFallback
)

$ErrorActionPreference = "Stop"

$EngineDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $EngineDir
$OutDir = Join-Path $RepoRoot "web\wasm"
$ModelPath = Join-Path $RepoRoot "export\out\noki-53m-v3_1.bin"
$TokenizerPath = Join-Path $RepoRoot "tokenizer\out\bpe.model.json"
$ManifestPath = Join-Path $RepoRoot "export\out\noki-53m-v3_1.manifest.json"

function Find-Emsdk {
    param([string]$Hint)
    $candidates = @()
    if ($Hint) { $candidates += $Hint }
    if ($env:EMSDK) { $candidates += $env:EMSDK }
    $candidates += @(
        "C:\emsdk",
        (Join-Path $env:LOCALAPPDATA "emsdk"),
        (Join-Path $env:USERPROFILE "emsdk")
    )
    foreach ($c in $candidates) {
        if (-not $c) { continue }
        foreach ($name in @("emcc.exe", "emcc.bat", "emcc.py")) {
            $emcc = Join-Path $c "upstream\emscripten\$name"
            if (Test-Path $emcc) {
                return [pscustomobject]@{ Root = (Resolve-Path $c).Path; Emcc = $emcc }
            }
        }
    }
    return $null
}

$Emsdk = Find-Emsdk -Hint $EmsdkPath
if (-not $Emsdk) {
    $cmd = Get-Command emcc -ErrorAction SilentlyContinue
    if ($cmd) {
        $Emsdk = [pscustomobject]@{ Root = ""; Emcc = $cmd.Source }
    }
}
if (-not $Emsdk) {
    throw @"
Emscripten не найден.
Установи emsdk:
  git clone https://github.com/emscripten-core/emsdk.git C:\emsdk
  cd C:\emsdk
  python emsdk.py install latest
  python emsdk.py activate latest
Затем повтори: powershell -ExecutionPolicy Bypass -File engine\build_wasm.ps1 -EmsdkPath C:\emsdk
"@
}

if ($Emsdk.Root) {
    $env:EMSDK = $Emsdk.Root
    $env:EMSDK_NODE = (Get-ChildItem (Join-Path $Emsdk.Root "node\*\node.exe") -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
    $env:EMSDK_PYTHON = (Get-ChildItem (Join-Path $Emsdk.Root "python\*\python.exe") -ErrorAction SilentlyContinue | Select-Object -First 1).FullName
    $env:PATH = "$($Emsdk.Root);$(Join-Path $Emsdk.Root 'upstream\emscripten');$env:PATH"
}

Write-Host "Emscripten: $($Emsdk.Emcc)" -ForegroundColor Cyan
& $Emsdk.Emcc --version
if ($LASTEXITCODE -ne 0) { throw "emcc не запускается" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$Sources = @(
    (Join-Path $EngineDir "src\slm_arena.c"),
    (Join-Path $EngineDir "src\slm_pool.c"),
    (Join-Path $EngineDir "src\slm_kernels.c"),
    (Join-Path $EngineDir "src\slm_tokenizer.c"),
    (Join-Path $EngineDir "src\slm_loader.c"),
    (Join-Path $EngineDir "src\slm_forward.c"),
    (Join-Path $EngineDir "src\slm_sampler.c"),
    (Join-Path $EngineDir "src\slm_chat.c"),
    (Join-Path $EngineDir "wasm_api.c")
)

$Exports = @(
    "_noki_init", "_noki_free", "_noki_reset", "_noki_push_user",
    "_noki_next_token", "_noki_abort", "_noki_get_ctx_used", "_noki_ctx_max",
    "_noki_tokens_generated", "_noki_last_token", "_noki_last_ms",
    "_noki_last_trimmed", "_noki_is_generating", "_noki_set_max_new",
    "_noki_set_seed", "_noki_last_error", "_noki_info_json",
    "_malloc", "_free"
) -join ","

$Runtime = "ccall,cwrap,UTF8ToString,lengthBytesUTF8,stringToUTF8,HEAPU8,HEAPU32"

$CommonArgs = @(
    "-O3",
    "-std=c99",
    "-D_FILE_OFFSET_BITS=64",
    "-Wno-unused-parameter",
    "-Wno-unused-function",
    "-I$($EngineDir)\include",
    "-I$($EngineDir)\src",
    "-sALLOW_MEMORY_GROWTH=1",
    "-sINITIAL_MEMORY=67108864",
    "-sSTACK_SIZE=1048576",
    "-sMODULARIZE=1",
    "-sEXPORT_NAME=NokiModuleFactory",
    "-sENVIRONMENT=worker",
    "-sFILESYSTEM=0",
    "-sMALLOC=emmalloc",
    "-sNO_EXIT_RUNTIME=1",
    "-sASSERTIONS=0",
    "-sERROR_ON_UNDEFINED_SYMBOLS=1",
    "-sEXPORTED_FUNCTIONS=$Exports",
    "-sEXPORTED_RUNTIME_METHODS=$Runtime",
    "--no-entry"
)

function Build-Noki {
    param(
        [string]$OutputJs,
        [bool]$Simd
    )
    $args = @()
    $args += $CommonArgs
    if ($Simd) { $args += "-msimd128" }
    $args += $Sources
    $args += @("-o", $OutputJs)
    Write-Host "`n==> $([System.IO.Path]::GetFileName($OutputJs)) (SIMD=$Simd)" -ForegroundColor Yellow
    & $Emsdk.Emcc @args
    if ($LASTEXITCODE -ne 0) { throw "Сборка не удалась: $OutputJs" }
}

Build-Noki -OutputJs (Join-Path $OutDir "noki.js") -Simd $true
if (-not $SkipFallback) {
    Build-Noki -OutputJs (Join-Path $OutDir "noki-nosimd.js") -Simd $false
}

Copy-Item -Force $ModelPath (Join-Path $OutDir "noki-53m-v3_1.bin")
Copy-Item -Force $TokenizerPath (Join-Path $OutDir "bpe.model.json")
if (Test-Path $ManifestPath) {
    Copy-Item -Force $ManifestPath (Join-Path $OutDir "noki-53m-v3_1.manifest.json")
}

Write-Host "`nГотово. Артефакты:" -ForegroundColor Green
Get-ChildItem $OutDir | Sort-Object Name | ForEach-Object {
    "{0,-34} {1,10:N0} байт" -f $_.Name, $_.Length
}
$modelHash = (Get-FileHash (Join-Path $OutDir "noki-53m-v3_1.bin") -Algorithm SHA256).Hash.ToLower()
Write-Host "`nSHA256 модели: $modelHash"
Write-Host "Проверь и при необходимости впиши его в web/config.js -> model.sha256"
