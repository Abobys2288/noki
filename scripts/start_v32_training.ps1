param(
    [string]$Root = "",
    [int]$TimeoutMinutes = 180
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$logPath = Join-Path $Root "data\v32_watcher.log"

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path $logPath -Value $line -Encoding UTF8
}

$metaPath = Join-Path $Root "data\pretrain_v32\meta.json"
$trainBin = Join-Path $Root "data\pretrain_v32\train.bin"
$valBin = Join-Path $Root "data\pretrain_v32\val.bin"
$outDir = Join-Path $Root "train\out_v3_2_pretrain"
$pidPath = Join-Path $outDir "training.pid"

Write-Log "watcher started, waiting for $metaPath"

$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
$ready = $false
while ((Get-Date) -lt $deadline) {
    if (Test-Path $metaPath) {
        try {
            $meta = Get-Content -Path $metaPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ([int64]$meta.train_tokens -ge 490000000) {
                $ready = $true
                break
            }
            Write-Log ("meta found, but train_tokens={0}" -f $meta.train_tokens)
        } catch {
            Write-Log ("meta is not readable yet: {0}" -f $_.Exception.Message)
        }
    }
    Start-Sleep -Seconds 30
}

if (-not $ready) {
    Write-Log "timeout waiting for pretrain dataset"
    exit 1
}

if (-not (Test-Path $trainBin) -or (Get-Item $trainBin).Length -lt 900MB) {
    Write-Log "train.bin missing or too small"
    exit 1
}
if (-not (Test-Path $valBin) -or (Get-Item $valBin).Length -lt 8MB) {
    Write-Log "val.bin missing or too small"
    exit 1
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (Test-Path $pidPath) {
    $oldPid = [int](Get-Content -Path $pidPath -Raw)
    $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
    if ($proc -and $proc.ProcessName -like "python*") {
        Write-Log "training already running, pid=$oldPid"
        exit 0
    }
}

# Защита от двух watcher'ов: право на запуск получает только один.
$lockPath = Join-Path $Root "data\v32_training.lock"
try {
    $lock = [System.IO.File]::Open(
        $lockPath,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write,
        [System.IO.FileShare]::None
    )
    $lock.Close()
} catch {
    Write-Log "another watcher already owns the training lock"
    exit 0
}

if (Test-Path $pidPath) {
    $oldPid = [int](Get-Content -Path $pidPath -Raw)
    $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
    if ($proc -and $proc.ProcessName -like "python*") {
        Write-Log "training already running after lock, pid=$oldPid"
        exit 0
    }
}

$python = (Get-Command python).Source
$argString = '"{0}" --config "{1}" --data "{2}" --init-from "{3}" --out "{4}" --device cuda' -f `
    (Join-Path $Root "train\train.py"), `
    (Join-Path $Root "configs\noki_53m_v3_2_pretrain.json"), `
    (Join-Path $Root "data\pretrain_v32"), `
    (Join-Path $Root "train\out_v3_pretrain\best.pt"), `
    $outDir

$env:PYTHONIOENCODING = "utf-8"
Write-Log "starting pretrain: $python $argString"
$proc = Start-Process -FilePath $python `
    -ArgumentList $argString `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $outDir "stdout.log") `
    -RedirectStandardError (Join-Path $outDir "stderr.log") `
    -PassThru

$proc.Id | Set-Content -Path $pidPath -Encoding ASCII
Write-Log ("pretrain started, pid={0}" -f $proc.Id)
exit 0
