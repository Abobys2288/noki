param(
    [string]$Root = "",
    [int]$TimeoutMinutes = 300
)

$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($Root)) {
    $Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}

$logPath = Join-Path $Root "data\v32_sft_watcher.log"
function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path $logPath -Value $line -Encoding UTF8
}

$pretrainLog = Join-Path $Root "train\out_v3_2_pretrain\train_log.csv"
$pretrainBest = Join-Path $Root "train\out_v3_2_pretrain\best.pt"
$sftData = Join-Path $Root "data\out\dialogs_sft_v32.jsonl"
$outDir = Join-Path $Root "train\out_v3_2_sft"
$pidPath = Join-Path $outDir "training.pid"
$lockPath = Join-Path $Root "data\v32_sft.lock"

Write-Log "watcher started, waiting for pretrain completion"

$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
$ready = $false
while ((Get-Date) -lt $deadline) {
    $lastStep = 0
    if (Test-Path $pretrainLog) {
        try {
            $last = Get-Content $pretrainLog -Tail 1 -Encoding UTF8
            $parts = $last -split ","
            $lastStep = [int]$parts[0]
        } catch { }
    }
    $proc = Get-Process -Id 4456 -ErrorAction SilentlyContinue
    if ($lastStep -ge 15000 -and (-not $proc) -and (Test-Path $pretrainBest)) {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 60
}

if (-not $ready) {
    Write-Log "timeout or pretrain incomplete (lastStep=$lastStep)"
    exit 1
}

if (-not (Test-Path $sftData)) {
    Write-Log "SFT data not found: $sftData"
    exit 1
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (Test-Path $pidPath) {
    $oldPid = [int](Get-Content $pidPath -Raw)
    $proc = Get-Process -Id $oldPid -ErrorAction SilentlyContinue
    if ($proc -and $proc.ProcessName -like "python*") {
        Write-Log "SFT already running, pid=$oldPid"
        exit 0
    }
}

try {
    $lock = [System.IO.File]::Open(
        $lockPath,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write,
        [System.IO.FileShare]::None
    )
    $lock.Close()
} catch {
    Write-Log "another SFT watcher owns the lock"
    exit 0
}

$python = (Get-Command python).Source
$argString = '"{0}" --config "{1}" --data "{2}" --init-from "{3}" --out "{4}" --device cuda' -f `
    (Join-Path $Root "train\train.py"), `
    (Join-Path $Root "configs\noki_53m_v3_2_sft.json"), `
    $sftData, `
    $pretrainBest, `
    $outDir

$env:PYTHONIOENCODING = "utf-8"
Write-Log "starting SFT: $python $argString"
$proc = Start-Process -FilePath $python `
    -ArgumentList $argString `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $outDir "stdout.log") `
    -RedirectStandardError (Join-Path $outDir "stderr.log") `
    -PassThru

$proc.Id | Set-Content -Path $pidPath -Encoding ASCII
Write-Log ("SFT started, pid={0}" -f $proc.Id)
exit 0
