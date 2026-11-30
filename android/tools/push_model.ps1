param(
    [string]$Model = "export\\out\\noki-26m.bin",
    [string]$Package = "com.particle.nokiachat",
    [switch]$Fallback
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path))
$modelPath = if ([System.IO.Path]::IsPathRooted($Model)) { $Model } else { Join-Path $root $Model }
if (-not (Test-Path $modelPath)) {
    throw "Model not found: $modelPath"
}

$remoteDir = "/sdcard/Android/data/$Package/files"
if ($Fallback) {
    $remoteDir = "/sdcard/nokiachat"
}
adb shell mkdir -p $remoteDir
adb push $modelPath "$remoteDir/noki-26m.bin"
adb shell ls -l "$remoteDir/noki-26m.bin"
Write-Output "Done. Press Center/Send in the app to retry model search."
