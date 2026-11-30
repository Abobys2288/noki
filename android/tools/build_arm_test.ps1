param(
    [string]$Ndk = "C:\\Android SDK\\ndk\\21.4.7075529",
    [string]$Cmake = "C:\\Android SDK\\cmake\\3.22.1\\bin\\cmake.exe",
    [string]$Ninja = "C:\\Android SDK\\cmake\\3.22.1\\bin\\ninja.exe",
    [string]$BuildDir = "build-arm-test"
)

$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$androidRoot = Split-Path -Parent $here
$source = Join-Path $androidRoot "app\\src\\main\\cpp"
$build = Join-Path $androidRoot $BuildDir

& $Cmake -S $source -B $build -G "Ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$Ndk\\build\\cmake\\android.toolchain.cmake" `
    "-DANDROID_ABI=armeabi-v7a" `
    "-DANDROID_PLATFORM=android-23" `
    "-DANDROID_ARM_NEON=TRUE" `
    "-DCMAKE_BUILD_TYPE=Release" `
    "-DCMAKE_MAKE_PROGRAM=$Ninja"

& $Cmake --build $build --target test_kernels slm_chat
$exe = Join-Path $build "test_kernels"
$chat = Join-Path $build "slm_chat"
if (-not (Test-Path $exe) -or -not (Test-Path $chat)) {
    throw "ARM executables не собрались"
}

adb push $exe /data/local/tmp/test_kernels
adb push $chat /data/local/tmp/slm_chat
adb shell chmod 755 /data/local/tmp/test_kernels /data/local/tmp/slm_chat
adb shell /data/local/tmp/test_kernels
