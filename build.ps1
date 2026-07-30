<#
build.ps1 - NATIVE Windows (MSVC) build of the C++ engine with LibTorch.

Requirements: Visual Studio 2022 (or Build Tools) with the "Desktop
development with C++" workload, CMake >= 3.20, and LibTorch for Windows
(MSVC build, Release) MATCHING the installed torch (version + CUDA tag).

Usage:
  $env:LIBTORCH = "C:\path\libtorch"
  .\build.ps1
  # or:  .\build.ps1 -Libtorch C:\path\libtorch -Syzygy OFF

What it does:
  1. cmake configure + build (Release) of the engine in engine_cpp\build
  2. normalizes the exe into engine_cpp\build\selfplay_engine.exe (the Visual
     Studio generator would put it in build\Release\, but conductor.py looks
     for it in build\)
  3. copies the LibTorch DLLs next to the exe (no rpath on Windows: the DLLs
     must be next to the exe or on PATH)
#>
param(
    [string]$Libtorch = $env:LIBTORCH,
    [ValidateSet("ON", "OFF")][string]$Syzygy = "OFF"
)
$ErrorActionPreference = "Stop"

$root   = $PSScriptRoot
$engine = Join-Path $root "engine_cpp"
$build  = Join-Path $engine "build"

if ([string]::IsNullOrWhiteSpace($Libtorch)) {
    throw "Set LibTorch:  `$env:LIBTORCH = 'C:\path\libtorch'   or   .\build.ps1 -Libtorch C:\path\libtorch"
}
if (-not (Test-Path (Join-Path $Libtorch "share\cmake\Torch"))) {
    throw "LIBTORCH='$Libtorch' does not contain 'share\cmake\Torch' (wrong path, LibTorch not extracted, or a version without CMake)."
}

# cmake writes logs/warnings to stderr: under redirection (preflight uses *>>) PowerShell 5.1
# wraps them as an ErrorRecord, and with ErrorActionPreference='Stop' they get promoted to a
# FATAL error even if cmake exits 0 (which is why "build.ps1 alone" works but "preflight" doesn't).
# We rely on $LASTEXITCODE instead, then restore "Stop" after the build.
$ErrorActionPreference = "Continue"
Write-Host "== Configure (cmake, MSVC) ==" -ForegroundColor Cyan
cmake -B $build -S $engine -DWITH_LIBTORCH=ON -DWITH_SYZYGY=OFF -DWITH_INFER_OPT=ON `
      -DCMAKE_PREFIX_PATH="$Libtorch" -DCMAKE_BUILD_TYPE=Release
if ($LASTEXITCODE -ne 0) { throw "cmake configure failed (Visual Studio + C++ workload installed? CMake on PATH?)." }

Write-Host "== Build (Release) ==" -ForegroundColor Cyan
cmake --build $build --config Release -j
if ($LASTEXITCODE -ne 0) { throw "build failed - see the output above." }
$ErrorActionPreference = "Stop"

# Normalize the exe location.
$exe = Get-ChildItem -Path $build -Recurse -Filter "selfplay_engine.exe" | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $exe) { throw "selfplay_engine.exe not found after the build." }
$target = Join-Path $build "selfplay_engine.exe"
if ($exe.FullName -ne $target) { Copy-Item $exe.FullName $target -Force }
Write-Host "exe -> $target"

# Copy the LibTorch DLLs next to the exe (runtime).
$libdir = Join-Path $Libtorch "lib"
if (Test-Path $libdir) {
    Copy-Item (Join-Path $libdir "*.dll") $build -Force
    $rel = Join-Path $build "Release"
    if (Test-Path $rel) { Copy-Item (Join-Path $libdir "*.dll") $rel -Force }
    Write-Host "LibTorch DLLs copied to $build (and Release\ if present)"
} else {
    Write-Warning "Folder '$libdir' not found: make sure the LibTorch DLLs are on PATH, otherwise the exe won't start."
}

Write-Host ""
Write-Host "BUILD OK." -ForegroundColor Green
Write-Host "Next: from the project folder ->  python conductor.py"
