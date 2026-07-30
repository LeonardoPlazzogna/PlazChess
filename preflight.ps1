<#
preflight.ps1 - Native Windows PRE-RUN validation (equivalent of preflight.sh).
Builds everything and runs the tests with a pass/fail outcome, then exits 0
(all green) or 1.

Steps:
  1. Build (build.ps1: MSVC + LibTorch)
  2. Engine selfcheck (perft/MCTS/inference/selfplay/tree-reset/syzygy)
  3. Automatic PARITY CHECK: LibTorch/C++ network == PyTorch (make-or-break)
  4. Syzygy probe (if SYZYGY_PATH)
  5. NPS bench (informational)
  6. Self-play diagnostic (1-2 games, with timeout) - validates the real path
  7. (only with -FullDryRun) conductor dry-run + resume

USAGE:
  $env:LIBTORCH = "C:\path\libtorch"
  .\preflight.ps1
  # options:  -Device cuda|cpu   -ParityTol 1e-2   -FullDryRun
  # if blocked by policy:  powershell -ExecutionPolicy Bypass -File .\preflight.ps1

NOTE: step 7 (conductor) does real training: on Windows torch.compile can be
slow/unstable, so it's OPT-IN (-FullDryRun). The critical path (self-play +
inference under threads) is already validated by step 6.
#>
param(
    [string]$Libtorch = $env:LIBTORCH,
    [string]$Device = "cuda",
    [string]$ParityTol = "1e-2",
    [switch]$FullDryRun
)

$root     = $PSScriptRoot
$engine   = Join-Path $root "engine_cpp"
$build    = Join-Path $engine "build"
$buildRel = Join-Path $build "Release"
$ts       = Get-Date -Format "yyyyMMdd_HHmmss"
$report   = Join-Path $root "preflight_report_$ts.txt"
"" | Out-File -FilePath $report -Encoding UTF8

$script:pass = 0
$script:fail = 0
function Log($m)  { Write-Host $m; $m | Out-File -FilePath $report -Append -Encoding UTF8 }
function Hr($m)   { Log ""; Log ("=" * 60); Log $m; Log ("=" * 60) }
function Ok($m)   { Log "  [PASS] $m"; $script:pass++ }
function Ko($m)   { Log "  [FAIL] $m"; $script:fail++ }

function Find-Exe($name) {
    $p1 = Join-Path $build $name;    if (Test-Path $p1) { return $p1 }
    $p2 = Join-Path $buildRel $name; if (Test-Path $p2) { return $p2 }
    return $null
}

# Runs an exe with a TIMEOUT (seconds). Returns the exit code, or -999 if it timed out.
function Invoke-Timed($file, $argArray, $timeoutSec, $outFile, $workDir) {
    $p = @{ FilePath = $file; ArgumentList = $argArray; NoNewWindow = $true; PassThru = $true;
            RedirectStandardOutput = $outFile; RedirectStandardError = "$outFile.err" }
    if ($workDir) { $p.WorkingDirectory = $workDir }
    $proc = Start-Process @p
    if ($proc.WaitForExit($timeoutSec * 1000)) { return $proc.ExitCode }
    try { $proc.Kill() } catch {}
    return -999
}

Hr "PREFLIGHT (Windows) - $ts"
Log "root=$root  DEVICE=$Device  PARITY_TOL=$ParityTol  FullDryRun=$FullDryRun"

# --- Prerequisites ---
if ([string]::IsNullOrWhiteSpace($Libtorch)) { Log "ERROR: LIBTORCH not set."; exit 1 }
if (-not (Test-Path (Join-Path $Libtorch "share\cmake\Torch"))) { Log "ERROR: LIBTORCH not valid (missing share\cmake\Torch)."; exit 1 }
if (-not (Get-Command cmake  -ErrorAction SilentlyContinue)) { Log "ERROR: cmake not on PATH."; exit 1 }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Log "ERROR: python not on PATH."; exit 1 }
# Put LibTorch DLLs on PATH (all test exes will find them)
$env:PATH = "$Libtorch\lib;$env:PATH"

$WithSz = "OFF"

# =============================================================
# 1. BUILD
# =============================================================
Hr "1. BUILD (MSVC, WITH_LIBTORCH=ON, WITH_SYZYGY=$WithSz)"
try {
    & (Join-Path $root "build.ps1") -Libtorch $Libtorch -Syzygy $WithSz *>> $report
    if ($LASTEXITCODE -ne 0) { throw "exit $LASTEXITCODE" }
    Ok "build completed"
} catch {
    Ko "build FAILED ($_)"
    Hr "PREFLIGHT ABORTED (no point continuing without a build)"
    exit 1
}

# =============================================================
# 2. SELFCHECK
# =============================================================
Hr "2. SELFCHECK (engine/MCTS/inference/selfplay correctness)"
function Run-Check($name) {
    $exe = Find-Exe "$name.exe"
    if (-not $exe) { Ko "$name (exe not found in build\ or build\Release\)"; return }
    $out = (& $exe 2>&1 | Out-String); $rc = $LASTEXITCODE
    $out | Out-File -Append $report
    if ($rc -eq 0 -and $out -cnotmatch "MISMATCH|Segmentation|Assertion") { Ok $name }
    else { Ko "$name (rc=$rc)"; ($out -split "`n" | Select-Object -Last 8) | ForEach-Object { Log $_ } }
}
Run-Check "perft"
Run-Check "mcts_selfcheck"
Run-Check "inference_engine_selfcheck"
Run-Check "selfplay_selfcheck"
Run-Check "tree_reset_regression"
Run-Check "syzygy_selfcheck"

# =============================================================
# 3. PARITY CHECK (make-or-break)
# =============================================================
Hr "3. PARITY CHECK (LibTorch/C++ vs PyTorch, fp32/CPU)"
Push-Location $engine
try {
    & python tools\gen_parity_check_model.py *>> $report
    $parityExe = Find-Exe "parity_check_libtorch.exe"
    if ((Test-Path "test_model_jit.pt") -and $parityExe) {
        $cppOut = Join-Path $env:TEMP "parity_cpp.txt"
        & $parityExe test_model_jit.pt test_input.bin cpu *> $cppOut
        Get-Content $cppOut | Out-File -Append $report
        $pyCode = @'
import os, re, sys
import numpy as np, torch
tol = float(os.environ.get("PARITY_TOL", "1e-2"))
cpp = open(sys.argv[1], encoding="utf-8", errors="ignore").read()
def floats(label):
    m = re.search(re.escape(label) + r".*?=\s*(.*)", cpp)
    if not m: return None
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", m.group(1))]
cf, cd, cv = floats("from_logits"), floats("delta_logits"), floats("value")
if not (cf and cd and cv):
    print("PARITY: could not parse the C++ output"); sys.exit(2)
net = torch.jit.load("test_model_jit.pt").eval()
x = torch.from_numpy(np.fromfile("test_input.bin", dtype=np.float32).reshape(1, -1, 8, 8))
with torch.no_grad():
    fl, dl, v = net(x)
ref = list(fl[0, :5].tolist()) + list(dl[0, 0, :5].tolist()) + [float(v.reshape(-1)[0])]
got = cf[:5] + cd[:5] + cv[:1]
md = max(abs(a - b) for a, b in zip(ref, got))
print("PARITY: max|diff| = %.2e (tol %.0e)" % (md, tol))
sys.exit(0 if md < tol else 1)
'@
        $pyPath = Join-Path $env:TEMP "parity_compare.py"
        $pyCode | Set-Content -Encoding UTF8 $pyPath
        $env:PARITY_TOL = $ParityTol
        $pcmp = (& python $pyPath $cppOut 2>&1 | Out-String); $prc = $LASTEXITCODE
        Log $pcmp.Trim()
        if ($prc -eq 0) { Ok "parity (LibTorch == PyTorch within tolerance)" } else { Ko "parity OUT OF tolerance or unparsable (make-or-break!)" }
    } else { Ko "parity: gen_parity_check_model.py or parity_check_libtorch.exe missing" }
} finally { Pop-Location }

# =============================================================
# 4. SYZYGY probe
# =============================================================
Hr "4. SYZYGY probe (known endgames)"
if ($WithSz -eq "ON" -and (Test-Path $env:SYZYGY_PATH)) {
    $szExe = Find-Exe "syzygy_probe.exe"
    if ($szExe) {
        & $szExe $env:SYZYGY_PATH *>> $report
        if ($LASTEXITCODE -eq 0) { Ok "syzygy_probe" } else { Ko "syzygy_probe" }
    } else { Log "  [skip] syzygy_probe not built." }
} else { Log "  [skip] Syzygy not enabled (SYZYGY_PATH unset or Fathom not vendored)." }

# =============================================================
# 5. NPS BENCH (informational)
# =============================================================
Hr "5. BENCHMARK (NPS + games/hour, to size the run)"
if ($Device -eq "cpu") { Log "  [skip] DEVICE=cpu." }
else {
    $benchExe = Find-Exe "bench.exe"
    $jit = Join-Path $engine "test_model_jit.pt"
    if ($benchExe -and (Test-Path $jit)) {
        Log "--- NPS (network throughput, per batch) ---"
        Log (& $benchExe gpu --weights-jit $jit --device $Device --fp16 true 2>&1 | Out-String)
        Log "--- SELF-PLAY end-to-end (games/hour + estimate for 1M games) ---"
        $spb = Join-Path $env:TEMP "bench_selfplay.txt"
        $cores = [Environment]::ProcessorCount
        $rc = Invoke-Timed $benchExe @("selfplay","--backend","libtorch","--weights-jit",$jit,"--device",$Device,"--fp16","true","--n-games","96","--n-threads","$cores") 900 $spb
        if (Test-Path $spb) { Log ((Get-Content $spb) -join "`n") }
        if ($rc -eq -999) { Log ">>> WARNING: selfplay bench did not finish in 900s (very slow?)." }
    } else { Log "  [skip] bench.exe or test_model_jit.pt missing." }
}

# =============================================================
# 6. Self-play DIAGNOSTIC (real path, with timeout)
# =============================================================
Hr "6. Self-play DIAGNOSTIC (2 games, 300s timeout)"
if ($Device -eq "cpu") { Log "  [skip] DEVICE=cpu." }
else {
    $sp = Find-Exe "selfplay_engine.exe"
    $jit = Join-Path $engine "test_model_jit.pt"
    if ($sp -and (Test-Path $jit)) {
        $spOut = Join-Path $env:TEMP "sp_diag.txt"
        $spArgs = @("--mode","explore","--backend","libtorch","--weights-jit",$jit,
                    "--device",$Device,"--fp16","true","--cycle","1","--n-games","2",
                    "--n-threads","4","--n-simulations","100","--out-dir",(Join-Path $env:TEMP "sp_diag_out"))
        $rc = Invoke-Timed $sp $spArgs 300 $spOut $engine
        if (Test-Path $spOut) { Get-Content $spOut | Out-File -Append $report }
        if ($rc -eq 0)        { Ok "self-play runs (2 games completed)" }
        elseif ($rc -eq -999) { Ko "self-play STALLED/too slow (300s timeout, 0 progress) - check nvidia-smi" }
        else                  { Ko "self-play exited with rc=$rc" }
    } else { Ko "selfplay_engine.exe or test_model_jit.pt missing" }
}

# =============================================================
# 7. Conductor DRY-RUN + RESUME (opt-in: -FullDryRun)
# =============================================================
if ($FullDryRun -and $Device -ne "cpu") {
    Hr "7. Conductor DRY-RUN (3 cycles) + resume - isolated folder"
    Log "  NOTE: does real training; the first cycle can be slow (torch.compile)."
    $dry = Join-Path $env:TEMP ("preflight_dry_" + $ts)
    New-Item -ItemType Directory -Force -Path $dry | Out-Null
    $env:CONDUCTOR_CYCLES = "3"; $env:CONDUCTOR_EXPLORE_GAMES = "20"; $env:CONDUCTOR_ARENA_GAMES = "16"
    $dryOut = Join-Path $env:TEMP "dry.txt"
    $rc = Invoke-Timed "python" @((Join-Path $root "conductor.py")) 2400 $dryOut $dry
    if (Test-Path $dryOut) { Get-Content $dryOut | Out-File -Append $report }
    if ($rc -eq -999) { Ko "conductor: timeout (2400s)" }
    elseif ($rc -ne 0) { Ko "conductor rc=$rc" }
    else {
        Ok "conductor: 3 cycles completed"
        if (Test-Path (Join-Path $dry "weights\best_net_jit.pt")) { Ok "best_net_jit.pt created (promotion)" } else { Ko "best_net_jit.pt missing" }
        $sum = Join-Path $dry "saved_games_pgn\cycle_summary.csv"
        if (Test-Path $sum) { $rows = (Get-Content $sum).Count - 1; if ($rows -eq 3) { Ok "cycle_summary: 3 rows" } else { Ko "cycle_summary: $rows rows" } } else { Ko "cycle_summary missing" }
        # resume
        $env:CONDUCTOR_CYCLES = "5"
        $rc2 = Invoke-Timed "python" @((Join-Path $root "conductor.py")) 2400 "$dryOut.2" $dry
        if (Test-Path "$dryOut.2") { Get-Content "$dryOut.2" | Out-File -Append $report }
        if ((Test-Path "$dryOut.2") -and (Select-String -Path "$dryOut.2" -Pattern "RESUMING from cycle 4" -Quiet)) { Ok "resumed from cycle 4" } else { Ko "no resume from cycle 4" }
    }
    Remove-Item -Recurse -Force $dry -ErrorAction SilentlyContinue
} else {
    Hr "7. Conductor DRY-RUN"
    Log "  [skip] pass -FullDryRun to run the full loop + resume (does training, can be slow)."
}

# =============================================================
# SUMMARY
# =============================================================
Hr "PREFLIGHT SUMMARY"
Log "  PASS = $($script:pass)    FAIL = $($script:fail)"
Log "  report: $report"
if ($script:fail -eq 0) {
    Log ""; Log ">>> PREFLIGHT PASSED - you can start the run (python conductor.py)."
    exit 0
} else {
    Log ""; Log ">>> PREFLIGHT FAILED ($($script:fail) checks) - do NOT start the run until they're all green."
    exit 1
}
