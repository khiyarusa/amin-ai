# Amin AI - llama.cpp micro-benchmark for Windows.
# Run after setup, while Amin is NOT running:
#   powershell -ExecutionPolicy Bypass -File scripts\benchmark_windows.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\benchmark_windows.ps1 -Cpu

param([switch]$Cpu)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

$runtime = if ($Cpu) { "runtime\llama-cpu" } else { "runtime\llama-vulkan" }
$bench = Join-Path $Root (Join-Path $runtime "llama-bench.exe")
if (-not (Test-Path $bench)) {
    Write-Host "llama-bench.exe not found in $runtime. Run setup-windows.bat first." -ForegroundColor Red
    exit 1
}

$modelPath = Join-Path $Root "models\Qwen3-1.7B-Q4_K_M.gguf"
if (-not (Test-Path $modelPath)) {
    $found = Get-ChildItem (Join-Path $Root "models") -Filter "*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $found) {
        Write-Host "No model file found. Run setup-windows.bat first." -ForegroundColor Red
        exit 1
    }
    $modelPath = $found.FullName
}

$outDir = Join-Path $Root "eval\results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$backendName = if ($Cpu) { "cpu" } else { "vulkan" }
$outFile = Join-Path $outDir "bench-$backendName-$stamp.txt"

Write-Host "Backend: $backendName" -ForegroundColor Cyan
Write-Host "Model:   $modelPath" -ForegroundColor Cyan
Write-Host "Output:  $outFile" -ForegroundColor Gray

$header = @(
    "Amin AI llama.cpp benchmark",
    "date: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
    "backend: $backendName",
    "model: $modelPath",
    "llama.cpp: $(& $bench --version 2>&1 | Select-Object -First 1)",
    ""
)
$header | Set-Content -Path $outFile -Encoding UTF8

Write-Host ""
Write-Host "Devices:" -ForegroundColor Yellow
$devices = & $bench --list-devices 2>&1
$devices | Tee-Object -FilePath $outFile -Append

$benchArgs = @("-m", $modelPath, "-p", "512", "-n", "128", "-t", "4", "-r", "2", "-o", "md")
if (-not $Cpu) { $benchArgs += @("-ngl", "99") }

Write-Host ""
Write-Host "Running prompt-processing (512 tokens) and generation (128 tokens) tests..." -ForegroundColor Yellow
$results = & $bench @benchArgs 2>&1
$code = $LASTEXITCODE
$results | Tee-Object -FilePath $outFile -Append

if ($code -ne 0) {
    Write-Host ""
    Write-Host "Benchmark failed (exit $code). On AMD, try run-cpu / -Cpu to compare CPU speed." -ForegroundColor Red
    exit $code
}

Write-Host ""
Write-Host "Saved to $outFile" -ForegroundColor Green
Write-Host "Note: these are llama.cpp micro-benchmarks, not end-to-end app timings." -ForegroundColor Gray
