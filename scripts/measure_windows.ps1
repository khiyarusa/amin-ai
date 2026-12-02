# Amin AI - measure RAM, GPU memory and generation speed on Windows.
# Start Amin first (run-windows.bat), then in a second PowerShell window:
#   powershell -ExecutionPolicy Bypass -File scripts\measure_windows.ps1
# Use -Port 8080 (default) and -Requests 5.

param(
    [int]$Port = 8080,
    [int]$Requests = 5,
    [int]$MaxTokens = 128
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

$engine = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
if (-not $engine) {
    Write-Host "llama-server is not running. Start Amin with run-windows.bat first." -ForegroundColor Red
    exit 1
}

function Get-EngineMemoryMB {
    $procs = Get-Process -Name "llama-server" -ErrorAction SilentlyContinue
    if (-not $procs) { return $null }
    return [math]::Round((($procs | Measure-Object WorkingSet64 -Sum).Sum) / 1MB, 0)
}

function Get-GpuDedicatedMB {
    try {
        $counter = Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -SampleInterval 1 -MaxSamples 1 -ErrorAction Stop
        $sum = ($counter.CounterSamples | Measure-Object CookedValue -Sum).Sum
        return [math]::Round($sum / 1MB, 0)
    } catch {
        return $null
    }
}

$body = @{
    messages = @(
        @{ role = "system"; content = "تو امین هستی، دستیار فارسی‌زبان. کوتاه پاسخ بده." },
        @{ role = "user"; content = "فتوسنتز را در سه جمله توضیح بده." }
    )
    max_tokens = $MaxTokens
    temperature = 0.7
    top_p = 0.8
    top_k = 20
    stream = $false
    chat_template_kwargs = @{ enable_thinking = $false }
} | ConvertTo-Json -Depth 6
$bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($body)

Write-Host "Measuring $Requests requests against port $Port…" -ForegroundColor Cyan
$samples = @()
$speeds = @()

for ($i = 1; $i -le $Requests; $i++) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    try {
        $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/chat/completions" `
            -Method Post -ContentType "application/json; charset=utf-8" -Body $bodyBytes -TimeoutSec 300
    } catch {
        Write-Host "Request $i failed: $($_.Exception.Message)" -ForegroundColor Red
        break
    }
    $sw.Stop()

    $ram = Get-EngineMemoryMB
    $gpu = Get-GpuDedicatedMB
    $tok = $response.usage.completion_tokens
    $tps = $response.timings.predicted_per_second
    if ($tps) { $speeds += [double]$tps }

    $samples += [pscustomobject]@{
        request = $i
        seconds = [math]::Round($sw.Elapsed.TotalSeconds, 2)
        completion_tokens = $tok
        tokens_per_second = [math]::Round([double]$tps, 1)
        engine_ram_mb = $ram
        gpu_dedicated_mb = $gpu
    }
    Write-Host ("  [{0}/{1}] {2} tok at {3} tok/s | RAM {4} MB | GPU {5} MB" -f `
        $i, $Requests, $tok, [math]::Round([double]$tps, 1), $ram, $gpu)
}

if (-not $samples) {
    Write-Host "No successful requests." -ForegroundColor Red
    exit 1
}

$peakRam = ($samples | Measure-Object engine_ram_mb -Maximum).Maximum
$gpuValues = $samples | Where-Object { $null -ne $_.gpu_dedicated_mb }
$peakGpu = if ($gpuValues) { ($gpuValues | Measure-Object gpu_dedicated_mb -Maximum).Maximum } else { $null }
$avgSpeed = if ($speeds) { [math]::Round((($speeds | Measure-Object -Average).Average), 1) } else { 0 }

$summary = [pscustomobject]@{
    date = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    port = $Port
    requests = $samples.Count
    max_tokens_per_request = $MaxTokens
    peak_engine_ram_mb = $peakRam
    peak_gpu_dedicated_mb = $peakGpu
    average_tokens_per_second = $avgSpeed
    note = "GPU value is system-wide dedicated GPU memory (includes desktop), not exclusive to llama-server."
    samples = $samples
}

$outDir = Join-Path $Root "eval\results"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$outFile = Join-Path $outDir ("measure-" + (Get-Date -Format "yyyyMMdd-HHmmss") + ".json")
$summary | ConvertTo-Json -Depth 5 | Set-Content -Path $outFile -Encoding UTF8

Write-Host ""
Write-Host "Peak engine RAM:      $peakRam MB" -ForegroundColor Green
Write-Host "Peak GPU (system):    $peakGpu MB" -ForegroundColor Green
Write-Host "Average generation:   $avgSpeed tok/s" -ForegroundColor Green
Write-Host "Saved to $outFile" -ForegroundColor Gray
