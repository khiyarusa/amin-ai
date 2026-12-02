# Amin AI - Windows 10 launcher
# Double-click run-windows.bat (Vulkan/AMD GPU) or run-cpu.bat (CPU only).
# Press Ctrl+C in this window to stop Amin and the model server.

param(
    [switch]$Cpu,
    [switch]$NoBrowser,
    [int]$Port = 8080,
    [int]$AppPort = 8000,
    [string]$Model = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Fail([string]$Text) {
    Write-Host ""
    Write-Host "ERROR: $Text" -ForegroundColor Red
    Write-Host ""
    exit 1
}

function Quote-Arg([string]$Value) {
    if ($Value -match '\s') { return '"' + $Value + '"' }
    return $Value
}

function Test-PortOpen([int]$Number) {
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $client.Connect("127.0.0.1", $Number)
        return $true
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Fail "Amin is not set up yet. Double-click setup-windows.bat first."
}

if ($Model) {
    $modelPath = $Model
} else {
    $modelPath = Join-Path $Root "models\Qwen3-1.7B-Q4_K_M.gguf"
}
if (-not (Test-Path $modelPath)) {
    $found = Get-ChildItem (Join-Path $Root "models") -Filter "*.gguf" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) {
        $modelPath = $found.FullName
    } else {
        Fail "No model file found in the models folder. Run setup-windows.bat again."
    }
}

if (Test-PortOpen $Port) { Fail "Port $Port is already in use. Close the other program or pass -Port 8081." }
if (Test-PortOpen $AppPort) { Fail "Port $AppPort is already in use. Close the other program or pass -AppPort 8001." }

$backend = if ($Cpu) { "cpu" } else { "vulkan" }
$runtimeSubdir = if ($Cpu) { "runtime\llama-cpu" } else { "runtime\llama-vulkan" }
$runtimeDir = Join-Path $Root $runtimeSubdir
$serverExe = Join-Path $runtimeDir "llama-server.exe"
if (-not (Test-Path $serverExe)) {
    Fail "The $backend runtime is missing. Run setup-windows.bat again, or use run-cpu.bat."
}

$logs = Join-Path $Root "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

function Start-Engine([string]$BackendName) {
    $subdir = if ($BackendName -eq "vulkan") { "runtime\llama-vulkan" } else { "runtime\llama-cpu" }
    $dir = Join-Path $Root $subdir
    $exe = Join-Path $dir "llama-server.exe"
    $errLog = Join-Path $logs "llama-$BackendName.err.log"
    $outLog = Join-Path $logs "llama-$BackendName.out.log"

    $serverArgs = @(
        "-m", $modelPath,
        "--ctx-size", "4096",
        "--parallel", "1",
        "--threads", "4",
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--no-warmup",
        "--jinja"
    )
    if ($BackendName -eq "vulkan") { $serverArgs += @("--n-gpu-layers", "99") }

    $argLine = (($serverArgs | ForEach-Object { Quote-Arg $_ }) -join " ")
    Write-Host "Starting the $BackendName engine..." -ForegroundColor Gray
    return Start-Process -FilePath $exe -ArgumentList $argLine -WorkingDirectory $dir -PassThru `
        -WindowStyle Hidden -RedirectStandardOutput $outLog -RedirectStandardError $errLog
}

function Wait-Health([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($script:engine.HasExited) { return $false }
        try {
            $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($response.status -eq "ok") { return $true }
        } catch {
            # model is still loading
        }
        Start-Sleep -Seconds 2
    }
    return $false
}

$script:engine = Start-Engine $backend
if (-not (Wait-Health 180)) {
    if (-not $Cpu) {
        Write-Host ""
        Write-Host "Vulkan did not start (the RX 580 driver may not support this build)." -ForegroundColor Yellow
        Write-Host "Falling back to CPU mode..." -ForegroundColor Yellow
        if (-not $script:engine.HasExited) { Stop-Process -Id $script:engine.Id -Force -ErrorAction SilentlyContinue }
        $backend = "cpu"
        $script:engine = Start-Engine "cpu"
        if (-not (Wait-Health 120)) {
            Write-Host "Last engine log lines:" -ForegroundColor Red
            Get-Content (Join-Path $logs "llama-cpu.err.log") -Tail 25 -ErrorAction SilentlyContinue
            Fail "The local engine did not start. Run measure/benchmark or check logs in the logs folder."
        }
    } else {
        Write-Host "Last engine log lines:" -ForegroundColor Red
        Get-Content (Join-Path $logs "llama-cpu.err.log") -Tail 25 -ErrorAction SilentlyContinue
        Fail "The local engine did not start. See logs in the logs folder."
    }
}

$env:LLAMA_BASE_URL = "http://127.0.0.1:$Port"
$env:AMIN_BACKEND = $backend
$env:AMIN_MODEL_DISPLAY = "Amin AI 0.2"

Write-Host "Engine ready on port $Port ($backend)." -ForegroundColor Green
Write-Host "Starting the Amin web interface..." -ForegroundColor Gray

$appOut = Join-Path $logs "app.out.log"
$appErr = Join-Path $logs "app.err.log"
$appArgs = @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "$AppPort")
$app = Start-Process -FilePath $venvPython -ArgumentList $appArgs -WorkingDirectory $Root -PassThru `
    -WindowStyle Hidden -RedirectStandardOutput $appOut -RedirectStandardError $appErr

function Wait-App([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        if ($app.HasExited) { return $false }
        try {
            $response = Invoke-WebRequest -Uri "http://127.0.0.1:$AppPort/api/health" -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) { return $true }
        } catch {
            # app is still starting
        }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

try {
    if (-not (Wait-App 60)) {
        Write-Host "App log:" -ForegroundColor Red
        Get-Content $appErr -Tail 30 -ErrorAction SilentlyContinue
        Fail "The web interface did not start. See logs\app.err.log."
    }

    $url = "http://127.0.0.1:$AppPort"
    Write-Host ""
    Write-Host "  Amin AI is running: $url" -ForegroundColor Green
    Write-Host "  Keep this window open. Press Ctrl+C to stop." -ForegroundColor Gray
    Write-Host ""

    if (-not $NoBrowser) { Start-Process $url }

    Wait-Process -Id $app.Id
} finally {
    Write-Host ""
    Write-Host "Stopping Amin..." -ForegroundColor Gray
    if ($app -and -not $app.HasExited) { Stop-Process -Id $app.Id -Force -ErrorAction SilentlyContinue }
    if ($script:engine -and -not $script:engine.HasExited) { Stop-Process -Id $script:engine.Id -Force -ErrorAction SilentlyContinue }
}
