# Amin AI - Windows 10 setup
# Run by double-clicking setup-windows.bat, or:
#   powershell -ExecutionPolicy Bypass -File scripts\setup-windows.ps1

param(
    [switch]$Cpu,
    [string]$Profile = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "==> $Text" -ForegroundColor Cyan
}

function Fail([string]$Text) {
    Write-Host ""
    Write-Host "ERROR: $Text" -ForegroundColor Red
    Write-Host ""
    Read-Host "Press Enter to close"
    exit 1
}

Write-Host ""
Write-Host "  Amin AI - Stage 1 setup" -ForegroundColor Yellow
Write-Host "  This will download the local model and runtime (about 1.2 GB)." -ForegroundColor Gray
Write-Host ""

# --- 1. Python ---------------------------------------------------------------
Write-Step "Checking Python (3.10 or newer is required)"

$pyCommand = Get-Command py -ErrorAction SilentlyContinue
if ($pyCommand) {
    $pyExe = $pyCommand.Source
    $pyPrefix = @("-3")
} else {
    $pyCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyCommand) {
        Fail "Python was not found. Install Python 3.11 from python.org and tick 'Add python.exe to PATH', then run setup again."
    }
    $pyExe = $pyCommand.Source
    $pyPrefix = @()
}

function Invoke-Python([string[]]$Arguments) {
    & $pyExe @($pyPrefix + $Arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed: $($Arguments -join ' ')"
    }
}

$pyVersion = (& $pyExe @($pyPrefix + @("-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"))).Trim()
if ([version]$pyVersion -lt [version]"3.10") {
    Fail "Python $pyVersion is too old. Install Python 3.11 from python.org, then run setup again."
}
Write-Host "Python $pyVersion found." -ForegroundColor Green

# --- 2. Virtual environment --------------------------------------------------
Write-Step "Creating the local Python environment"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Python @("-m", "venv", ".venv")
}
$venvPython = Join-Path $Root ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { Fail "Could not upgrade pip. Check your internet connection." }
& $venvPython -m pip install -e . --quiet
if ($LASTEXITCODE -ne 0) { Fail "Could not install Amin's Python dependencies." }
Write-Host "Python environment ready." -ForegroundColor Green

# --- 3. Model ---------------------------------------------------------------
Write-Step "Downloading the language model (about 1.1 GB, one time)"
$modelArgs = @("scripts\download_model.py")
if ($Profile) { $modelArgs += @("--profile", $Profile) }
& $venvPython @modelArgs
if ($LASTEXITCODE -ne 0) { Fail "Model download failed. Check your internet connection and run setup again." }

# --- 4. llama.cpp runtime ----------------------------------------------------
$platform = if ($Cpu) { "win-cpu-x64" } else { "win-vulkan-x64" }
$runtimeDir = if ($Cpu) { "runtime\llama-cpu" } else { "runtime\llama-vulkan" }

Write-Step "Downloading the local inference engine ($platform)"
& $venvPython @("scripts\download_runtime.py", "--platform", $platform)
if ($LASTEXITCODE -ne 0) {
    if (-not $Cpu) {
        Write-Host "Vulkan runtime failed. Falling back to CPU..." -ForegroundColor Yellow
        $platform = "win-cpu-x64"
        $runtimeDir = "runtime\llama-cpu"
        & $venvPython @("scripts\download_runtime.py", "--platform", $platform)
    }
    if ($LASTEXITCODE -ne 0) { Fail "Runtime download failed. Check your internet connection and run setup again." }
}

# --- 5. Verify ---------------------------------------------------------------
Write-Step "Verifying files"
& $venvPython @("scripts\smoke_test.py", "--check-only")
if ($LASTEXITCODE -ne 0) { Fail "File verification failed. Run setup again." }

Write-Host ""
Write-Host "  Setup complete." -ForegroundColor Green
Write-Host ""
Write-Host "  To start Amin AI, double-click: run-windows.bat" -ForegroundColor Yellow
if (-not $Cpu) {
    Write-Host "  If the graphics mode fails, double-click run-cpu.bat instead." -ForegroundColor Gray
}
Write-Host ""
Read-Host "Press Enter to close"
