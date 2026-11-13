# ==============================================================================
# AI-Based Smart Surveillance System - One-Click Launcher
# Launches the integrated multi-modal AI surveillance application & live dashboard
# ==============================================================================

$Host.UI.RawUI.WindowTitle = "AI Smart Surveillance System - Console"
Clear-Host

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "   AI-BASED SMART SURVEILLANCE SYSTEM" -ForegroundColor Yellow
Write-Host "   Real-Time Violence & Gun Detection with Contextual Pose Validation" -ForegroundColor White
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

$ProjectRoot = "P:\AI-Smart-Surveillance"
if (-Not (Test-Path $ProjectRoot)) {
    $ProjectRoot = Get-Location
}
Set-Location $ProjectRoot

# 1. Check Python Virtual Environment
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-Not (Test-Path $VenvPython)) {
    Write-Host "[ERROR] Virtual environment not found at: $VenvPython" -ForegroundColor Red
    Write-Host "Please ensure the .venv is installed." -ForegroundColor Red
    Pause
    Exit 1
}
Write-Host "[OK] Using Python environment: $VenvPython" -ForegroundColor Green

# 2. Check Model Checkpoints
Write-Host "[INFO] Validating production model checkpoints..." -ForegroundColor Gray
$Checkpoints = @(
    "training\yolov10n_youtube_gdd_100\weights\best.pt",
    "yolov8n-pose.pt",
    "models\zero_dce\zero_dce.pth",
    "models\violence\spatiotemporal_ssm_best.pt"
)

$AllFound = $true
foreach ($ckpt in $Checkpoints) {
    $fullPath = Join-Path $ProjectRoot $ckpt
    if (Test-Path $fullPath) {
        Write-Host "  [FOUND] $ckpt" -ForegroundColor Green
    } else {
        Write-Host "  [MISSING] $ckpt" -ForegroundColor Red
        $AllFound = $false
    }
}

if (-Not $AllFound) {
    Write-Host "[WARNING] One or more checkpoints are missing. System may use fallback mode." -ForegroundColor Yellow
}

# 3. Launch Streamlit Application
Write-Host ""
Write-Host "[INFO] Starting AI Smart Surveillance Dashboard on http://localhost:8501" -ForegroundColor Cyan
Write-Host "[INFO] Press Ctrl+C in this terminal to stop the application." -ForegroundColor Gray
Write-Host ""

& $VenvPython -m streamlit run (Join-Path $ProjectRoot "dashboard\app.py") --server.port 8501 --server.headless false

