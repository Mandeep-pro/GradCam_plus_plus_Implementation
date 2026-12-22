
$ErrorActionPreference = "Stop"

Write-Host "`n==================================" -ForegroundColor Cyan
Write-Host " GRAD-CAM++ MASTER DEMONSTRATION"
Write-Host "==================================" -ForegroundColor Cyan

# Activate virtual environment
Write-Host "`n[1/6] Activating environment..."
& ".\venv\Scripts\Activate.ps1"

function Run-Step {
    param(
        [string]$Title,
        [string]$Script
    )

    Write-Host "`n==================================" -ForegroundColor Cyan
    Write-Host $Title -ForegroundColor Yellow
    Write-Host "==================================" -ForegroundColor Cyan

    python $Script

    if ($LASTEXITCODE -ne 0) {
        throw "Execution failed: $Script"
    }
}

# Dataset test
Run-Step "STEP 1: DATASET TEST" "test_dataset.py"

# Model test
Run-Step "STEP 2: VGG16 MODEL TEST" "test_model.py"

# Generate Grad-CAM++ heatmaps
Run-Step "STEP 3: GENERATE HEATMAPS" "test_gradcam.py"

# Classification evaluation
Run-Step "STEP 4: CLASSIFICATION EVALUATION" "evaluate_classifier.py"

# Localization evaluation
Run-Step "STEP 5: GRAD-CAM++ LOCALIZATION EVALUATION" "evaluate_gradcam.py"

Write-Host "`n==================================" -ForegroundColor Green
Write-Host " DEMONSTRATION COMPLETED!"
Write-Host "==================================" -ForegroundColor Green

# Open generated visualizations
if (Test-Path "outputs\gradcam") {
    explorer.exe "outputs\gradcam"
}

Write-Host "`nAll demonstration steps completed." -ForegroundColor Green
