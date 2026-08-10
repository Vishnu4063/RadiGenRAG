Write-Host "=== RadiGenRAG: Phase 1 Setup (Python 3.9) ===" -ForegroundColor Cyan

# 1. Directory Structure Creation
Write-Host "Creating directory structure..."
$dirs = @(
    "backend/app/api",
    "backend/app/core",
    "backend/app/models",
    "backend/app/services",
    "backend/tests",
    "data/raw",
    "data/processed",
    "data/output_saliency",
    "models/classical",
    "models/deep",
    "vector_store"
)
foreach ($dir in $dirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
        Write-Host "  Created $dir" -ForegroundColor Green
    }
}

# 2. Virtual Environment Setup
if (-not (Test-Path "venv")) {
    Write-Host "Initializing virtual environment (venv) with Python 3.9..."
    py -3.9 -m venv venv
}

# Get paths
$VenvPython = Join-Path (Get-Location) "venv\Scripts\python.exe"
$VenvPip = Join-Path (Get-Location) "venv\Scripts\pip.exe"

# 3. Upgrade pip and build tools
Write-Host "Upgrading pip and installing build pre-requisites..."
& $VenvPython -m pip install --upgrade pip
& $VenvPip install setuptools wheel versioneer numpy

# 4. Install PyRadiomics
Write-Host "Installing PyRadiomics..."
& $VenvPip install pyradiomics

# 5. Install requirements.txt
Write-Host "Installing backend packages..."
& $VenvPip install -r requirements.txt

# 6. Download and cache the offline embedding model (all-MiniLM-L6-v2)
Write-Host "Caching pre-trained offline embedding model (all-MiniLM-L6-v2)..."
& $VenvPython -c "
from sentence_transformers import SentenceTransformer
print('Loading model...')
model = SentenceTransformer('all-MiniLM-L6-v2')
print('Offline embedding model all-MiniLM-L6-v2 cached successfully!')
"

Write-Host "=== Setup Completed Successfully! ===" -ForegroundColor Green
