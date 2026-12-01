$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
$dataset = Join-Path $PSScriptRoot "datasets\broken_insulator_yolo\data.yaml"
if (-not (Test-Path -LiteralPath $dataset)) {
    throw "Training data not found. Run .\setup_data.ps1 first."
}
& $python ".\scripts\train.py" @args
exit $LASTEXITCODE
