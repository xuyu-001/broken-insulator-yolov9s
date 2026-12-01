$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python environment not found: $python"
}
$model = Join-Path $PSScriptRoot "weights\broken_insulator_yolov9s_optimized.pt"
if (-not (Test-Path -LiteralPath $model)) {
    throw "Final model not found: $model"
}
& $python ".\scripts\predict.py" @args
exit $LASTEXITCODE
