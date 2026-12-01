$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Run .\setup_environment.ps1 first."
}

$sourceYaml = Join-Path $PSScriptRoot "datasets\source\insulator_data\detect\data.yaml"
$preparedYaml = Join-Path $PSScriptRoot "datasets\broken_insulator_yolo\data.yaml"

& $python ".\scripts\download_insulator_data.py"

if (-not (Test-Path -LiteralPath $sourceYaml)) {
    & $python ".\scripts\extract_insulator_data.py"
}

if (-not (Test-Path -LiteralPath $preparedYaml)) {
    & $python ".\scripts\prepare_insulator_damage.py"
}

& $python ".\scripts\audit_dataset.py"
