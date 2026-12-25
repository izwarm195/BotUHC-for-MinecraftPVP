# Start the Python side of the PvP assistant with the existing Python 3.13 + torch.
# Usage: .\singleplayer\run_assistant.ps1 [assistant.py options]
$ErrorActionPreference = "Stop"
$training = Join-Path $PSScriptRoot "..\training"
Set-Location $training
python -u assistant.py @args
exit $LASTEXITCODE
