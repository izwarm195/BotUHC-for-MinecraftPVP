# Start the local sequence-policy server (default port 25598) used by pvprecorder's auto-battle
# and by the pvpbot mod. Keep this window open while the bot plays.
param(
    [string]$Ckpt = 'runs/seq_all_M4_v17.pt',
    [string]$ClassWeights = 'runs/seq_all_M4_v17.cw.json',
    [int]$Port = 25598,
    [string]$Device = 'cpu',
    [string]$LogObs = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$cmdArgs = @('-u', '-m', 'seq.play_bot', '--ckpt', $Ckpt, '--class-weights', $ClassWeights,
             '--port', "$Port", '--device', $Device)
if ($LogObs) { $cmdArgs += @('--log-obs', $LogObs) }
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3.13 @cmdArgs
} else {
    & python @cmdArgs
}
