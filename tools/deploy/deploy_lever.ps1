param(
    [int]$WaitPid = 46688
)

$ErrorActionPreference = 'Stop'
$log = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\tools\deploy\deploy_lever.log'
function Write-Log([string]$msg) {
    "$(Get-Date -Format o) $msg" | Add-Content -LiteralPath $log -Encoding UTF8
}

$mods = 'D:\.minecraft\versions\1.21.11-Fabric\mods'
$items = @(
    @{ Src = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\recorder\build\libs\pvprecorder-0.1.0.jar'; Tgt = (Join-Path $mods 'pvprecorder-0.1.0.jar'); Bak = (Join-Path $mods 'pvprecorder-0.1.0.jar.bak-20261217-pre-lever') },
    @{ Src = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\bot\build\libs\pvpbot1211-0.0.15-pvp1211.jar'; Tgt = (Join-Path $mods 'pvpbot1211-0.0.15-pvp1211.jar'); Bak = (Join-Path $mods 'pvpbot1211-0.0.15-pvp1211.jar.bak-20261217-pre-skinfix') }
)

Write-Log "waiting for game process $WaitPid to exit"
while ($true) {
    $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    if (-not $p) { break }
    Start-Sleep -Milliseconds 500
}
Write-Log 'game process exited; waiting for file handles to close'
Start-Sleep -Milliseconds 1000

foreach ($it in $items) {
    $name = Split-Path $it.Tgt -Leaf
    try {
        if (-not (Test-Path -LiteralPath $it.Bak)) {
            Copy-Item -LiteralPath $it.Tgt -Destination $it.Bak -Force
        }
        $hSrc = (Get-FileHash -LiteralPath $it.Src -Algorithm SHA256).Hash
        Copy-Item -LiteralPath $it.Src -Destination $it.Tgt -Force
        $hFin = (Get-FileHash -LiteralPath $it.Tgt -Algorithm SHA256).Hash
        if ($hFin -ne $hSrc) {
            Write-Log "FAILED $name hash mismatch after copy"
        } else {
            Write-Log "DEPLOYED $name sha256=$hFin size=$((Get-Item -LiteralPath $it.Tgt).Length)"
        }
    } catch {
        Write-Log "FAILED $name error=$($_.Exception.Message)"
    }
}
Write-Log 'done'
