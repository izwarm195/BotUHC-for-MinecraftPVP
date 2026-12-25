param(
    [string]$BuiltJar = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\bot\build\libs\pvpbot1211-0.0.15-pvp1211.jar',
    [string]$TargetJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\pvpbot1211-0.0.15-pvp1211.jar',
    [string]$ShieldStunJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\shieldstun-0.1.5+1.21.11.jar',
    [int]$WaitPid = 47056
)

$ErrorActionPreference = 'Stop'
$log = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\tools\deploy\deploy_shieldstun_full.log'
function Write-Log([string]$msg) {
    "$(Get-Date -Format o) $msg" | Add-Content -LiteralPath $log -Encoding UTF8
}

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class DeployMoveShieldStun {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool MoveFileEx(string lpExistingFileName, string lpNewFileName, uint dwFlags);
}
'@

Write-Log "waiting for game process $WaitPid to exit"
while ($true) {
    $p = Get-Process -Id $WaitPid -ErrorAction SilentlyContinue
    if (-not $p) { break }
    Start-Sleep -Milliseconds 500
}
Write-Log 'game process exited; waiting for file handles to close'
Start-Sleep -Milliseconds 1000

# 1) swap in the pvpbot build that now implements shield stun for real and fake players
$hashBuilt = (Get-FileHash -LiteralPath $BuiltJar -Algorithm SHA256).Hash
$bak = "$TargetJar.bak-20261217-pre-full-shieldstun"
$temp = "$TargetJar.tmp"
for ($i = 1; $i -le 60; $i++) {
    try {
        if ((Test-Path -LiteralPath $TargetJar) -and ((Get-FileHash -LiteralPath $TargetJar -Algorithm SHA256).Hash -ne $hashBuilt)) {
            if (-not (Test-Path -LiteralPath $bak)) {
                Copy-Item -LiteralPath $TargetJar -Destination $bak -Force
            }
        }
        Copy-Item -LiteralPath $BuiltJar -Destination $temp -Force
        $hashTemp = (Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash
        if ($hashTemp -ne $hashBuilt) { throw 'hash mismatch after copy' }
        $ok = [DeployMoveShieldStun]::MoveFileEx($temp, $TargetJar, 1 -bor 8)
        if ($ok) {
            $hashFinal = (Get-FileHash -LiteralPath $TargetJar -Algorithm SHA256).Hash
            Write-Log "DEPLOYED pvpbot attempt=$i hash_match=$($hashFinal -eq $hashBuilt) sha256=$hashFinal"
            break
        }
        $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        Write-Log "pvpbot attempt=$i MoveFileEx failed err=$err"
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Log "pvpbot attempt=$i error=$($_.Exception.Message)"
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

# 2) the external Shield Stun jar skips axe shield disabling during i-frames and does not cover fake players;
#    pvpbot now supplies the full implementation, so keep the external jar from loading.
if (Test-Path -LiteralPath $ShieldStunJar) {
    $disabled = "$ShieldStunJar.disabled"
    $renamed = $false
    for ($i = 1; $i -le 30; $i++) {
        try {
            if (Test-Path -LiteralPath $disabled) { Remove-Item -LiteralPath $disabled -Force -ErrorAction SilentlyContinue }
            Move-Item -LiteralPath $ShieldStunJar -Destination $disabled -Force
            Write-Log "DISABLED external shieldstun -> $disabled"
            $renamed = $true
            break
        } catch {
            Write-Log "disable shieldstun attempt=$i error=$($_.Exception.Message)"
            Start-Sleep -Seconds 1
        }
    }
    if (-not $renamed) { Write-Log 'WARNING: could not disable external shieldstun jar' }
} else {
    Write-Log 'external shieldstun jar not present (already disabled?)'
}
Write-Log 'done'
exit 0
