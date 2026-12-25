param(
    [string]$BuiltJar = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\bot\build\libs\pvpbot1211-0.0.15-pvp1211.jar',
    [string]$TargetJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\pvpbot1211-0.0.15-pvp1211.jar',
    [int]$WaitPid = 33148
)

$ErrorActionPreference = 'Stop'
$log = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\tools\deploy\deploy_shieldstun1211.log'
function Write-Log([string]$msg) {
    "$(Get-Date -Format o) $msg" | Add-Content -LiteralPath $log -Encoding UTF8
}

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class DeployMoveShield1211 {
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
Start-Sleep -Milliseconds 800

$hashBuilt = (Get-FileHash -LiteralPath $BuiltJar -Algorithm SHA256).Hash
$bak = "$TargetJar.bak-20261219-pre-shieldstun1211"
$temp = "$TargetJar.tmp"
for ($i = 1; $i -le 120; $i++) {
    try {
        if ((Test-Path -LiteralPath $TargetJar) -and ((Get-FileHash -LiteralPath $TargetJar -Algorithm SHA256).Hash -ne $hashBuilt)) {
            if (-not (Test-Path -LiteralPath $bak)) {
                Copy-Item -LiteralPath $TargetJar -Destination $bak -Force
            }
        }
        Copy-Item -LiteralPath $BuiltJar -Destination $temp -Force
        $hashTemp = (Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash
        if ($hashTemp -ne $hashBuilt) { throw 'hash mismatch after copy' }
        $ok = [DeployMoveShield1211]::MoveFileEx($temp, $TargetJar, 1 -bor 8)
        if ($ok) {
            $hashFinal = (Get-FileHash -LiteralPath $TargetJar -Algorithm SHA256).Hash
            Write-Log "DEPLOYED attempt=$i hash_match=$($hashFinal -eq $hashBuilt) sha256=$hashFinal"
            exit 0
        }
        $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        Write-Log "attempt=$i MoveFileEx failed err=$err"
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    } catch {
        Write-Log "attempt=$i error=$($_.Exception.Message)"
        Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}
Write-Log 'DEPLOY FAILED after 120 attempts'
exit 1
