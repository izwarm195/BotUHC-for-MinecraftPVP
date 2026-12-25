param(
    [int[]]$WaitPid = @(29432, 48440),
    [string]$TargetJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\pvpbot1211-0.0.15-pvp1211.jar',
    [string]$TempJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\pvpbot1211-0.0.15-pvp1211.jar.tmp',
    [string]$Log = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\tools\deploy\deploy_bridgeplace.log'
)

$ErrorActionPreference = 'Stop'
function Write-Log([string]$msg) {
    "$(Get-Date -Format o) $msg" | Add-Content -LiteralPath $Log -Encoding UTF8
}

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class DeployBridgePlace {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool MoveFileEx(string lpExistingFileName, string lpNewFileName, uint dwFlags);
}
'@

Write-Log "waiting for current game processes to exit: $($WaitPid -join ', ')"
while ($true) {
    $alive = @($WaitPid | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Milliseconds 200
}
Write-Log 'game process exited; swapping in the new jar'

$tmp = $TempJar
$target = $TargetJar
for ($i = 1; $i -le 100; $i++) {
    try {
        if (-not (Test-Path -LiteralPath $tmp)) { Write-Log 'ERROR: temp jar missing'; exit 1 }
        $ok = [DeployBridgePlace]::MoveFileEx($tmp, $target, 1 -bor 8)
        if ($ok) {
            $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
            Write-Log "DEPLOYED attempt=$i sha256=$hash"
            exit 0
        }
        $err = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        Write-Log "attempt=$i MoveFileEx failed err=$err"
    } catch {
        Write-Log "attempt=$i error=$($_.Exception.Message)"
    }
    Start-Sleep -Milliseconds 200
}
Write-Log 'DEPLOY FAILED after 100 attempts'
exit 1
