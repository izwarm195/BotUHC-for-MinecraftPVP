param(
    [string]$BuiltJar = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\mods\recorder\build\libs\pvprecorder-0.1.0.jar',
    [string]$TargetJar = 'D:\.minecraft\versions\1.21.11-Fabric\mods\pvprecorder-0.1.0.jar',
    [int[]]$WaitPids = @(39872, 29132)
)

$ErrorActionPreference = 'Stop'
$log = 'D:\.minecraft\.research\BotUHC-for-MinecraftPVP\tools\deploy\deploy_when_closed.log'
function Write-Log([string]$msg) {
    "$(Get-Date -Format o) $msg" | Add-Content -LiteralPath $log -Encoding UTF8
}

Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class DeployMove {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool MoveFileEx(string lpExistingFileName, string lpNewFileName, uint dwFlags);
}
'@

Write-Log "waiting for game processes: $($WaitPids -join ',')"
while ($true) {
    $alive = @()
    foreach ($id in $WaitPids) {
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        if ($p) { $alive += $id }
    }
    if ($alive.Count -eq 0) { break }
    Start-Sleep -Milliseconds 500
}
Write-Log 'game processes exited; waiting for handles to close'
Start-Sleep -Milliseconds 800

$temp = "$TargetJar.tmp"
$hashBuilt = (Get-FileHash -LiteralPath $BuiltJar -Algorithm SHA256).Hash
for ($i = 1; $i -le 60; $i++) {
    try {
        Copy-Item -LiteralPath $BuiltJar -Destination $temp -Force
        $hashTemp = (Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash
        if ($hashTemp -ne $hashBuilt) { throw 'hash mismatch after copy' }
        $ok = [DeployMove]::MoveFileEx($temp, $TargetJar, 1 -bor 8)
        if ($ok) {
            $hashFinal = (Get-FileHash -LiteralPath $TargetJar -Algorithm SHA256).Hash
            Write-Log "DEPLOYED attempt=$i hash_match=$($hashFinal -eq $hashBuilt)"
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
Write-Log 'DEPLOY FAILED after 60 attempts'
exit 1
