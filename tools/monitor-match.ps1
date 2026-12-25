# Watches pvprecorder status.json + Minecraft latest.log + records dir for one full match cycle.
# Writes timestamped events to monitor-events.log, exits after a complete auto-record cycle or timeout.
param(
    [int]$TimeoutMinutes = 30,
    [string]$GameDir = 'D:\.minecraft\versions\1.21.11-Fabric'
)
$ErrorActionPreference = 'Stop'
$statusPath = Join-Path $GameDir 'pvprecorder\status.json'
$recordsDir = Join-Path $GameDir 'pvprecorder\records'
$logPath = Join-Path $GameDir 'logs\latest.log'
$outPath = 'D:\.minecraft\monitor-events.log'
$utf8 = New-Object System.Text.UTF8Encoding($false)

function Write-Event([string]$tag, [string]$msg) {
    $line = '{0} [{1}] {2}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss.fff'), $tag, $msg
    [System.IO.File]::AppendAllText($outPath, $line + "`n", $utf8)
}

# reset event file
[System.IO.File]::WriteAllText($outPath, '', $utf8)

$prevStatus = ''
$prevLogLen = 0
if (Test-Path $logPath) { $prevLogLen = (Get-Item $logPath).Length }
$prevFiles = @{}
if (Test-Path $recordsDir) {
    Get-ChildItem $recordsDir -File | ForEach-Object { $prevFiles[$_.Name] = $true }
}

Write-Event 'MON' "monitor started; status=$((Get-Content $statusPath -Raw -Encoding UTF8).Trim())"
$deadline = (Get-Date).AddMinutes($TimeoutMinutes)
$sawRecording = $false
$sawStop = $false
$stoppedAt = $null

while ((Get-Date) -lt $deadline) {
    # --- status.json ---
    try {
        $st = (Get-Content $statusPath -Raw -Encoding UTF8)
        if ($st -ne $prevStatus) {
            $prevStatus = $st
            Write-Event 'STATUS' $st.Trim()
            $obj = $st | ConvertFrom-Json
            if ($obj.recording -eq $true) { $sawRecording = $true }
            elseif ($obj.recording -eq $false -and $sawRecording -and $null -eq $stoppedAt) {
                $stoppedAt = Get-Date
                $sawStop = $true
            }
        }
    } catch { Write-Event 'ERR' "status read failed: $_" }

    # --- new records ---
    try {
        if (Test-Path $recordsDir) {
            Get-ChildItem $recordsDir -File | Where-Object { -not $prevFiles.ContainsKey($_.Name) } | ForEach-Object {
                $prevFiles[$_.Name] = $true
                Write-Event 'FILE' "$($_.Name) size=$($_.Length)"
            }
        }
    } catch { Write-Event 'ERR' "records scan failed: $_" }

    # --- new log lines of interest ---
    try {
        if (Test-Path $logPath) {
            $fs = [System.IO.File]::Open($logPath, 'Open', 'Read', 'ReadWrite')
            try {
                if ($fs.Length -gt $prevLogLen) {
                    $null = $fs.Seek($prevLogLen, 'Begin')
                    $buf = New-Object byte[] ($fs.Length - $prevLogLen)
                    $read = 0
                    while ($read -lt $buf.Length) {
                        $n = $fs.Read($buf, $read, $buf.Length - $read)
                        if ($n -le 0) { break }
                        $read += $n
                    }
                    $prevLogLen = $fs.Length
                    $text = $utf8.GetString($buf, 0, $read)
                    foreach ($line in ($text -split "`n")) {
                        if ($line -match 'pvprecorder|比赛开始|比赛结束|对局结束|匹配成功|胜利者|比赛时长') {
                            Write-Event 'LOG' $line.TrimEnd("`r")
                        }
                    }
                }
            } finally { $fs.Dispose() }
        }
    } catch { Write-Event 'ERR' "log read failed: $_" }

    if ($sawStop -and ((Get-Date) - $stoppedAt).TotalSeconds -ge 5) {
        Write-Event 'MON' 'full cycle observed, monitor exiting'
        break
    }
    Start-Sleep -Milliseconds 200
}
if (-not $sawStop) { Write-Event 'MON' 'timeout or exit without full cycle' }
Write-Output "monitor finished: sawRecording=$sawRecording sawStop=$sawStop events=$outPath"
