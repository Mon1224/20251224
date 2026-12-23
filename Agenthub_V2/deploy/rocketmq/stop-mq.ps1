$ErrorActionPreference = 'Continue'

$targets = Get-CimInstance Win32_Process -Filter "Name='java.exe'" |
    Where-Object { $_.CommandLine -match 'rocketmq' -and $_.CommandLine -match 'D:\\rocketmq' }

if (-not $targets) {
    Write-Output 'No RocketMQ java process found'
    exit 0
}

foreach ($p in $targets) {
    Write-Output "Stopping PID $($p.ProcessId)"
    Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Write-Output 'RocketMQ stopped'
