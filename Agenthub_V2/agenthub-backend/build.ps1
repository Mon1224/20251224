# AgentHub 后端构建/运行脚本
# 使用项目自带的 JDK 21（Temurin），不依赖全局 JAVA_HOME
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $MyInvocation.MyCommand.Path   # agenthub-backend 目录
$jdk = Get-ChildItem "$root\..\tools" -Directory -Filter 'jdk-21*' -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $jdk) { Write-Error '未找到 tools 目录下的 JDK 21，请先运行 JDK 下载解压步骤' }
$env:JAVA_HOME = $jdk.FullName
Write-Output "JAVA_HOME = $env:JAVA_HOME"
& "$env:JAVA_HOME\bin\java.exe" -version 2>&1 | Out-String

$goal = if ($args.Count -gt 0) { $args[0] } else { 'compile' }
Push-Location $root
try {
    mvn -B $goal
} finally {
    Pop-Location
}
