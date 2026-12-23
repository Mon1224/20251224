# AgentHub 评测编排脚本
# 自动启动缺失依赖（Qdrant / RAG sidecar / 后端），执行功能与性能评测，输出报告。
#
# 用法：
#   .\run_eval.ps1                    # 完整评测（含 21 个自动化测试）
#   .\run_eval.ps1 -SkipTests         # 跳过 mvn test（已有结果时提速）
#   .\run_eval.ps1 -SkipAI -SkipRag   # 跳过外部依赖场景
#   .\run_eval.ps1 -StopServices      # 评测后停止本次启动的服务
param(
    [switch]$SkipTests,
    [switch]$SkipAI,
    [switch]$SkipRag,
    [switch]$StopServices
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$backend = Join-Path $root 'agenthub-backend'
$evalDir = Join-Path $root 'eval'
$python = 'E:\Python3.11\python.exe'

$env:JAVA_HOME = Join-Path $root 'tools\jdk-21.0.13.1+2'
$env:Path = "$env:JAVA_HOME\bin;$env:Path"
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

$started = @()

function Test-Port([int]$port) {
    return (Test-NetConnection -ComputerName 127.0.0.1 -Port $port -WarningAction SilentlyContinue).TcpTestSucceeded
}

function Wait-Port([int]$port, [int]$timeoutSec, [string]$name) {
    $deadline = (Get-Date).AddSeconds($timeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-Port $port) { return }
        Start-Sleep -Milliseconds 500
    }
    throw "$name 未在 ${timeoutSec}s 内就绪（端口 $port）"
}

Write-Host '[0/3] 检查依赖服务...'
if (-not (Test-Port 6333)) {
    Write-Host '  → 启动 Qdrant (6333)'
    $p = Start-Process -FilePath (Join-Path $root 'tools\qdrant\qdrant.exe') `
        -WorkingDirectory (Join-Path $root 'tools\qdrant') -WindowStyle Hidden -PassThru
    $started += $p
    Wait-Port 6333 60 'Qdrant'
} else { Write-Host '  ✓ Qdrant 已运行' }

if (-not (Test-Port 8009)) {
    Write-Host '  → 启动 RAG sidecar (8009)'
    $p = Start-Process -FilePath $python `
        -ArgumentList @('-m', 'uvicorn', 'main:app', '--host', '127.0.0.1', '--port', '8009') `
        -WorkingDirectory (Join-Path $root 'agenthub-rag-service') -WindowStyle Hidden -PassThru
    $started += $p
    Wait-Port 8009 120 'RAG sidecar'
} else { Write-Host '  ✓ RAG sidecar 已运行' }

if (-not (Test-Port 8081)) {
    Write-Host '  → 启动后端 (8081)'
    $p = Start-Process -FilePath 'cmd.exe' `
        -ArgumentList '/c', 'mvn -B -q spring-boot:run' `
        -WorkingDirectory $backend -WindowStyle Hidden -PassThru
    $started += $p
    Wait-Port 8081 180 '后端'
} else { Write-Host '  ✓ 后端已运行' }

Write-Host '[1/3] 执行评测...'
$argsList = @((Join-Path $evalDir 'evaluate.py'))
if ($SkipTests) { $argsList += '--skip-tests' }
if ($SkipAI) { $argsList += '--skip-ai' }
if ($SkipRag) { $argsList += '--skip-rag' }
& $python @argsList
$exitCode = $LASTEXITCODE

Write-Host '[2/3] 报告目录:'
Get-ChildItem (Join-Path $evalDir 'reports') -Filter '*.md' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 3 |
    ForEach-Object { Write-Host "  $($_.FullName)" }

if ($StopServices) {
    Write-Host '[3/3] 停止本次启动的服务...'
    foreach ($p in $started) {
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    }
} else {
    Write-Host '[3/3] 服务保持运行（如需停止请使用 -StopServices 或手动结束进程）'
}

exit $exitCode
