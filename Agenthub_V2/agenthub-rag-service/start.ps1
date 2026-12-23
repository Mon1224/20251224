# AgentHub RAG 推理服务启动脚本
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
Set-Location $PSScriptRoot
& 'E:\Python3.11\python.exe' -m uvicorn main:app --host 127.0.0.1 --port 8009
