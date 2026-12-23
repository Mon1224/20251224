$ErrorActionPreference = 'Stop'

$JavaHome = 'D:\rocketmq\jdk8\jdk8u514-b01'
$RocketHome = 'D:\rocketmq\rocketmq-4.9.7'
$BrokerConf = 'D:\rocketmq\conf\broker-local.conf'

if (-not (Test-Path "$JavaHome\bin\java.exe")) { throw "JDK8 not found: $JavaHome" }
if (-not (Test-Path "$RocketHome\bin\mqbroker.cmd")) { throw "RocketMQ not found: $RocketHome" }

$env:JAVA_HOME = $JavaHome
$env:ROCKETMQ_HOME = $RocketHome

# Start NameServer
Start-Process -FilePath "$RocketHome\bin\mqnamesrv.cmd" -WorkingDirectory "$RocketHome\bin" -WindowStyle Hidden
Start-Sleep -Seconds 8
if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 9876 -WarningAction SilentlyContinue).TcpTestSucceeded) {
    throw 'NameServer failed to start on 9876'
}

# Start Broker
Start-Process -FilePath "$RocketHome\bin\mqbroker.cmd" `
    -ArgumentList @('-n', '127.0.0.1:9876', '-c', $BrokerConf) `
    -WorkingDirectory "$RocketHome\bin" -WindowStyle Hidden
Start-Sleep -Seconds 12
if (-not (Test-NetConnection -ComputerName 127.0.0.1 -Port 10911 -WarningAction SilentlyContinue).TcpTestSucceeded) {
    throw 'Broker failed to start on 10911'
}

Write-Output 'RocketMQ started: namesrv=127.0.0.1:9876 broker=127.0.0.1:10911'
