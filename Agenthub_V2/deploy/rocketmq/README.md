# RocketMQ 本地接入说明（V2）

## 结论（已接入成功）

- 采用**本机原生启动**（非 Docker）：RocketMQ 4.9.7 + JDK 8，存储位于 `D:\rocketmq\store`（磁盘预留 > 5GB）
- NameServer `127.0.0.1:9876`、Broker `127.0.0.1:10911` 正常启动
- 应用 `agenthub.mq.enabled=true`，秒杀订单改由 RocketMQ 生产/消费；消费线程日志 `ConsumeMessageThread_agenthub-seckill-consumer_*`，`consumerOffset.json` 偏移量正常推进
- 测试：全量 26/26 通过（含 Phase3 秒杀 MQ 链路）；评测 9/9 PASS

## 为什么放弃 Docker 方案

1. **JDK 21 无法直接运行 RocketMQ 4.9.7 Broker**：`BrokerStartup` 初始化失败并以 `-3` 退出（4.9.7 的启动脚本使用 CMS GC 等 JDK 8 参数）；Docker 镜像内部自带 JDK 8，所以容器能启动。
2. Docker 镜像方案下，宿主机（JDK 21 客户端）消费端首次 Pull 延迟超过 15s：
   - Broker 收到的 Pull 请求处于长轮询（`suspendTimeoutMillis=15000`），消息到达后未及时唤醒，直到 15s 超时才返回
   - 与容器 NAT（`brokerIP1` 发布端口映射）+ 长轮询通知叠加有关，不是单纯“网络慢”
3. 本机原生 + JDK 8 后，Pull 立即消费，偏移量正常推进，问题消失。

## 目录结构

```
D:\rocketmq\
├── rocketmq-4.9.7\        # 从 Docker 镜像提取的发行包（bin/conf/lib）
├── jdk8\jdk8u514-b01\     # Temurin JDK 8（RocketMQ 运行环境）
├── conf\broker-local.conf # Broker 配置（brokerIP1=127.0.0.1，存储指向 D:/rocketmq/store）
└── store\                 # commitlog / consumequeue / config（自动创建）
```

> JDK 8 来源：清华 Adoptium 镜像 `Adoptium/8/jdk/x64/windows/OpenJDK8U-jdk_x64_windows_hotspot_8u514b01.zip`
> RocketMQ 发行包：从已拉取的 `apache/rocketmq:4.9.7` 镜像中 `docker cp` 出 `/home/rocketmq/rocketmq-4.9.7`

## 启动 / 停止

```powershell
# 启动（项目内脚本，使用 D:\rocketmq 下的 JDK8 与发行包）
cd C:\Users\Lenovo\Desktop\hmdp-complete\Agenthub_V2\deploy\rocketmq
.\start-mq.ps1

# 停止
.\stop-mq.ps1
```

手工启动等价命令：

```powershell
$env:JAVA_HOME='D:\rocketmq\jdk8\jdk8u514-b01'
$env:ROCKETMQ_HOME='D:\rocketmq\rocketmq-4.9.7'
cd D:\rocketmq\rocketmq-4.9.7\bin
.\mqnamesrv.cmd
# 另开窗口
.\mqbroker.cmd -n 127.0.0.1:9876 -c D:\rocketmq\conf\broker-local.conf
```

## 验证

```powershell
$env:JAVA_HOME='D:\rocketmq\jdk8\jdk8u514-b01'
cd D:\rocketmq\rocketmq-4.9.7\bin
.\mqadmin.cmd clusterList -n 127.0.0.1:9876
.\mqadmin.cmd topicList -n 127.0.0.1:9876
.\mqadmin.cmd consumerProgress -n 127.0.0.1:9876 -g agenthub-seckill-consumer
```

## 应用配置

```yaml
agenthub:
  mq:
    enabled: true
    namesrv-addr: 127.0.0.1:9876
    topic: agenthub-seckill-order
    producer-group: agenthub-seckill-producer
    consumer-group: agenthub-seckill-consumer
```

## 运行注意

- Broker 默认 `-Xms2g -Xmx2g`、`MaxDirectMemorySize=4g`；与后端/RAG 同时运行建议机器内存 ≥ 8GB
- 首次启动会创建 commitlog（约 1GB 预分配）；磁盘需预留空间
- 生产端发送失败会自动降级为本地同步处理；消费端至少一次投递，处理器按 `orderId` 幂等
- 评测对比：阻塞队列下单机秒杀 QPS 更高（无 Broker 网络/落盘开销）；RocketMQ 的价值在于削峰、可靠投递与解耦，单机同机部署时吞吐会低于纯内存队列
