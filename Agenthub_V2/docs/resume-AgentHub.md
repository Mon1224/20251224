# 简历项目：AgentHub —— AI 智能体应用与 Token 资源运营平台

> 个人项目（基于《黑马点评》领域重构，从 0 到 1）
> 代码规模：17 张核心表、后端约 120 个 Java 文件、26 个自动化测试、前端 13 个页面/组件

---

## 一、项目本体

**项目目的**

把传统本地生活平台重构为「AI Agent 市场 + Token 资源运营平台」：用户可浏览/安装 Agent、与之对话、引用个人知识库、购买 Token 套餐、发布工作流；平台侧可管理 Agent/套餐/用户、按模型差异化计费、核算平台成本并查看运营看板。

**技术栈**

Java 17（JDK 21 运行）、Spring Boot 3.5、Spring AI（OpenAI 兼容协议接入阿里云百炼 deepseek/qwen）、MyBatis-Plus、MySQL 8、Redis（Lua 脚本 / BitMap / ZSet）、RocketMQ 4.9.7、Qdrant + 本地 Qwen3-Embedding/ bge-reranker、Vue3 + Vite、Nginx、Caffeine、Actuator/Micrometer。

**实现方案**

- **领域改造**：17 张表完成 shop→agent、voucher→package、blog→workflow 的语义迁移，保留原有交易/社区能力的同时新增 AI 任务、额度、知识库、平台成本等模型。
- **认证与权限**：Redis 会话 + 双层拦截器；登录会话携带 role，`AdminInterceptor` 保护 `/admin/**`；禁用用户通过 Redis 标记使会话立即失效。
- **交易与秒杀**：套餐购买/支付（订单状态 CAS + 额度入账 + 流水同事务）；秒杀用 Redis Lua 原子完成「库存 + 一人一单」预扣，异步建单 + MySQL 条件更新防超卖 + 失败补偿；支持 RocketMQ 生产/消费、消费幂等与发送失败降级。
- **AI 任务**：会话/任务异步执行、SSE 流式输出、`@Tool` 工具调用；Token 计量采用「预估冻结 → 按真实 Usage 结算 → 差额退回」，任务记录模型快照，所有真实模型调用写入平台成本流水。
- **RAG**：文档解析（PDF/Word/TXT/MD）→ 切分 → 向量化 → Qdrant；检索采用向量召回 + BM25 关键词召回（RRF 融合）+ rerank 精排；支持多知识库、重解析、Chunk 查看、按用户隔离。
- **运营与治理**：管理后台（Agent/套餐/用户/订单/运维）、按模型差异化定价、用户用量统计、平台成本与预算看板；Caffeine + Redis 两级缓存、注解式滑动窗口限流、任务幂等键、Agent 配置快照、任务超时监督、日志脱敏、Actuator 指标。
- **前端与部署**：Vue3 覆盖市场/工作台/对话/商城/订单/钱包/社区/知识库/通知/管理后台；Nginx 提供静态资源、`/api` 反代、入口限流与 SSE 关闭缓冲。

---

## 二、踩过的坑与解决方案

### 1. RocketMQ 在 JDK 21 下 Broker 无法启动，Docker 方案消费端延迟 15s

- **现象**：本机直接启动 RocketMQ 4.9.7 Broker 时 `BrokerStartup` 初始化失败并以 `-3` 退出；改用 Docker 镜像后 Broker 能启动、生产端 `SEND_OK`，但消费端首次 Pull 超过 15s，客户端 offset 始终为 0，秒杀订单在测试窗口内 0 单落库。
- **定位**：4.9.7 的启动脚本使用 CMS GC 等 JDK 8 参数，JDK 21 不兼容；Docker 镜像内部自带 JDK 8 掩盖了该问题。进一步看 Broker 日志：Pull 请求已到达并处于 `suspendTimeoutMillis=15000` 长轮询，消息到达后未及时唤醒，直到 15s 超时才返回空响应——与容器 NAT + `brokerIP1` 端口映射下的长轮询通知有关，不是网络带宽问题。
- **方案**：放弃 Docker 方案，改为**本机原生启动**：D 盘独立目录 `D:\rocketmq`（发行包 + JDK 8 + broker 配置 + store），`brokerIP1=127.0.0.1`，commitlog 预留 1GB+ 空间；应用侧保留 `SeckillOrderDispatcher` 抽象与 `agenthub.mq.enabled` 开关，发送失败自动降级本地同步处理，消费端按 `orderId` 幂等。
- **结果**：消费线程正常建单，`consumerOffset.json` 偏移量推进；150 个秒杀订单全部异步落库，超卖 0。

### 2. 本机安全策略导致 Java 子进程无法写系统 Temp

- **现象**：Maven 构建报 `Could not open file channel ... .locks/artifact~...lock`，Mockito 报 `Could not initialize plugin: MockMaker`。
- **定位**：本机限制 Java 子进程写系统临时目录，Maven 本地仓库锁文件与测试 JVM 临时目录均落在受限路径。
- **方案**：Maven 本地仓库迁入项目内 `.m2repo` 并用 `.mvn/maven.config` 固定；surefire 通过 `argLine -Djava.io.tmpdir=target/tmp` 重定向测试临时目录。
- **结果**：构建与测试恢复，21 个用例全部跑通（后续扩展到 26 个）。

### 3. YAML 中带点号的模型名被 Spring 当作嵌套路径

- **现象**：配置了 `deepseek-v4.1-flash` 与 `qwen-plus` 两个模型单价，但管理端 `/admin/pricing` 只返回 `qwen-plus`，deepseek 的定价配置"消失"。
- **定位**：Spring Boot 绑定 `Map<String, ModelPrice>` 时把 key 中的 `.` 当作嵌套属性路径，`deepseek-v4.1-flash` 被拆成多级路径导致绑定失败。
- **方案**：YAML 使用 `"[deepseek-v4.1-flash]"` 方括号语法保留完整 key；并对未配置模型提供默认单价兜底。
- **结果**：两个模型单价均生效，任务按模型差异化计费、平台成本可追溯。

### 4. 秒杀并发一致性：超卖与"重复扣减"风险

- **现象**：高并发下若仅靠"查库存再扣减"会超卖；异步建单失败时若直接回滚，可能重复恢复库存。
- **方案**：Redis Lua 原子完成库存/限购预扣；消费侧用 `UPDATE ... WHERE stock > 0` 条件更新兜底；失败按「DB 库存是否已扣」分支补偿；MQ 至少一次投递下，处理器先按 `orderId` 查重，重复消息直接确认，避免重复建单/重复补偿；数据库唯一索引兜底一人一单。
- **结果**：150 库存 / 200 并发请求，成功 150、超卖 0、最终 DB 库存 0。

### 5. 两级缓存一致性：本地缓存与 Redis/DB 不同步

- **现象**：Agent 详情从「仅 Redis 逻辑过期缓存」升级为「Caffeine + Redis」后，管理端修改/上下架 Agent 时，本地缓存仍返回旧数据。
- **方案**：读取顺序 Caffeine → Redis → DB；写路径（管理端更新/上下架）同时删除 Redis key 与本地 Caffeine key；本地缓存返回副本并隐藏 systemPrompt，避免污染缓存对象；Caffeine 设置 TTL + 最大条目数兜底。
- **结果**：详情 P99 29.8ms → 13.8ms，列表 P99 131.6ms → 66.5ms，且管理端变更即时生效。

### 6. 幂等：重复提交与并发重复消费

- **现象**：用户重复点击提交会创建多个 AI 任务；MQ 重复投递会重复建秒杀订单。
- **方案**：任务提交支持 `idempotencyKey`，服务层先查后插，数据库 `uk_user_idem` 唯一索引兜底并发；捕获 `DuplicateKeyException` 后返回已存在任务；秒杀消费按 `orderId` 幂等。
- **结果**：相同幂等键重复提交返回同一 `taskId`；MQ 重复消息不重复建单。

### 7. 静态资源 404 被全局异常"包装"成 200，图片删除后仍可访问

- **现象**：删除工作流图片后再次访问返回 200；排查发现全局异常处理器把 `NoResourceFoundException` 兜底成 `Result.fail`（HTTP 200），且上传目录与静态映射目录不一致。
- **方案**：新增 `NoResourceFoundException` 处理器返回 404；统一图片上传/删除与静态资源映射到 `uploads/workflows`；文件名做路径穿越校验。
- **结果**：删除后访问 200 → 404，上传/访问/删除链路测试通过。

### 8. 限流误伤：按 IP 限流影响正常多用户与测试

- **现象**：验证码接口按 IP 限流 5 次/分钟后，同一出口 IP 的多个用户/测试用例被误伤，登录链路不稳定。
- **方案**：验证码改为按手机号计数；业务写接口使用注解 + Redis ZSet 滑动窗口，按用户维度限流；Nginx 层再做 IP 级入口限流，形成多层防护。
- **结果**：正常多用户不受影响，恶意刷接口被拦截；测试稳定通过。

### 9. 前端构建被 pnpm 安全策略拦截

- **现象**：`pnpm install` 后 `vite build` 失败，esbuild 二进制未安装。
- **方案**：pnpm 11 默认忽略依赖构建脚本，在 `pnpm-workspace.yaml` 中通过 `onlyBuiltDependencies` 显式允许 `esbuild`/`vue-demi`。
- **结果**：前端构建成功，产物可直接由 Nginx 托管。

### 10. 上游模型欠费导致 AI 测试随机失败

- **现象**：百炼账号欠费时，Phase4/5/6/Billing 等真实调用用例失败，阻塞整体构建与评测。
- **方案**：测试中识别 `Arrearage`/`400 BadRequest` 等上游不可用特征，用 JUnit `Assumptions` 跳过 AI 断言；评测脚本支持 `--skip-ai` 同时跳过端到端 AI 步骤；账号恢复后无需改代码即可恢复全量断言。
- **结果**：外部账号异常时构建仍可稳定通过；账号恢复后 26/26、0 跳过。

---

## 三、量化结果

> 测量条件：同一台机器、同一套评测脚本（20 并发、keep-alive、秒杀 150 库存/200 用户）、同一数据库与 Redis；「优化前」为 V1 基线，「优化后」为 V2。

| 指标 | 优化前 | 优化后 | 变化 | 说明 |
|---|---|---|---|---|
| 自动化测试 | 21 个 | 26 个 | +5，100% 通过 | 覆盖 MQ、RAG、计费、治理、可靠性 |
| Agent 详情 P99 | 29.8 ms | 13.8 ms | **-54%** | Caffeine + Redis 两级缓存 |
| Agent 列表 P99 | 131.6 ms | 66.5 ms | **-49%** | 列表查询优化 + 缓存策略 |
| 秒杀正确性 | 150 库存/200 并发 | 成功 150、超卖 0、库存 0 | 0 超卖 | Lua 预扣 + 条件更新 + 补偿 |
| 秒杀订单落库 | MQ 消费 offset 0、0 单 | 150 单全部落库、offset 正常推进 | 0→150 | 本机 JDK 8 Broker + 消费幂等 |
| 秒杀吞吐（阻塞队列） | 840.9 QPS / P99 96.1 ms | 1134.8 QPS / P99 37.0 ms | QPS +35%，P99 -61% | 同机压测，存在运行波动 |
| 秒杀吞吐（RocketMQ） | — | 362.0 QPS / P99 287.3 ms | 低于内存队列 | 明确权衡：MQ 换来削峰/可靠投递/解耦，单机同机部署吞吐下降 |
| AI 任务 P50 | 1712.2 ms | 1602.2 ms | -6% | 模型调用耗时为主，波动范围内 |
| RAG 文档解析 | 2205.1 ms | 2305.9 ms | 基本持平 | 本地 CPU embedding |
| RAG 检索 P50 | 306.0 ms | 356.4 ms | 基本持平 | 混合检索 + rerank |
| 平台成本流水覆盖 | 无 | 100% 真实模型调用 | 从 0 到 1 | 含系统助手，支持按模型核算 |
| 模型定价配置 | 1 个模型生效 | 2 个模型生效 | 修复绑定 | YAML 点号 key 问题 |
| 前端 | 无 | 13 个页面/组件，构建通过 | 从 0 到 1 | Vue3 + Vite + Nginx |

---

## 四、可直接放进简历的精简版

**AgentHub｜AI 智能体应用与 Token 资源运营平台（个人项目）**
技术栈：Java 17 / Spring Boot 3.5 / Spring AI / MyBatis-Plus / MySQL / Redis / RocketMQ / Qdrant / Vue3 / Nginx

- 从 0 到 1 完成 Agent 市场、AI 对话（SSE + 工具调用）、Token 套餐与秒杀、知识库 RAG、工作流社区、管理后台与差异化计费，17 张表、26 个自动化测试。
- 设计并实现秒杀链路：Redis Lua 原子预扣 + 异步建单 + MySQL 条件更新防超卖 + 失败补偿；150 库存 / 200 并发下成功 150、超卖 0。
- 接入 RocketMQ：定位并解决 JDK 21 下 Broker 无法启动、Docker 方案消费端 15s 长轮询延迟问题，改为本机 JDK 8 原生部署；消费按 orderId 幂等，150 单全部落库，offset 正常推进。
- 实现 Caffeine + Redis 两级缓存及写路径双失效，Agent 详情 P99 29.8ms → 13.8ms（-54%），列表 P99 131.6ms → 66.5ms（-49%）。
- 实现 RAG：文档解析 → 切分 → 向量化 → Qdrant，检索采用 BM25 + 向量 RRF 融合 + rerank，支持多知识库、重解析与 Chunk 查看。
- 完成平台运营能力：按模型差异化定价、任务模型快照、平台成本流水（覆盖 100% 真实调用）、用户用量统计与成本看板。
- 工程治理：注解式滑动窗口限流、任务幂等键、配置快照、任务超时监督、日志脱敏、Actuator 指标、Nginx 部署与前端构建。
