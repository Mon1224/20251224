# AgentHub

AI 智能体应用与 Token 资源运营平台 —— 基于《黑马点评》项目领域重构（方案 V2：17 张核心表）。

## 目录结构

```
Agenthub_V2/
├── agenthub-backend/     # Spring Boot 后端（Java 17 源码级别，JDK 21 运行 + MyBatis-Plus + Redis）
├── agenthub-frontend/    # Vue3 + Vite 前端（市场/工作台/对话/商城/钱包/社区/知识库/管理后台）
├── agenthub-rag-service/ # RAG 本地推理 sidecar（FastAPI + Qwen3-Embedding-0.6B + bge-reranker-base）
├── db/                   # V2 增量数据库脚本（A/B/C 与 D/E/G 两批）
├── deploy/               # Nginx 配置（静态资源 + 反向代理 + 入口限流）
└── tools/                # 项目内置 JDK 21、Qdrant 可执行文件
```

## V2 优化（A 管理后台 / B 计费与运营 / C 消息与可靠性）

> 数据库增量：`db/v2-optimization.sql`（A/B/C：Agent 状态、任务模型快照、平台成本表、管理员账号）、
> `db/v2-optimization-2.sql`（D/E/G：知识库、任务幂等键/配置快照、消息通知表）。

### A. 管理后台
- 角色鉴权：登录会话携带 `role`，`AdminInterceptor` 保护 `/admin/**`（非 ADMIN 返回 403）；管理员禁用用户后该用户会话立即失效
- 管理员账号：手机号 `13800000000`（短信验证码登录，role=ADMIN）
- 接口：
  - 运营看板：`GET /admin/dashboard`（用户/销售 GMV/售出积分/平台成本/预算使用率/消息通道）
  - Agent 管理：`GET /admin/agents`、`POST /admin/agent`、`PUT /admin/agent`、`PUT /admin/agent/{id}/status/{status}`
  - 套餐管理：`GET /admin/packages`、`POST /admin/package`、`POST /admin/package/seckill`、`PUT /admin/package/{id}/status/{status}`
  - 用户管理：`GET /admin/users`、`PUT /admin/user/{id}/status/{status}`、`PUT /admin/user/{id}/quota`（写 type=5 额度流水）
  - 订单与运维：`GET /admin/orders`、`POST /admin/ops/close-expired`、`POST /admin/ops/reconcile-stock`、`GET /admin/ops/channel`、`GET /admin/pricing`
- 上下架生效：Agent/套餐下架后市场不可见、详情拦截、秒杀库存缓存清理

### B. 计费与运营
- 按模型差异化定价：`agenthub.pricing.models`（每千 Token 折合积分单价），默认 1000/1000 兼容 V1
- 任务模型快照：`tb_agent_task.model`，冻结/结算/执行统一使用提交时的模型
- 平台成本流水：每次真实模型调用写 `tb_platform_cost`（含系统助手），支撑运营成本与毛利核算
- 用户用量统计：`GET /ai/usage/stats?days=7`（按日/按模型聚合 Token 与积分消费）
- 管理端看板：GMV、售出积分、平台模型成本、月度预算使用率、成本占售出积分比例

### C. 消息与可靠性
- 消息通道抽象：`SeckillOrderDispatcher`（默认实现 `blocking-queue`），`agenthub.mq.enabled` 预留 RocketMQ 切换点；运维接口 `GET /admin/ops/channel`
- 任务监督：`AgentTaskSupervisor` 每 2 分钟扫描执行超时任务（默认 10 分钟），自动失败并释放冻结额度；每 5 分钟对账冻结额度
- 幂等与补偿：任务状态 CAS、结算幂等、秒杀建单补偿沿用 V1
- 消息通道：RocketMQ 4.9.7 **已接入并启用**（`agenthub.mq.enabled=true`）。采用本机原生启动：NameServer/Broker 使用 JDK 8（RocketMQ 4.9.7 不支持 JDK 21 直接启动 Broker），存储位于 `D:\rocketmq\store`；生产端发送、消费端建单与偏移量均验证通过。启动脚本 `deploy/rocketmq/start-mq.ps1`，接入细节与 Docker 方案对比见 `deploy/rocketmq/README.md`

## V2 优化（D RAG 增强 / E 性能与治理 / F 部署与前端 / G 其他）

### D. RAG 增强
- 多知识库：`tb_knowledge_base` + `tb_document.knowledge_base_id`；接口 `POST/GET/PUT/DELETE /knowledge/base`，上传文档可指定知识库，删除知识库时文档回落到默认库
- 混合检索：向量召回（Qdrant）+ BM25 关键词召回（中文单字/双字切分，停用词来自 `E:/models/Qdrantbm25/chinese.txt`），RRF 融合后 bge-reranker 精排；开关 `agenthub.rag.hybrid-enabled`
- 解析重试：`POST /upload/document/{id}/reparse` 清理旧向量后重建；Chunk 管理：`GET /upload/document/{id}/chunks`
- 检索接口 `POST /ai/knowledge/search` 自动走混合检索，仍强制按 `user_id` 隔离

### E. 性能与治理
- 两级缓存：Caffeine 本地缓存（Agent 详情、Agent 分类）+ 现有 Redis 逻辑过期缓存；管理端更新同时失效两级
- 多层限流：`@RateLimit` 注解 + Redis ZSet 滑动窗口（按用户/IP），应用于发评论、发布工作流；验证码按手机号 5 次/分钟；Nginx 入口限流见 `deploy/nginx.conf`
- 模型保护：单用户并发任务上限（默认 3）、模型 RPM 限制（默认 60/分钟，超限任务快速失败）
- 任务幂等：`TaskSubmitDTO.idempotencyKey` + 唯一索引 `uk_user_idem`，重复提交返回同一任务
- 配置快照：`tb_agent_task.config_snapshot` 记录 systemPrompt/model/temperature/tools，执行时优先使用快照，避免配置漂移

### F. 部署与前端
- Vue3 前端（`agenthub-frontend`）：登录、Agent 市场/工作台、AI 对话、商城/订单/钱包、社区、知识库、消息通知、管理后台
  - 开发：`pnpm install && pnpm dev`（Vite 将 `/api` 代理到 8081）
  - 构建：`pnpm build`，产物 `dist/`
- Nginx：`deploy/nginx.conf`（SPA 回退、`/api` 反代、`/uploads` 静态、`/actuator` 内网、gzip、限流）
- 监控：`spring-boot-starter-actuator`，暴露 `/actuator/health`、`/actuator/info`、`/actuator/metrics`；自定义指标 `agenthub.ratelimit.rejected`、`agenthub.ai.task.completed`
- 日志脱敏：`logback-spring.xml` 使用 `SensitiveConverter`，手机号/token/API Key 掩码；日志输出到 `logs/agenthub.log`

### G. 其他
- 工作流图片：`POST /upload/workflow`（jpg/png/gif/webp ≤5MB）→ `/uploads/workflows/...`；`GET /upload/workflow/delete?name=`
- 评论点赞：`PUT /workflow-comments/like/{id}`（Redis ZSet 判重 + liked 计数，列表返回 `likedByMe`）
- 工作流编辑/删除：`PUT /workflow`（仅作者）、`DELETE /workflow/{id}`（仅作者，级联清理评论/收藏/Feed/点赞缓存）
- 消息通知：`tb_notification` + `GET /notification/of/me`、`/unread-count`、`PUT /read/{id}`、`PUT /read-all`；触发点：点赞/收藏/评论/回复/关注/支付成功/AI 任务完成（自触发自动忽略）

## 阶段 0：项目底座 ✅

- 统一响应 `Result`、全局异常处理（业务异常 / 参数校验 / 服务器异常）
- Redis 会话登录鉴权：`RefreshTokenInterceptor`（恢复会话+刷新 TTL）+ `LoginInterceptor`（401 拦截）
- 登录链路：`POST /user/code`（Mock 短信，验证码写 Redis 并输出日志）→ `POST /user/login`（新手机号自动注册并初始化 `tb_user_info` 额度钱包）→ `GET /user/me` → `POST /user/logout`

## 阶段 1：用户与市场 ✅

**签到与钱包**
- `POST /user/sign` 今日签到领额度（tb_sign 唯一索引防重；签到记录+额度入账+流水同一事务）
- `GET /user/sign/count` 当月连续签到天数（Redis BitMap，沿用原项目方案）
- `GET /user/sign/calendar?month=yyyy-MM` 签到日历与奖励
- `GET /user/wallet` 可用/冻结额度；`GET /user/wallet/log?current=&type=` 额度流水分页
- `PUT /user/info` 修改昵称/头像/介绍；`GET /user/info/{id}` 资料与钱包视图；`GET /user/overview` 用户中心汇总

**Agent 市场与工作台**
- `GET /agent-type/list` 分类列表（Redis 缓存，公开接口）
- `GET /agent/of/type?typeId=&current=&keyword=` 分类分页；`GET /agent/of/name?name=` 关键词搜索
- `GET /agent/{id}` 详情（逻辑过期缓存 + 互斥锁防击穿 + 冷启动回源预热；systemPrompt 不下发）
- `PUT /agent/install/{id}/{isInstall}` 添加/移除工作台（tb_user_agent 唯一索引幂等，同步 sold）
- `GET /agent/install/or/not/{id}` 是否已添加；`GET /agent/of/me` 我的工作台

## 阶段 2：Token 商城 ✅

- `GET /package/list` 在售套餐列表（LEFT JOIN `tb_seckill_package` 返回秒杀库存与时间窗口，沿用原项目 VoucherMapper.xml 联表方式）
- `POST /package-order/{packageId}` 普通购买，同步创建订单（雪花订单号，price/quota 成交快照；秒杀套餐走抢购通道被拦截）
- `PUT /package-order/pay/{orderId}` 模拟支付：`UPDATE ... WHERE status=1` 条件更新（CAS）+ 额度入账 + 流水写入同一本地事务；重复支付幂等
- `PUT /package-order/cancel/{orderId}` 取消未支付订单（条件更新 1→3，已支付订单不可取消）
- `GET /package-order/of/me?current=&status=` 我的订单分页；`GET /package-order/{orderId}` 详情（含套餐标题，校验归属）

## 阶段 3：高并发交易 ✅

- `POST /package-order/seckill/{packageId}` 限量抢购：活动时间窗校验 → Redis Lua 原子完成「库存 + 每人限购计数」预扣 → 阻塞队列异步建单，返回订单号
- 异步建单：`seckill.lua` 预扣成功后由单线程消费者落库；一人一单数据库兜底（仅拦截未支付/已支付有效订单）、`UPDATE tb_seckill_package SET stock=stock-1 WHERE stock>0` 条件更新防超卖，任一失败按补偿策略回滚 Redis 预扣
- `GET /package/seckill/list` 抢购活动列表（含 `NOT_STARTED / RUNNING / ENDED` 状态与库存）
- 取消/超时关单恢复：秒杀订单关闭后 MySQL 库存 +1、删除 Redis 库存缓存、释放用户限购计数（取消后可再次抢购）
- 定时任务（`SeckillOpsTask`）：每分钟关闭超时未支付订单（默认 15 分钟，可配 `agenthub.order.pay-timeout-minutes`）；每 5 分钟对账秒杀库存，以 MySQL 为准修复 Redis
- 说明：开发期沿用原项目的阻塞队列异步方案（无 RocketMQ 依赖），建单逻辑集中在 `SeckillOrderProcessor`，后续可平移到 MQ 消费者

## 阶段 4：Agent 核心 ✅

- 模型接入：Spring AI `spring-ai-starter-model-openai` + 阿里云百炼 OpenAI 兼容端点，模型 `deepseek-v4.1-flash`（密钥支持环境变量 `DASHSCOPE_API_KEY` 覆盖）
- `POST /ai/session?agentId=&title=` 创建会话（系统 Agent 无需安装，专业 Agent 需先添加到工作台）
- `POST /ai/task` 提交任务（sessionId/prompt/documentIds）：异步执行，返回任务号
- 执行链路：Spring AI 流式调用 → 按 `tb_agent.system_prompt/model/temperature` 注入配置 → 按 `tb_agent.tools` 白名单挂载受控 Java Tools（`queryQuota`/`queryOrder`/`searchAgent`，通过 `ToolContext` 传递当前用户）→ 增量文本实时推送 SSE 并累积 → 回写任务状态与 Token 用量
- `GET /ai/task/{taskId}` 状态/结果（断线恢复）；`GET /ai/task/{taskId}/events` SSE 流式（`message` 增量 + `done` 完整结果，已结束任务直接回放）
- `PUT /ai/task/cancel/{taskId}` 取消（排队中直接终止；执行中中断流并落库已取消）
- `GET /ai/task/of/me` 历史任务；`GET /ai/session/of/me`、`DELETE /ai/session/{sessionId}` 会话管理
- 会话多轮上下文：取同一会话最近 3 轮成功任务作为对话历史
- 数据：任务/会话落库 `tb_agent_task`/`tb_agent_session`，记录 `input_tokens/output_tokens`（流式请求开启 `streamUsage` 保证用量可采集，为阶段 5 计费做准备）

## 阶段 5：额度计量 ✅

- 冻结（提交时）：按「输入字符数/2 预估 + 输出上限」计算预估额度，条件更新 `credits → frozen_quota`（余额不足拒绝且不产生任务记录），任务记录 `reserved_quota`
- 结算（完成时）：成功按真实 Usage（`input_tokens + output_tokens`，按 `tokens-per-credit` 换算、封顶不超过冻结额）扣减 frozen、差额退回 credits；失败/取消全额释放
- 一致性：任务终态 CAS（排队中/执行中 → 终态）与钱包变动、额度流水在**同一 MySQL 事务**内完成，保证只结算一次（重复调用返回 false 且钱包不变）
- 流水：冻结记 `type=3`（负数）、差额退回/释放记 `type=4`（正数），净额等于实际消费
- 排队中取消：`PUT /ai/task/cancel/{taskId}` 直接结束任务并释放；执行中取消：中断流后按取消结算
- 平台助手（`is_system=1`）由平台承担预算，不冻结、不扣费
- 配置：`agenthub.quota.tokens-per-credit`（默认 1:1）、`agenthub.quota.max-output-tokens`（默认 2048）
- 表结构：`tb_agent_task` 新增 `reserved_quota` 预估冻结字段

## 环境要求

- JDK 21（项目内置 `tools/jdk-21.0.13.1+2`，`build.ps1` 自动指定）
- Maven 3.8+（本地仓库已迁入 `Agenthub/.m2repo`，由 `.mvn/maven.config` 固定）
- MySQL 8（初始化：执行工作区 `db/agenthub.sql`，连接参数见 `application.yaml`）
- Redis（带密码，见 `application.yaml`）
- Qdrant（项目内置 `tools/qdrant/qdrant.exe`，监听 6333）
- RAG 模型：`E:\models\Qwen3-Embedding-0.6B`、`E:\models\bge-reranker-base`（sidecar 通过 `EMB_MODEL_PATH` / `RERANK_MODEL_PATH` 可覆盖）

## 启动 / 构建

依赖服务启动顺序（Qdrant → RAG sidecar → 后端）：

```powershell
# 1) Qdrant（工作目录 tools/qdrant）
cd Agenthub_V2/tools/qdrant; .\qdrant.exe

# 2) RAG 推理 sidecar（8009，加载约 2 个模型，首次约 10 秒）
cd Agenthub_V2/agenthub-rag-service; .\start.ps1

# 3) 后端（8081）
cd Agenthub_V2/agenthub-backend
.\build.ps1 spring-boot:run    # 一键构建并启动（自动使用内置 JDK 21）
.\build.ps1 test               # 运行全部测试

# 4) 前端（开发模式 5173，/api 代理到 8081）
cd Agenthub_V2/agenthub-frontend
pnpm install
pnpm dev
# 生产构建：pnpm build，随后用 deploy/nginx.conf 托管 dist 与反向代理
```

## 测试

- `ResultTest`：纯单元测试
- `AgentHubApplicationTests`：上下文加载
- `LoginFlowTest`：发码→登录→鉴权→验证码一次性消费
- `Phase1FlowTest`：签到领额度/钱包/流水/日历、Agent 市场/详情缓存/工作台安装
- `Phase2FlowTest`：套餐联表、购买建单、模拟支付（CAS+入账+流水）、重复支付幂等、取消、秒杀拦截、订单归属校验
- `Phase3FlowTest`：秒杀异步建单+限购、并发防超卖（库存 3 / 10 并发恰好 3 单）、超时关单恢复库存、Redis 库存对账
- `Phase4FlowTest`：真实模型调用（deepseek-v4.1-flash）+ 工具调用（额度查询返回真实余额）+ Token 用量落库、任务归属校验、非系统 Agent 安装校验
- `Phase5FlowTest`：余额不足拒绝、冻结-结算-退款流水对账、重复结算幂等、取消释放冻结、系统助手不扣费
- `Phase6FlowTest`：文档上传解析入库（Qdrant + 本地 embedding）、RAG 检索、任务引用文档问答、跨用户隔离、删除后检索为空
- `Phase7FlowTest`：发布/详情/点赞判重/收藏/评论回复/关注计数/共同关注/Feed 推模式与滚动分页
- `AdminFlowTest`：ADMIN 鉴权（403）、Agent/套餐创建与上下架、秒杀活动创建、用户禁用即时生效、额度调整流水、订单与运维接口
- `BillingFlowTest`：模型差异化定价、冻结-结算、平台成本流水、用户用量统计、系统助手免费但记平台成本
- `ReliabilityFlowTest`：超时任务自动失败并释放冻结、重复监督幂等、冻结额度对账、消息通道观测
- `KnowledgeOptimizationTest`：多知识库、文档上传解析、Chunk 查看、BM25+向量混合检索、重解析、Actuator 健康检查
- `GovernanceFlowTest`：任务幂等键、配置快照、用户并发上限、验证码限流、工作流编辑/删除、评论点赞、消息通知、工作流图片上传/访问/删除

集成测试需要 MySQL（agenthub 库）与 Redis 就绪；Phase4/Phase5/Phase6/Billing 需外网访问百炼；Phase6 需 Qdrant 与 RAG sidecar 运行。
若百炼账号欠费/不可用（返回 `Arrearage`/`400 BadRequest`），AI 相关断言会通过 JUnit Assumptions 自动跳过，不影响其余用例。

## 阶段 6：RAG ✅

- `POST /upload/document` 上传文档（pdf/docx/txt/md，≤20MB）：文件存本地目录、`tb_document` 落库、异步解析（PDFBox/POI/UTF-8）→ 切分（400 字/重叠 80）→ Qwen3-Embedding-0.6B 向量化 → Qdrant 入库
- `GET /upload/document/of/me` 我的文档与解析状态（1 已上传 / 2 解析中 / 3 可用 / 4 失败）；`DELETE /upload/document/{id}` 删除文档与向量
- `POST /ai/knowledge/search` 检索：query 向量化 → Qdrant 按 `user_id`（可加 `document_id`）过滤召回 TopK → bge-reranker-base 精排 → 返回片段
- 任务引用文档：`POST /ai/task` 传 `documentIds` 时自动检索相关片段注入上下文（"以下是与问题相关的用户资料…"），检索失败不阻塞任务
- 隔离与安全：向量 payload 带 `user_id/document_id`，检索强制过滤；他人文档 ID 无法检索到内容

## 阶段 7：工作流社区 ✅

- `POST /workflow` 发布工作流（title/images/content），并推送到粉丝 Feed 收件箱（Redis ZSet，推模式）
- `GET /workflow/{id}` 详情（作者昵称头像 + 当前用户 `likedByMe`/`collectedByMe`）；`GET /workflow/hot` 热门（点赞排序）
- `PUT /workflow/like/{id}` 点赞/取消（Redis ZSet 判重 + liked 冗余计数）；`GET /workflow/likes/{id}` 最早点赞用户 Top5
- `PUT /workflow/collect/{id}` 收藏/取消（`tb_collect` 唯一索引 + collect 计数）；`GET /workflow/collect/of/me` 我的收藏
- `POST /workflow-comments` 评论/回复（parentId/answerId 两级）；`GET /workflow-comments/of/{workflowId}` 评论分页（含作者信息）
- `GET /workflow/of/me`、`GET /workflow/of/user?id=` 我的/用户主页工作流
- `GET /workflow/of/follow?max=&offset=` 关注 Feed 流：ZSet 按时间戳倒序滚动分页（同分 offset 处理，沿用原项目方案）
- `PUT /follow/{id}/{isFollow}` 关注/取关（Redis Set + fans/followee 计数）；`GET /follow/or/not/{id}` 是否关注；`GET /follow/common/{id}` 共同关注（Set 交集）；`GET /follow/of/me?type=following|fans` 关注/粉丝列表

## 环境适配说明（本机特有）

- V2 增量脚本：`db/v2-optimization.sql`、`db/v2-optimization-2.sql`（在 V1 库上依次执行一次）
- 本机安全策略限制 Java 子进程写系统临时目录，因此：Maven 本地仓库迁入 `Agenthub_V2/.m2repo`（`.mvn/maven.config` 固定），测试 JVM 通过 surefire `argLine` 将 `java.io.tmpdir` 指向 `target/tmp`
- Qdrant 使用官方 Windows 原生构建（免 Docker）；GitHub 直接下载受限时可用 GitHub API 资产地址下载
- RAG 模型 CPU 推理：单条 embedding 约 0.3s，rerank 每对约 0.1s（4 线程）
- RocketMQ：Docker 镜像仓库在本机网络下无法拉取（`registry-1.docker.io` 超时），当前保留阻塞队列；`SeckillOrderDispatcher` 已完成抽象，切换成本低
- 前端：使用内置 Node 24 + pnpm 构建；pnpm 11 需在 `pnpm-workspace.yaml` 的 `onlyBuiltDependencies` 允许 esbuild 执行构建脚本
- 上游百炼账号欠费时，AI 相关测试自动跳过（Assumptions），恢复充值后无需改代码即可跑全量 AI 断言

## 阶段进度

| 阶段 | 状态 |
|---|---|
| 0 项目底座 | ✅ |
| 1 用户与市场 | ✅ |
| 2 Token 商城 | ✅ |
| 3 高并发交易 | ✅ |
| 4 Agent 核心（Spring AI + Tools + SSE） | ✅ |
| 5 额度计量（冻结/结算/释放） | ✅ |
| 6 RAG（Qdrant + 本地模型） | ✅ |
| 7 工作流社区（发布/点赞/收藏/评论/关注/Feed） | ✅ |
| V2-A 管理后台（角色鉴权/Agent/套餐/用户/订单/运维） | ✅ |
| V2-B 计费与运营（模型定价/平台成本/用量统计/看板） | ✅ |
| V2-C 消息与可靠性（通道抽象/任务监督/冻结对账；RocketMQ 已接入启用） | ✅ |
| V2-D RAG 增强（多知识库/BM25 混合检索/重解析/Chunk） | ✅ |
| V2-E 性能与治理（Caffeine 两级缓存/限流/幂等/配置快照） | ✅ |
| V2-F 部署与前端（Vue3/Nginx/Actuator/日志脱敏） | ✅ |
| V2-G 其他（图片上传/评论点赞/编辑删除/消息通知） | ✅ |

