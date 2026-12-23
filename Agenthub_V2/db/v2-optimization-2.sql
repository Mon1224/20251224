-- =============================================================
-- AgentHub V2 优化增量脚本（第二批：D、E、F、G）
-- D. RAG 增强（知识库、BM25 混合检索、重解析、Chunk 管理）
-- E. 性能与治理（幂等键、配置快照）
-- G. 其他（消息通知）
-- =============================================================

USE `agenthub`;

-- ---------------- D. 知识库 ----------------
DROP TABLE IF EXISTS `tb_knowledge_base`;
CREATE TABLE `tb_knowledge_base` (
    `id` bigint(20) NOT NULL COMMENT '主键，由RedisIdWorker生成',
    `user_id` bigint(20) UNSIGNED NOT NULL COMMENT '所属用户id',
    `name` varchar(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL COMMENT '知识库名称',
    `description` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT '描述',
    `create_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    `update_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    PRIMARY KEY (`id`) USING BTREE,
    UNIQUE INDEX `uk_user_name`(`user_id`, `name`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_general_ci
    COMMENT = '用户知识库，V1 按用户管文档，V2 支持多知识库' ROW_FORMAT = Compact;

ALTER TABLE `tb_document`
    ADD COLUMN `knowledge_base_id` bigint(20) UNSIGNED NULL DEFAULT NULL
        COMMENT '所属知识库id，NULL 表示默认库' AFTER `user_id`;

-- ---------------- E. 治理 ----------------
ALTER TABLE `tb_agent_task`
    ADD COLUMN `idempotency_key` varchar(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NULL DEFAULT NULL
        COMMENT '任务提交幂等键（前端可选传入）' AFTER `prompt`;

ALTER TABLE `tb_agent_task`
    ADD COLUMN `config_snapshot` text CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL
        COMMENT 'Agent 配置快照 JSON（system_prompt/model/temperature/tools）' AFTER `model`;

ALTER TABLE `tb_agent_task`
    ADD UNIQUE INDEX `uk_user_idem`(`user_id`, `idempotency_key`) USING BTREE;

-- ---------------- G. 消息通知 ----------------
DROP TABLE IF EXISTS `tb_notification`;
CREATE TABLE `tb_notification` (
    `id` bigint(20) NOT NULL COMMENT '主键，由RedisIdWorker生成',
    `user_id` bigint(20) UNSIGNED NOT NULL COMMENT '接收用户id',
    `type` tinyint(1) UNSIGNED NOT NULL COMMENT '类型：1点赞；2收藏；3评论；4关注；5订单；6任务',
    `title` varchar(128) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL COMMENT '标题',
    `content` varchar(512) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NULL DEFAULT NULL COMMENT '内容摘要',
    `biz_id` bigint(20) NULL DEFAULT NULL COMMENT '业务id（如工作流id、订单id、任务id）',
    `is_read` tinyint(1) UNSIGNED NOT NULL DEFAULT 0 COMMENT '是否已读，0未读 1已读',
    `create_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (`id`) USING BTREE,
    INDEX `idx_user_read`(`user_id`, `is_read`) USING BTREE,
    INDEX `idx_create_time`(`create_time`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_general_ci
    COMMENT = '用户消息通知' ROW_FORMAT = Compact;
