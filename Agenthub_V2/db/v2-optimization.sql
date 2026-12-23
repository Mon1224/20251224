-- =============================================================
-- AgentHub V2 优化增量脚本（基于 V1 基线）
-- A. 管理后台 / B. 计费与运营 / C. 消息与可靠性
-- 说明：均为增量变更，可对 V1 数据库直接执行
-- =============================================================

USE `agenthub`;

-- 1. Agent 上架状态（管理后台上下架）
ALTER TABLE `tb_agent`
    ADD COLUMN `status` tinyint(1) UNSIGNED NOT NULL DEFAULT 1 COMMENT '上架状态，1：上架；0：下架' AFTER `is_system`;

-- 2. 任务模型快照（计费追溯：任务创建时的模型，不随 Agent 配置变更）
ALTER TABLE `tb_agent_task`
    ADD COLUMN `model` varchar(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NULL DEFAULT NULL
        COMMENT '本次任务使用的模型快照（用于计费追溯）' AFTER `agent_id`;

-- 3. 平台模型成本流水（运营成本核算：所有真实模型调用均记录）
DROP TABLE IF EXISTS `tb_platform_cost`;
CREATE TABLE `tb_platform_cost` (
    `id` bigint(20) NOT NULL COMMENT '主键，由RedisIdWorker生成',
    `task_id` bigint(20) NOT NULL COMMENT 'AI任务id',
    `user_id` bigint(20) UNSIGNED NOT NULL COMMENT '发起用户id',
    `agent_id` bigint(20) UNSIGNED NOT NULL COMMENT 'Agent id',
    `model` varchar(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci NOT NULL COMMENT '模型标识',
    `input_tokens` bigint(20) UNSIGNED NOT NULL DEFAULT 0 COMMENT '输入Token数',
    `output_tokens` bigint(20) UNSIGNED NOT NULL DEFAULT 0 COMMENT '输出Token数',
    `cost_credits` bigint(20) UNSIGNED NOT NULL DEFAULT 0 COMMENT '平台侧模型成本（积分等价，按模型费率折算）',
    `create_time` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    PRIMARY KEY (`id`) USING BTREE,
    INDEX `idx_create_time`(`create_time`) USING BTREE,
    INDEX `idx_task_id`(`task_id`) USING BTREE,
    INDEX `idx_model`(`model`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_general_ci
    COMMENT = '平台模型成本流水，用于运营成本与毛利核算' ROW_FORMAT = Compact;

-- 4. 管理员种子账号（手机号 13800000000，短信验证码登录后拥有 ADMIN 角色）
INSERT INTO `tb_user` (`phone`, `password`, `nick_name`, `icon`, `role`, `status`)
VALUES ('13800000000', '', '平台管理员', '', 'ADMIN', 1)
ON DUPLICATE KEY UPDATE `role` = 'ADMIN';

INSERT IGNORE INTO `tb_user_info`
    (`user_id`, `city`, `introduce`, `fans`, `followee`, `gender`, `credits`, `frozen_quota`, `level`)
SELECT `id`, '', '平台管理员', 0, 0, 0, 0, 0, 0 FROM `tb_user` WHERE `phone` = '13800000000';
