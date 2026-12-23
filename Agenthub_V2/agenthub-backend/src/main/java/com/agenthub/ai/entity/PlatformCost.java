package com.agenthub.ai.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 平台模型成本流水 tb_platform_cost：
 * 每次真实模型调用按模型费率折算平台侧成本，用于运营成本、预算与毛利核算。
 */
@Data
@TableName("tb_platform_cost")
public class PlatformCost {

    /** 雪花 ID */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** AI 任务 id */
    private Long taskId;

    /** 发起用户 id */
    private Long userId;

    /** Agent id */
    private Long agentId;

    /** 模型标识 */
    private String model;

    /** 输入 Token 数 */
    private Long inputTokens;

    /** 输出 Token 数 */
    private Long outputTokens;

    /** 平台侧模型成本（积分等价，按模型费率折算） */
    private Long costCredits;

    private LocalDateTime createTime;
}
