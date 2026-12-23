package com.agenthub.ai.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * AI 任务表 tb_agent_task：一轮问答为一个任务（合并消息与模型用量）
 */
@Data
@TableName("tb_agent_task")
public class AgentTask {

    /** 雪花 ID，兼作任务号 */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 所属会话 */
    private Long sessionId;

    /** 用户 id（冗余，归属校验与列表查询） */
    private Long userId;

    /** Agent id（冗余，配置追溯） */
    private Long agentId;

    /** 本次任务使用的模型快照（计费追溯） */
    private String model;

    /** Agent 配置快照 JSON（system_prompt/model/temperature/tools） */
    private String configSnapshot;

    /** 用户提交的输入内容 */
    private String prompt;

    /** 任务提交幂等键（前端可选传入） */
    private String idempotencyKey;

    /** 引用的文档 id，多个以","隔开 */
    private String documentIds;

    /** AI 回复内容 */
    private String result;

    /** 1 排队中；2 执行中；3 成功；4 失败；5 已取消 */
    private Integer status;

    /** 失败原因 */
    private String errorMessage;

    /** 输入 Token 数 */
    private Integer inputTokens;

    /** 输出 Token 数 */
    private Integer outputTokens;

    /** 预估冻结额度（任务提交时预占，结算或释放时清零） */
    private Long reservedQuota;

    /** 实际消费额度 */
    private Long quotaCost;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
