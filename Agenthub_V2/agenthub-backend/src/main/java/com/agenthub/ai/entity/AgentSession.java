package com.agenthub.ai.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * AI 会话表 tb_agent_session：平台助手与专业 Agent 共用
 */
@Data
@TableName("tb_agent_session")
public class AgentSession {

    /** 雪花 ID，兼作会话编号 */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 会话所属用户 */
    private Long userId;

    /** Agent id */
    private Long agentId;

    /** 会话标题 */
    private String title;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
