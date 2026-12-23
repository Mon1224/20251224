package com.agenthub.ai.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import lombok.Data;

/**
 * 提交 AI 任务请求
 */
@Data
public class TaskSubmitDTO {

    @NotNull(message = "会话 id 不能为空")
    private Long sessionId;

    @NotBlank(message = "输入内容不能为空")
    private String prompt;

    /** 引用的文档 id，多个以","隔开（可选） */
    private String documentIds;

    /** 幂等键（可选）：同一用户相同 key 重复提交返回同一任务 */
    private String idempotencyKey;
}
