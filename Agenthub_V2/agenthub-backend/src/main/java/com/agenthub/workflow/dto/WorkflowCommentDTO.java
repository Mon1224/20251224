package com.agenthub.workflow.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import lombok.Data;

/**
 * 发表评论请求
 */
@Data
public class WorkflowCommentDTO {

    @NotNull(message = "工作流 id 不能为空")
    private Long workflowId;

    @NotBlank(message = "评论内容不能为空")
    private String content;

    /** 一级评论 id（发布一级评论时为空或 0） */
    private Long parentId;

    /** 回复的评论 id（回复时使用，为空则默认为 parentId） */
    private Long answerId;
}
