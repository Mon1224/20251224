package com.agenthub.workflow.service;

import com.agenthub.common.result.Result;
import com.agenthub.workflow.dto.WorkflowCommentDTO;

/**
 * 工作流评论服务
 */
public interface WorkflowCommentService {

    /** 发表评论或回复 */
    Result add(WorkflowCommentDTO dto);

    /** 分页查询工作流评论（含评论者信息与当前用户点赞状态） */
    Result list(Long workflowId, Integer current);

    /** 评论点赞 / 取消点赞（Redis ZSet 判重 + liked 冗余计数） */
    Result like(Long commentId);
}
