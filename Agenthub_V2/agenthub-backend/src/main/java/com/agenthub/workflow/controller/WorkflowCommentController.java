package com.agenthub.workflow.controller;

import com.agenthub.common.ratelimit.RateLimit;
import com.agenthub.common.result.Result;
import com.agenthub.workflow.dto.WorkflowCommentDTO;
import com.agenthub.workflow.service.WorkflowCommentService;
import jakarta.annotation.Resource;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 工作流评论接口（对应原项目 /blog-comments 路由）
 */
@RestController
@RequestMapping("/workflow-comments")
public class WorkflowCommentController {

    @Resource
    private WorkflowCommentService commentService;

    /**
     * 发表评论或回复
     */
    @PostMapping
    @RateLimit(name = "comment", limit = 10, windowSeconds = 60)
    public Result add(@Valid @RequestBody WorkflowCommentDTO dto) {
        return commentService.add(dto);
    }

    /**
     * 分页查询工作流评论
     */
    @GetMapping("/of/{workflowId}")
    public Result list(@PathVariable("workflowId") Long workflowId,
                       @RequestParam(value = "current", defaultValue = "1") Integer current) {
        return commentService.list(workflowId, current);
    }

    /**
     * 评论点赞 / 取消点赞
     */
    @PutMapping("/like/{id}")
    public Result like(@PathVariable("id") Long commentId) {
        return commentService.like(commentId);
    }
}
