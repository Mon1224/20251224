package com.agenthub.workflow.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 工作流评论表 tb_workflow_comment（原 tb_blog_comments 改造）：
 * parent_id 指向一级评论，answer_id 指向被回复评论
 */
@Data
@TableName("tb_workflow_comment")
public class WorkflowComment {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 评论用户 id */
    private Long userId;

    /** 工作流 id */
    private Long workflowId;

    /** 一级评论 id（一级评论为 0） */
    private Long parentId;

    /** 回复的评论 id */
    private Long answerId;

    /** 评论内容 */
    private String content;

    /** 点赞数 */
    private Integer liked;

    /** 状态，0：正常，1：被举报，2：禁止查看 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
