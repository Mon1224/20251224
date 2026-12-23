package com.agenthub.workflow.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * Agent 工作流表 tb_workflow（原 tb_blog 改造）：
 * 用户发布可被其他用户点赞、收藏、评论的工作流
 */
@Data
@TableName("tb_workflow")
public class Workflow {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 发布用户 id */
    private Long userId;

    /** 标题 */
    private String title;

    /** 封面图片，最多 9 张，多张以","隔开 */
    private String images;

    /** 工作流内容（DSL 文本或 JSON 描述） */
    private String content;

    /** 点赞数量 */
    private Integer liked;

    /** 收藏数量 */
    private Integer collect;

    /** 评论数量 */
    private Integer comments;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
