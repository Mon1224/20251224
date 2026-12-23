package com.agenthub.knowledge.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户知识库 tb_knowledge_base（V2 增强：支持多知识库管理）
 */
@Data
@TableName("tb_knowledge_base")
public class KnowledgeBase {

    /** 雪花 ID */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 所属用户 */
    private Long userId;

    /** 知识库名称 */
    private String name;

    /** 描述 */
    private String description;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
