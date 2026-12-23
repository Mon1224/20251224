package com.agenthub.workflow.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 工作流收藏表 tb_collect：收藏数冗余存于 tb_workflow.collect
 */
@Data
@TableName("tb_collect")
public class Collect {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 用户 id */
    private Long userId;

    /** 收藏的工作流 id */
    private Long workflowId;

    private LocalDateTime createTime;
}
