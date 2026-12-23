package com.agenthub.market.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * Agent 分类表 tb_agent_type（原 tb_shop_type 改造，结构与字段原样）
 */
@Data
@TableName("tb_agent_type")
public class AgentType {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 分类名称 */
    private String name;

    /** 图标 */
    private String icon;

    /** 展示顺序 */
    private Integer sort;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
