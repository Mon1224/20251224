package com.agenthub.market.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.math.BigDecimal;
import java.time.LocalDateTime;

/**
 * Agent 应用表 tb_agent（原 tb_shop 改造）：
 * 保留 name/type_id/images/sold/score，新增 AI 配置字段
 */
@Data
@TableName("tb_agent")
public class Agent {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** Agent 名称 */
    private String name;

    /** 分类 id */
    private Long typeId;

    /** 封面图片，多个以","隔开 */
    private String images;

    /** 简介 */
    private String introduce;

    /** 系统提示词 */
    private String systemPrompt;

    /** 使用的模型标识 */
    private String model;

    /** 模型温度 */
    private BigDecimal temperature;

    /** 可用工具白名单，多个以","隔开 */
    private String tools;

    /** 平台内置标记，1：内置 Agent */
    private Integer isSystem;

    /** 上架状态，1：上架；0：下架（管理后台控制） */
    private Integer status;

    /** 安装数量 */
    private Integer sold;

    /** 评分，1~5 分乘 10 存储 */
    private Integer score;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
