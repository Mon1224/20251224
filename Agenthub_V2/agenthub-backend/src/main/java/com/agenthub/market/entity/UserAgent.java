package com.agenthub.market.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户添加的 Agent 表 tb_user_agent（新增，结构仿 tb_follow），用户工作台
 */
@Data
@TableName("tb_user_agent")
public class UserAgent {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 用户 id */
    private Long userId;

    /** Agent id */
    private Long agentId;

    private LocalDateTime createTime;
}
