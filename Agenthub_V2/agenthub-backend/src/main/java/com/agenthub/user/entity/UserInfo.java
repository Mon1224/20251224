package com.agenthub.user.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDate;
import java.time.LocalDateTime;

/**
 * 用户信息与额度钱包表 tb_user_info：
 * 沿用原表字段，credits 升级为可用额度（Token 点数），frozen_quota 为冻结额度，兼作用户钱包
 */
@Data
@TableName("tb_user_info")
public class UserInfo {

    /** 主键，用户 id */
    @TableId(value = "user_id", type = IdType.INPUT)
    private Long userId;

    /** 城市名称 */
    private String city;

    /** 个人介绍 */
    private String introduce;

    /** 粉丝数量 */
    private Integer fans;

    /** 关注的人的数量 */
    private Integer followee;

    /** 性别，0：男，1：女 */
    private Integer gender;

    /** 生日 */
    private LocalDate birthday;

    /** 可用额度（Token 点数），兼作用户钱包余额 */
    private Long credits;

    /** 冻结额度（Token 点数），AI 任务提交时预占 */
    private Long frozenQuota;

    /** 会员级别，0~9 级，0 代表未开通会员 */
    private Integer level;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
