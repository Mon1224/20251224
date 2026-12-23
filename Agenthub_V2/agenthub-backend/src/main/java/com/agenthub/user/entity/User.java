package com.agenthub.user.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户表 tb_user：沿用原表字段（phone/password/nick_name/icon），新增 role/status
 */
@Data
@TableName("tb_user")
public class User {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 手机号码 */
    private String phone;

    /** 密码，加密存储（V1 短信登录暂不使用） */
    private String password;

    /** 昵称，默认是用户id */
    private String nickName;

    /** 人物头像 */
    private String icon;

    /** 角色，USER：普通用户；ADMIN：管理员 */
    private String role;

    /** 状态，1：正常；0：禁用 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
