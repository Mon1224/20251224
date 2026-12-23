package com.agenthub.common.dto;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

/**
 * 登录用户精简信息，缓存于 Redis 会话并通过 ThreadLocal 传递
 */
@Data
@NoArgsConstructor
@AllArgsConstructor
public class UserDTO {

    private Long id;
    private String nickName;
    private String icon;
    /** 角色：USER / ADMIN（管理后台鉴权使用） */
    private String role;
}
