package com.agenthub.user.dto;

import lombok.Data;

/**
 * 用户资料修改请求
 */
@Data
public class UserProfileDTO {

    /** 昵称 */
    private String nickName;

    /** 头像 */
    private String icon;

    /** 个人介绍 */
    private String introduce;
}
