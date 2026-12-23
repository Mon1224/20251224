package com.agenthub.auth.service;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.result.Result;
import jakarta.servlet.http.HttpServletRequest;

/**
 * 用户认证服务：短信验证码、登录注册（首次登录初始化额度钱包）、登出
 */
public interface UserService {

    /** 发送短信验证码（阶段 0 为 Mock 发送：验证码写入 Redis 并输出到日志） */
    Result sendCode(String phone);

    /** 手机号+验证码登录，新手机号自动注册并初始化额度钱包，返回登录 token */
    Result login(LoginFormDTO loginForm);

    /** 退出登录，删除当前请求头 token 对应的 Redis 会话 */
    Result logout(HttpServletRequest request);
}
