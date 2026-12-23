package com.agenthub.auth.interceptor;

import com.agenthub.common.context.UserHolder;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import org.springframework.stereotype.Component;
import org.springframework.web.servlet.HandlerInterceptor;

import java.io.IOException;

/**
 * 管理后台权限拦截器：/admin/** 仅 ADMIN 角色可访问。
 * 登录拦截器（order=1）先保证已登录；本拦截器（order=2）再做角色校验。
 */
@Component
public class AdminInterceptor implements HandlerInterceptor {

    @Override
    public boolean preHandle(HttpServletRequest request, HttpServletResponse response, Object handler)
            throws IOException {
        if (!UserHolder.isAdmin()) {
            response.setStatus(403);
            response.setContentType("application/json;charset=UTF-8");
            response.getWriter().write("{\"success\":false,\"error\":\"需要管理员权限\"}");
            return false;
        }
        return true;
    }
}
