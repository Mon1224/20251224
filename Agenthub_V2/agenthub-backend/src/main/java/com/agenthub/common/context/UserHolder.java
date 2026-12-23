package com.agenthub.common.context;

import com.agenthub.common.dto.UserDTO;

/**
 * 当前登录用户上下文（ThreadLocal），沿用原黑马点评项目 UserHolder 模式
 */
public class UserHolder {

    private static final ThreadLocal<UserDTO> HOLDER = new ThreadLocal<>();

    public static void save(UserDTO user) {
        HOLDER.set(user);
    }

    public static UserDTO getUser() {
        return HOLDER.get();
    }

    public static Long getUserId() {
        UserDTO user = HOLDER.get();
        return user == null ? null : user.getId();
    }

    /** 当前登录用户是否为管理员 */
    public static boolean isAdmin() {
        UserDTO user = HOLDER.get();
        return user != null && "ADMIN".equalsIgnoreCase(user.getRole());
    }

    public static void remove() {
        HOLDER.remove();
    }

    private UserHolder() {
    }
}
