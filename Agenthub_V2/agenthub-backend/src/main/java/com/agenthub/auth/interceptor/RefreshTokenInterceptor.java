package com.agenthub.auth.interceptor;

import cn.hutool.core.bean.BeanUtil;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.dto.UserDTO;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;
import lombok.RequiredArgsConstructor;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.web.servlet.HandlerInterceptor;

import java.time.Duration;
import java.util.Map;

/**
 * 刷新登录会话拦截器（最外层）：
 * 每个请求尝试从 Redis 会话恢复用户到 UserHolder，并刷新会话有效期；
 * afterCompletion 中清理 ThreadLocal，防止线程复用污染。
 */
@RequiredArgsConstructor
public class RefreshTokenInterceptor implements HandlerInterceptor {

    private final StringRedisTemplate stringRedisTemplate;

    @Override
    public boolean preHandle(HttpServletRequest request, HttpServletResponse response, Object handler) {
        String token = request.getHeader(RedisConstants.AUTH_TOKEN_HEADER);
        if (token == null || token.isBlank()) {
            return true;
        }
        String key = RedisConstants.LOGIN_USER_KEY + token;
        Map<Object, Object> userMap = stringRedisTemplate.opsForHash().entries(key);
        if (userMap.isEmpty()) {
            return true;
        }
        UserDTO userDTO = BeanUtil.fillBeanWithMap(userMap, new UserDTO(), false);
        // 管理后台禁用的用户：会话立即失效（不写入 UserHolder，由 LoginInterceptor 返回 401）
        if (Boolean.TRUE.equals(stringRedisTemplate.hasKey(
                RedisConstants.USER_DISABLED_KEY + userDTO.getId()))) {
            return true;
        }
        UserHolder.save(userDTO);
        stringRedisTemplate.expire(key, Duration.ofMinutes(RedisConstants.LOGIN_USER_TTL));
        return true;
    }

    @Override
    public void afterCompletion(HttpServletRequest request, HttpServletResponse response, Object handler, Exception ex) {
        UserHolder.remove();
    }
}
