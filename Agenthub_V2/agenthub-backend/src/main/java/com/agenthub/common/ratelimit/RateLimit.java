package com.agenthub.common.ratelimit;

import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

/**
 * 用户级滑动窗口限流（E. 多层限流）：
 * 以当前用户（未登录按 IP）为维度，Redis ZSet 记录时间戳，超过 limit 次/窗口则拒绝。
 */
@Target(ElementType.METHOD)
@Retention(RetentionPolicy.RUNTIME)
public @interface RateLimit {

    /** 限流名称（用于 Redis key） */
    String name();

    /** 窗口内最大请求数 */
    int limit() default 10;

    /** 窗口长度（秒） */
    int windowSeconds() default 60;
}
