package com.agenthub.common.ratelimit;

import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.metrics.BusinessMetrics;
import jakarta.annotation.Resource;
import jakarta.servlet.http.HttpServletRequest;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;
import org.springframework.web.context.request.RequestContextHolder;
import org.springframework.web.context.request.ServletRequestAttributes;

import java.time.Duration;
import java.util.concurrent.ThreadLocalRandom;

/**
 * 限流切面：Redis ZSet 滑动窗口，按用户（未登录回退 IP）计数。
 */
@Aspect
@Component
public class RateLimitAspect {

    private static final String KEY_PREFIX = "rate:";

    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private BusinessMetrics businessMetrics;

    @Around("@annotation(rateLimit)")
    public Object around(ProceedingJoinPoint joinPoint, RateLimit rateLimit) throws Throwable {
        String key = KEY_PREFIX + rateLimit.name() + ":" + principal();
        long now = System.currentTimeMillis();
        long windowStart = now - rateLimit.windowSeconds() * 1000L;
        stringRedisTemplate.opsForZSet().removeRangeByScore(key, 0, windowStart);
        Long count = stringRedisTemplate.opsForZSet().zCard(key);
        if (count != null && count >= rateLimit.limit()) {
            businessMetrics.rateLimited();
            throw new BizException("操作过于频繁，请稍后再试");
        }
        stringRedisTemplate.opsForZSet().add(key,
                now + ":" + ThreadLocalRandom.current().nextInt(100000), now);
        stringRedisTemplate.expire(key, Duration.ofSeconds(rateLimit.windowSeconds() + 1L));
        return joinPoint.proceed();
    }

    private String principal() {
        Long userId = UserHolder.getUserId();
        if (userId != null) {
            return "u" + userId;
        }
        ServletRequestAttributes attributes = (ServletRequestAttributes) RequestContextHolder.getRequestAttributes();
        if (attributes != null) {
            HttpServletRequest request = attributes.getRequest();
            String forwarded = request.getHeader("X-Forwarded-For");
            return "ip" + (forwarded != null && !forwarded.isBlank()
                    ? forwarded.split(",")[0].trim() : request.getRemoteAddr());
        }
        return "unknown";
    }
}
