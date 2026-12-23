package com.agenthub.common.util;

import cn.hutool.core.util.BooleanUtil;
import cn.hutool.json.JSONUtil;
import com.agenthub.common.redis.RedisData;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;

/**
 * Redis 缓存工具（迁移自原黑马点评项目）：
 * - queryWithPassThrough：缓存空值方案防缓存穿透
 * - queryWithLogicalExpire：逻辑过期 + 互斥锁异步重建防缓存击穿
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class CacheClient {

    private final StringRedisTemplate stringRedisTemplate;

    /** 缓存重建线程池 */
    private static final ExecutorService CACHE_REBUILD_EXECUTOR = Executors.newFixedThreadPool(10);

    public void set(String key, Object value, Long time, TimeUnit unit) {
        stringRedisTemplate.opsForValue().set(key, JSONUtil.toJsonStr(value), time, unit);
    }

    public void setWithLogicalExpire(String key, Object value, Long time, TimeUnit unit) {
        RedisData redisData = new RedisData();
        redisData.setData(value);
        // 逻辑过期时间加 0~5 分钟随机抖动，避免热点 key 同时过期引发集中重建（缓存雪崩）
        long ttlSeconds = unit.toSeconds(time) + ThreadLocalRandom.current().nextLong(0, 300);
        redisData.setExpireTime(LocalDateTime.now().plusSeconds(ttlSeconds));
        stringRedisTemplate.opsForValue().set(key, JSONUtil.toJsonStr(redisData));
    }

    /**
     * 缓存穿透防护：查缓存未命中则查库并回填，空结果也缓存短 TTL
     */
    public <R, ID> R queryWithPassThrough(
            String keyPrefix, ID id, Class<R> type, Function<ID, R> dbFallback,
            Long time, TimeUnit unit) {
        String key = keyPrefix + id;
        String json = stringRedisTemplate.opsForValue().get(key);
        if (json != null) {
            // 命中空值缓存
            if (json.isEmpty() || "null".equals(json)) {
                return null;
            }
            return JSONUtil.toBean(json, type);
        }
        R r = dbFallback.apply(id);
        if (r == null) {
            stringRedisTemplate.opsForValue().set(key, "", 2, TimeUnit.MINUTES);
            return null;
        }
        set(key, r, time, unit);
        return r;
    }

    /**
     * 逻辑过期 + 互斥锁：命中未过期直接返回；过期则尝试获锁，获锁线程异步重建，其余线程先返回旧数据
     */
    public <R, ID> R queryWithLogicalExpire(
            String keyPrefix, ID id, Class<R> type,
            Function<ID, R> dbFallback, Long time, TimeUnit unit) {
        String key = keyPrefix + id;
        String json = stringRedisTemplate.opsForValue().get(key);
        if (json == null || json.isEmpty()) {
            return null;
        }
        RedisData redisData = JSONUtil.toBean(json, RedisData.class);
        R r = JSONUtil.toBean(JSONUtil.toJsonStr(redisData.getData()), type);
        LocalDateTime expireTime = redisData.getExpireTime();
        if (expireTime != null && expireTime.isAfter(LocalDateTime.now())) {
            return r;
        }
        // 已过期，尝试获取互斥锁
        String lockKey = com.agenthub.common.constant.RedisConstants.LOCK_AGENT_KEY + id;
        boolean locked = BooleanUtil.isTrue(stringRedisTemplate.opsForValue().setIfAbsent(lockKey, "1", 10, TimeUnit.SECONDS));
        if (locked) {
            CACHE_REBUILD_EXECUTOR.submit(() -> {
                try {
                    rebuild(key, id, dbFallback, time, unit);
                } catch (Exception e) {
                    log.error("缓存重建失败，key={}", key, e);
                } finally {
                    stringRedisTemplate.delete(lockKey);
                }
            });
        }
        return r;
    }

    private <R, ID> void rebuild(String key, ID id, Function<ID, R> dbFallback, Long time, TimeUnit unit) {
        R r = dbFallback.apply(id);
        if (r != null) {
            setWithLogicalExpire(key, r, time, unit);
        }
    }
}
