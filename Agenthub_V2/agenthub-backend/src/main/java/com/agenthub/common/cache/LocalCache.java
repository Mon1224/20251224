package com.agenthub.common.cache;

import com.github.benmanes.caffeine.cache.Cache;
import com.github.benmanes.caffeine.cache.Caffeine;
import org.springframework.stereotype.Component;

import java.util.concurrent.TimeUnit;

/**
 * 本地一级缓存（E. Caffeine + Redis 两级缓存）：
 * 热点数据（Agent 详情、分类列表）先查本地，未命中再走 Redis/DB；写操作同时失效两级。
 */
@Component
public class LocalCache {

    private final Cache<String, Object> cache = Caffeine.newBuilder()
            .maximumSize(5000)
            .expireAfterWrite(60, TimeUnit.SECONDS)
            .build();

    public Object get(String key) {
        return cache.getIfPresent(key);
    }

    public void put(String key, Object value) {
        if (value != null) {
            cache.put(key, value);
        }
    }

    public void invalidate(String key) {
        cache.invalidate(key);
    }
}
