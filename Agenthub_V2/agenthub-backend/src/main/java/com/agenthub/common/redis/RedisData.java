package com.agenthub.common.redis;

import lombok.Data;

import java.time.LocalDateTime;

/**
 * 带逻辑过期时间的缓存包装（沿用原黑马点评项目 RedisData 方案）
 */
@Data
public class RedisData {

    private LocalDateTime expireTime;
    private Object data;
}
