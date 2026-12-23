package com.agenthub.ai.executor;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * 模型调用限流（E. 模型 RPM 保护）：进程内滑动窗口，默认每分钟 60 次；
 * 超限任务快速失败，避免打爆上游模型配额。
 */
@Component
public class ModelRateLimiter {

    private final Deque<Long> timestamps = new ArrayDeque<>();

    @Value("${agenthub.platform.model-rpm:60}")
    private int rpm = 60;

    /** 尝试获取一次调用许可 */
    public synchronized boolean tryAcquire() {
        long now = System.currentTimeMillis();
        while (!timestamps.isEmpty() && now - timestamps.peekFirst() > 60_000L) {
            timestamps.pollFirst();
        }
        if (timestamps.size() >= rpm) {
            return false;
        }
        timestamps.addLast(now);
        return true;
    }
}
