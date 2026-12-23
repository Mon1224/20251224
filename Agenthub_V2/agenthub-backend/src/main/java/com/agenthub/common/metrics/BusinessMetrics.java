package com.agenthub.common.metrics;

import io.micrometer.core.instrument.Counter;
import io.micrometer.core.instrument.MeterRegistry;
import org.springframework.stereotype.Component;

/**
 * 业务指标（F. 监控）：限流拒绝、任务完成等自定义计数器，
 * 通过 /actuator/metrics 暴露，便于接入 Prometheus/Grafana。
 */
@Component
public class BusinessMetrics {

    private final Counter rateLimited;
    private final Counter aiTaskCompleted;

    public BusinessMetrics(MeterRegistry registry) {
        this.rateLimited = Counter.builder("agenthub.ratelimit.rejected")
                .description("被限流拒绝的请求数").register(registry);
        this.aiTaskCompleted = Counter.builder("agenthub.ai.task.completed")
                .description("成功完成的 AI 任务数").register(registry);
    }

    public void rateLimited() {
        rateLimited.increment();
    }

    public void aiTaskCompleted() {
        aiTaskCompleted.increment();
    }
}
