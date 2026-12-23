package com.agenthub.commerce.task;

import com.agenthub.commerce.service.PackageOrderService;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

/**
 * 秒杀运维定时任务（方案 8.3 定期巡检与对账）：
 * - 每分钟关闭超时未支付订单并恢复秒杀库存/限购资格
 * - 每 5 分钟对账秒杀库存缓存，以 MySQL 为准修复 Redis
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class SeckillOpsTask {

    private final PackageOrderService packageOrderService;

    @Scheduled(fixedDelay = 60_000)
    public void closeExpiredOrders() {
        int closed = packageOrderService.closeExpiredOrders();
        if (closed > 0) {
            log.info("自动关闭超时未支付订单 {} 笔", closed);
        }
    }

    @Scheduled(fixedDelay = 300_000)
    public void reconcileSeckillStock() {
        int fixed = packageOrderService.reconcileSeckillStock();
        if (fixed > 0) {
            log.warn("秒杀库存缓存对账修复 {} 处（以 MySQL 为准）", fixed);
        }
    }
}
