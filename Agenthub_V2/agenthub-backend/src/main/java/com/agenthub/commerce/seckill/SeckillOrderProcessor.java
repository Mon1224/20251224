package com.agenthub.commerce.seckill;

import com.agenthub.commerce.entity.Package;
import com.agenthub.commerce.entity.PackageOrder;
import com.agenthub.commerce.entity.SeckillPackage;
import com.agenthub.commerce.mapper.PackageMapper;
import com.agenthub.commerce.mapper.PackageOrderMapper;
import com.agenthub.commerce.mapper.SeckillPackageMapper;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Component;

import java.util.List;

/**
 * 秒杀异步建单处理器（方案 6.3）：
 * Redis Lua 预扣成功后，在消费线程中完成
 * 1) 一人一单数据库兜底校验
 * 2) UPDATE tb_seckill_package SET stock = stock - 1 WHERE stock > 0 条件更新防超卖
 * 3) 落库订单
 * 任一步失败按补偿策略回滚 Redis 预扣（库存 +1、限购计数 -1）。
 */
@Slf4j
@Component
public class SeckillOrderProcessor {

    @Resource
    private PackageOrderMapper orderMapper;
    @Resource
    private PackageMapper packageMapper;
    @Resource
    private SeckillPackageMapper seckillPackageMapper;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    public void process(SeckillOrderTask task) {
        // 幂等：MQ 至少一次投递，同一 orderId 已落库则直接确认（不重复扣减/补偿）
        if (orderMapper.selectById(task.getOrderId()) != null) {
            log.info("秒杀订单已存在，跳过重复消息，orderId={}", task.getOrderId());
            return;
        }
        boolean stockDecremented = false;
        try {
            // 1. 一人一单兜底：同一用户对该套餐已有有效订单（未支付/已支付）则放弃本次；
            //    已关闭订单不拦截，允许取消后重新购买
            Long count = orderMapper.selectCount(Wrappers.<PackageOrder>lambdaQuery()
                    .eq(PackageOrder::getUserId, task.getUserId())
                    .eq(PackageOrder::getPackageId, task.getPackageId())
                    .in(PackageOrder::getStatus,
                            List.of(SystemConstants.ORDER_STATUS_UNPAID, SystemConstants.ORDER_STATUS_PAID)));
            if (count != null && count > 0) {
                log.warn("重复秒杀订单被拦截，userId={}, packageId={}", task.getUserId(), task.getPackageId());
                rollback(task, false);
                return;
            }

            // 2. 条件更新库存，失败说明 MySQL 库存已耗尽（Redis 与 DB 漂移兜底）
            int rows = seckillPackageMapper.update(null, Wrappers.<SeckillPackage>lambdaUpdate()
                    .eq(SeckillPackage::getPackageId, task.getPackageId())
                    .gt(SeckillPackage::getStock, 0)
                    .setSql("stock = stock - 1"));
            if (rows == 0) {
                log.warn("MySQL 库存不足，回滚 Redis 预扣，packageId={}", task.getPackageId());
                rollback(task, false);
                return;
            }
            stockDecremented = true;

            // 3. 落库订单（价格与额度快照）
            Package pkg = packageMapper.selectById(task.getPackageId());
            PackageOrder order = new PackageOrder();
            order.setId(task.getOrderId());
            order.setUserId(task.getUserId());
            order.setPackageId(task.getPackageId());
            order.setPrice(pkg == null ? 0L : pkg.getPayValue());
            order.setQuota(pkg == null ? 0L : pkg.getActualValue());
            order.setPayType(SystemConstants.PAY_TYPE_MOCK);
            order.setStatus(SystemConstants.ORDER_STATUS_UNPAID);
            orderMapper.insert(order);
            log.info("秒杀订单创建成功，orderId={}", task.getOrderId());
        } catch (Exception e) {
            log.error("秒杀订单落库失败，orderId={}", task.getOrderId(), e);
            rollback(task, stockDecremented);
        }
    }

    /**
     * 补偿：DB 库存已扣则恢复，Redis 库存与限购计数回滚（方案 8.4 补偿边界）
     */
    private void rollback(SeckillOrderTask task, boolean stockDecremented) {
        if (stockDecremented) {
            seckillPackageMapper.update(null, Wrappers.<SeckillPackage>lambdaUpdate()
                    .eq(SeckillPackage::getPackageId, task.getPackageId())
                    .setSql("stock = stock + 1"));
        }
        String userKey = RedisConstants.SECKILL_USER_KEY + task.getPackageId();
        try {
            String field = String.valueOf(task.getUserId());
            Long v = stringRedisTemplate.opsForHash().increment(userKey, field, -1);
            if (v != null && v < 0) {
                stringRedisTemplate.opsForHash().delete(userKey, field);
            }
            stringRedisTemplate.opsForValue().increment(
                    RedisConstants.SECKILL_STOCK_KEY + task.getPackageId());
        } catch (Exception e) {
            log.error("Redis 预扣补偿失败，需巡检修复，task={}", task, e);
        }
    }
}
