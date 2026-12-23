package com.agenthub.commerce.service;

import com.agenthub.common.result.Result;

/**
 * Token 套餐订单服务：普通购买、秒杀抢购、模拟支付、取消、查询
 */
public interface PackageOrderService {

    /** 普通购买：同步创建订单（秒杀套餐需走抢购通道） */
    Result create(Long packageId);

    /** 限量抢购：Lua 原子预扣 + 异步建单，返回订单号（落库后可查详情） */
    Result seckill(Long packageId);

    /** 模拟支付：订单状态 CAS + 额度入账 + 流水写入（同一事务，幂等） */
    Result pay(Long orderId);

    /** 取消未支付订单（秒杀订单恢复库存与限购资格） */
    Result cancel(Long orderId);

    /** 我的订单分页 */
    Result page(Integer current, Integer status);

    /** 订单详情（含套餐标题，校验归属） */
    Result detail(Long orderId);

    /** 关闭超时未支付订单（定时任务/巡检调用），返回关闭数量 */
    int closeExpiredOrders();

    /** 秒杀库存对账：以 MySQL 为准修复 Redis 缓存，返回修复数量 */
    int reconcileSeckillStock();
}
