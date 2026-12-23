package com.agenthub.commerce.seckill;

import lombok.AllArgsConstructor;
import lombok.Data;

/**
 * 异步建单任务：Lua 预扣成功后提交给消费线程落库
 */
@Data
@AllArgsConstructor
public class SeckillOrderTask {

    /** 已分配的雪花订单号 */
    private Long orderId;

    private Long userId;

    private Long packageId;
}
