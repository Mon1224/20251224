package com.agenthub.commerce.seckill;

/**
 * 秒杀订单异步通道抽象（C. 消息与可靠性）：
 * 默认实现为进程内阻塞队列；后续接入 RocketMQ 时新增实现并切换配置即可，业务侧无需改动。
 */
public interface SeckillOrderDispatcher {

    /** 提交异步建单任务 */
    void submit(SeckillOrderTask task);

    /** 当前消息通道名称（用于运维观测） */
    String channel();
}
