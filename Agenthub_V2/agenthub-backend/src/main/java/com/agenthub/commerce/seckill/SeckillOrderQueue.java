package com.agenthub.commerce.seckill;

import jakarta.annotation.PostConstruct;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * 秒杀异步建单队列（默认消息通道，agenthub.mq.enabled=false 或未配置时启用）：
 * 单线程消费保证同一队列串行落库；实现 SeckillOrderDispatcher 接口，
 * 开启 RocketMQ 时由 RocketMqSeckillDispatcher 接管。
 */
@Slf4j
@Component
@ConditionalOnProperty(name = "agenthub.mq.enabled", havingValue = "false", matchIfMissing = true)
public class SeckillOrderQueue implements SeckillOrderDispatcher {

    /** 队列容量（与大促峰值匹配，满则拒绝） */
    private static final BlockingQueue<SeckillOrderTask> QUEUE = new ArrayBlockingQueue<>(1024 * 100);

    private final ExecutorService consumer = Executors.newSingleThreadExecutor(
            r -> new Thread(r, "seckill-order-consumer"));

    @Resource
    private SeckillOrderProcessor processor;

    @PostConstruct
    public void start() {
        consumer.submit(() -> {
            while (!Thread.currentThread().isInterrupted()) {
                try {
                    SeckillOrderTask task = QUEUE.take();
                    processor.process(task);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (Exception e) {
                    log.error("秒杀订单消费异常", e);
                }
            }
        });
        log.info("秒杀订单消费线程已启动（通道：blocking-queue）");
    }

    /** 提交异步建单任务，队列满时拒绝 */
    @Override
    public void submit(SeckillOrderTask task) {
        if (!QUEUE.offer(task)) {
            throw new IllegalStateException("抢购请求过多，请稍后再试");
        }
    }

    @Override
    public String channel() {
        return "blocking-queue";
    }
}
