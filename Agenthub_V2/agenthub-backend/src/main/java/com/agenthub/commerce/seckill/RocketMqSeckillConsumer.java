package com.agenthub.commerce.seckill;

import cn.hutool.json.JSONUtil;
import com.agenthub.config.MqProperties;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.apache.rocketmq.client.consumer.DefaultMQPushConsumer;
import org.apache.rocketmq.client.consumer.listener.ConsumeConcurrentlyStatus;
import org.apache.rocketmq.client.consumer.listener.MessageListenerConcurrently;
import org.apache.rocketmq.common.message.MessageExt;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;

/**
 * RocketMQ 秒杀消息消费者（agenthub.mq.enabled=true 时启用）：
 * 消费失败返回 RECONSUME_LATER，由 Broker 重试；处理器按 orderId 幂等，重复投递不会重复建单。
 */
@Slf4j
@Component
@ConditionalOnProperty(name = "agenthub.mq.enabled", havingValue = "true")
public class RocketMqSeckillConsumer {

    @Resource
    private MqProperties mqProperties;
    @Resource
    private SeckillOrderProcessor processor;

    private DefaultMQPushConsumer consumer;

    @PostConstruct
    public void start() throws Exception {
        consumer = new DefaultMQPushConsumer(mqProperties.getConsumerGroup());
        consumer.setNamesrvAddr(mqProperties.getNamesrvAddr());
        consumer.subscribe(mqProperties.getTopic(), "*");
        consumer.registerMessageListener((MessageListenerConcurrently) (messages, context) -> {
            for (MessageExt message : messages) {
                try {
                    SeckillOrderTask task = JSONUtil.toBean(
                            new String(message.getBody(), StandardCharsets.UTF_8), SeckillOrderTask.class);
                    processor.process(task);
                } catch (Exception e) {
                    log.error("消费秒杀消息失败，msgId={}，将重试", message.getMsgId(), e);
                    return ConsumeConcurrentlyStatus.RECONSUME_LATER;
                }
            }
            return ConsumeConcurrentlyStatus.CONSUME_SUCCESS;
        });
        consumer.start();
        log.info("RocketMQ 消费者启动成功，group={}，topic={}",
                mqProperties.getConsumerGroup(), mqProperties.getTopic());
    }

    @PreDestroy
    public void stop() {
        if (consumer != null) {
            consumer.shutdown();
        }
    }
}
