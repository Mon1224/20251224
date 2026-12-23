package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * RocketMQ 配置（C. 消息与可靠性）：
 * enabled=false 使用进程内阻塞队列；true 使用 RocketMQ 生产/消费。
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.mq")
public class MqProperties {

    /** 是否启用 RocketMQ（false 时使用阻塞队列） */
    private boolean enabled = false;

    /** NameServer 地址 */
    private String namesrvAddr = "127.0.0.1:9876";

    /** 秒杀订单 topic */
    private String topic = "agenthub-seckill-order";

    /** 生产者组 */
    private String producerGroup = "agenthub-seckill-producer";

    /** 消费者组 */
    private String consumerGroup = "agenthub-seckill-consumer";
}
