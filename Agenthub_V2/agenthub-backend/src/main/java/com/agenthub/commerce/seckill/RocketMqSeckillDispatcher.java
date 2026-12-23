package com.agenthub.commerce.seckill;

import cn.hutool.json.JSONUtil;
import com.agenthub.config.MqProperties;
import jakarta.annotation.PostConstruct;
import jakarta.annotation.PreDestroy;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.apache.rocketmq.client.producer.DefaultMQProducer;
import org.apache.rocketmq.client.producer.SendResult;
import org.apache.rocketmq.common.message.Message;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import java.nio.charset.StandardCharsets;

/**
 * RocketMQ 秒杀消息生产者（agenthub.mq.enabled=true 时启用）：
 * 发送失败时降级为本地同步处理，保证秒杀订单不丢。
 */
@Slf4j
@Component
@ConditionalOnProperty(name = "agenthub.mq.enabled", havingValue = "true")
public class RocketMqSeckillDispatcher implements SeckillOrderDispatcher {

    @Resource
    private MqProperties mqProperties;
    @Resource
    private SeckillOrderProcessor processor;

    private DefaultMQProducer producer;

    @PostConstruct
    public void start() throws Exception {
        producer = new DefaultMQProducer(mqProperties.getProducerGroup());
        producer.setNamesrvAddr(mqProperties.getNamesrvAddr());
        producer.setSendMsgTimeout(3000);
        producer.setRetryTimesWhenSendFailed(2);
        producer.start();
        log.info("RocketMQ 生产者启动成功，namesrv={}，topic={}",
                mqProperties.getNamesrvAddr(), mqProperties.getTopic());
    }

    @Override
    public void submit(SeckillOrderTask task) {
        try {
            Message message = new Message(mqProperties.getTopic(), "seckill",
                    String.valueOf(task.getOrderId()),
                    JSONUtil.toJsonStr(task).getBytes(StandardCharsets.UTF_8));
            SendResult result = producer.send(message);
            log.info("秒杀消息发送成功，orderId={}，msgId={}，status={}",
                    task.getOrderId(), result.getMsgId(), result.getSendStatus());
        } catch (Exception e) {
            // 发送失败降级：本地同步建单，避免用户已抢到但订单丢失
            log.error("RocketMQ 发送失败，降级本地处理，orderId={}", task.getOrderId(), e);
            processor.process(task);
        }
    }

    @Override
    public String channel() {
        return "rocketmq";
    }

    @PreDestroy
    public void stop() {
        if (producer != null) {
            producer.shutdown();
        }
    }
}
