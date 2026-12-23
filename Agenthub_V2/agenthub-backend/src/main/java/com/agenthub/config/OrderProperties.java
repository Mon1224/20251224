package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * 订单与抢购配置
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.order")
public class OrderProperties {

    /** 未支付订单自动关闭时间（分钟） */
    private int payTimeoutMinutes = 15;
}
