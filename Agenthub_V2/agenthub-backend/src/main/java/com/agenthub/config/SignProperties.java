package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * 签到奖励配置（方案 3.2：V1 每日奖励额度由应用配置提供，不单独建奖励规则表）
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.sign")
public class SignProperties {

    /** 每日签到奖励额度（Token 点数），默认 500 */
    private int rewardQuota = 500;
}
