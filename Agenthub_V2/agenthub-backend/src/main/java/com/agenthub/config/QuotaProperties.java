package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * 额度计量配置（方案 6.5）：
 * tokens-per-credit 控制 Token 与平台额度的换算，max-output-tokens 用于冻结时的输出上限预估
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.quota")
public class QuotaProperties {

    /** 多少 Token 折合 1 点平台额度（默认 1:1） */
    private double tokensPerCredit = 1.0;

    /** 预估算出 Token 上限（与模型 maxTokens 配置保持一致） */
    private int maxOutputTokens = 2048;
}
