package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

import java.util.HashMap;
import java.util.Map;

/**
 * 模型计费配置（B. 计费与运营）：
 * 按模型区分「输入/输出 每千 Token 折合的平台积分」，实现差异化定价；
 * 默认模型保持 1000/1000（等价 V1 的 1 Token = 1 积分），保证兼容。
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.pricing")
public class PricingProperties {

    /** 模型标识 -> 单价 */
    private Map<String, ModelPrice> models = new HashMap<>();

    /** 未配置模型使用的默认单价 */
    private ModelPrice defaultPrice = new ModelPrice();

    @Data
    public static class ModelPrice {
        /** 输入 Token 单价：每千 Token 折合积分 */
        private double inputCreditsPer1k = 1000.0;
        /** 输出 Token 单价：每千 Token 折合积分 */
        private double outputCreditsPer1k = 1000.0;
    }

    /** 获取模型单价（未配置回退默认） */
    public ModelPrice forModel(String model) {
        if (model == null) {
            return defaultPrice;
        }
        ModelPrice price = models.get(model);
        return price != null ? price : defaultPrice;
    }

    /** 计算 Token 用量的积分成本（向上取整） */
    public long cost(String model, long inputTokens, long outputTokens) {
        ModelPrice price = forModel(model);
        double cost = inputTokens * price.getInputCreditsPer1k() / 1000.0
                + outputTokens * price.getOutputCreditsPer1k() / 1000.0;
        return (long) Math.ceil(cost);
    }
}
