package com.agenthub.config;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * 平台运营配置（B. 计费与运营 / C. 可靠性）
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.platform")
public class PlatformProperties {

    /** 平台月度模型成本预算（积分），用于运营成本控制与告警 */
    private long monthlyBudgetCredits = 100_000_000L;

    /** AI 任务执行超时（分钟），超时任务由监督任务自动失败并释放冻结额度 */
    private int taskTimeoutMinutes = 10;

    /** 单用户最大并发任务数（排队中 + 执行中） */
    private int maxUserTasks = 3;
}
