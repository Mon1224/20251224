package com.agenthub.ai.quota;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.entity.PlatformCost;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.mapper.PlatformCostMapper;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.common.metrics.BusinessMetrics;
import com.agenthub.config.PricingProperties;
import com.agenthub.config.QuotaProperties;
import com.agenthub.notification.NotificationTypes;
import com.agenthub.notification.service.NotificationService;
import com.agenthub.user.entity.QuotaLog;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.QuotaLogMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

/**
 * 额度计量服务（V2 优化版）：
 * - 按「模型单价」差异化计费：输入/输出 Token 分别按每千 Token 积分折算（PricingProperties）
 * - 任务提交：按模型单价估算并冻结额度（credits → frozen_quota），余额不足拒绝
 * - 任务结束：成功按真实 Usage 结算（frozen 扣减、差额退回），失败/取消全额释放
 * - 计费追溯：任务记录模型快照；所有真实模型调用写入 tb_platform_cost（平台成本流水）
 * - 任务状态 CAS 与钱包、用户流水、平台成本流水在同一 MySQL 事务内完成，保证只结算一次
 */
@Slf4j
@Service
public class QuotaService {

    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private QuotaLogMapper quotaLogMapper;
    @Resource
    private PlatformCostMapper platformCostMapper;
    @Resource
    private RedisIdWorker redisIdWorker;
    @Resource
    private QuotaProperties quotaProperties;
    @Resource
    private PricingProperties pricingProperties;
    @Resource
    private PlatformTransactionManager transactionManager;
    @Resource
    private NotificationService notificationService;
    @Resource
    private BusinessMetrics businessMetrics;

    /** 预估冻结额度：输入按字符数一半粗估 token，输出按配置上限，按模型单价折算 */
    public long estimate(String model, String prompt) {
        int inputEstimate = (int) Math.ceil((prompt == null ? 0 : prompt.length()) / 2.0);
        return pricingProperties.cost(model, inputEstimate, quotaProperties.getMaxOutputTokens());
    }

    /**
     * 冻结额度：条件更新保证余额充足，钱包变动与流水同事务
     */
    public long freeze(long taskId, Long userId, String model, String prompt) {
        long amount = estimate(model, prompt);
        if (amount <= 0) {
            return 0;
        }
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.executeWithoutResult(status -> {
            int rows = userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                    .eq(UserInfo::getUserId, userId)
                    .ge(UserInfo::getCredits, amount)
                    .setSql("credits = credits - " + amount
                            + ", frozen_quota = frozen_quota + " + amount));
            if (rows == 0) {
                throw new BizException("额度不足，请先充值或签到后再试");
            }
            insertLog(userId, 3, -amount, "AI任务额度冻结 " + taskId);
        });
        return amount;
    }

    /**
     * 结束任务并结算额度：
     * 成功 → 按模型单价计算实际消费，frozen 扣减、差额退回；失败/取消 → 全额释放。
     * 无论用户侧是否收费（系统助手免费），真实 Token 用量均记录平台成本流水。
     * 返回 false 表示任务已被其他路径结束（幂等）。
     */
    public boolean finishTask(AgentTask task, int status, String result, String error,
                              int inputTokens, int outputTokens) {
        long reserved = task.getReservedQuota() == null ? 0 : task.getReservedQuota();
        boolean success = status == SystemConstants.AGENT_TASK_SUCCEEDED;
        String model = task.getModel();
        // 平台侧真实成本（不受冻结额度封顶）
        long platformCost = pricingProperties.cost(model, inputTokens, outputTokens);
        long actual = 0;
        if (success && reserved > 0) {
            // 用户侧实收：不超过冻结额度，避免透支
            actual = Math.min(platformCost, reserved);
        }
        final long actualCost = actual;
        final long platformCostFinal = platformCost;
        long refund = reserved - actual;

        boolean[] updated = {false};
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.executeWithoutResult(s -> {
            int rows = taskMapper.update(null, Wrappers.<AgentTask>lambdaUpdate()
                    .eq(AgentTask::getId, task.getId())
                    .in(AgentTask::getStatus,
                            SystemConstants.AGENT_TASK_QUEUED, SystemConstants.AGENT_TASK_RUNNING)
                    .set(AgentTask::getStatus, status)
                    .set(AgentTask::getResult, result)
                    .set(AgentTask::getErrorMessage, error == null ? null : truncate(error, 500))
                    .set(AgentTask::getInputTokens, inputTokens)
                    .set(AgentTask::getOutputTokens, outputTokens)
                    .set(AgentTask::getQuotaCost, actualCost));
            if (rows == 0) {
                log.warn("任务状态已变化，跳过结算，taskId={}", task.getId());
                return;
            }
            updated[0] = true;
            if (reserved > 0) {
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, task.getUserId())
                        .setSql("frozen_quota = IF(frozen_quota >= " + reserved
                                + ", frozen_quota - " + reserved + ", 0)"
                                + (refund > 0 ? ", credits = credits + " + refund : "")));
                if (refund > 0) {
                    insertLog(task.getUserId(), 4, refund,
                            (success ? "AI任务结算退回 " : "AI任务额度释放 ") + task.getId());
                }
            }
            // 平台模型成本流水（真实 Token 消耗，含系统助手）
            if (platformCostFinal > 0) {
                PlatformCost costRecord = new PlatformCost();
                costRecord.setId(redisIdWorker.nextId("pcost"));
                costRecord.setTaskId(task.getId());
                costRecord.setUserId(task.getUserId());
                costRecord.setAgentId(task.getAgentId());
                costRecord.setModel(model);
                costRecord.setInputTokens((long) inputTokens);
                costRecord.setOutputTokens((long) outputTokens);
                costRecord.setCostCredits(platformCostFinal);
                platformCostMapper.insert(costRecord);
            }
        });
        if (updated[0] && success) {
            businessMetrics.aiTaskCompleted();
            notificationService.notify(task.getUserId(), NotificationTypes.TASK, "AI 任务完成",
                    "任务 #" + task.getId() + " 已完成，消耗 " + actualCost + " 额度", task.getId());
        }
        return updated[0];
    }

    private void insertLog(Long userId, int type, long delta, String info) {
        QuotaLog quotaLog = new QuotaLog();
        quotaLog.setId(redisIdWorker.nextId("quota"));
        quotaLog.setUserId(userId);
        quotaLog.setType(type);
        quotaLog.setDelta(delta);
        quotaLog.setInfo(info);
        quotaLogMapper.insert(quotaLog);
    }

    private String truncate(String text, int max) {
        return text.length() <= max ? text : text.substring(0, max);
    }
}
