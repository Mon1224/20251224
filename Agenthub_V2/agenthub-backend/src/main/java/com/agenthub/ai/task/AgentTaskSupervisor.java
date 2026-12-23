package com.agenthub.ai.task;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.quota.QuotaService;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.config.PlatformProperties;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.UserInfoMapper;
import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Map;

/**
 * AI 任务监督（C. 消息与可靠性）：
 * - 定时扫描「排队中/执行中」超时任务，自动置为失败并释放冻结额度（防止进程崩溃导致额度永久冻结）
 * - 定时对账用户冻结额度与活动任务预占之和，发现不一致时告警
 */
@Slf4j
@Component
public class AgentTaskSupervisor {

    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private QuotaService quotaService;
    @Resource
    private PlatformProperties platformProperties;

    /** 每 2 分钟扫描一次超时任务 */
    @Scheduled(fixedDelay = 120_000)
    public void superviseStuckTasks() {
        LocalDateTime deadline = LocalDateTime.now()
                .minusMinutes(platformProperties.getTaskTimeoutMinutes());
        List<AgentTask> stuck = taskMapper.selectList(Wrappers.<AgentTask>lambdaQuery()
                .in(AgentTask::getStatus,
                        SystemConstants.AGENT_TASK_QUEUED, SystemConstants.AGENT_TASK_RUNNING)
                .lt(AgentTask::getUpdateTime, deadline)
                .last("LIMIT 50"));
        for (AgentTask task : stuck) {
            try {
                boolean settled = quotaService.finishTask(task,
                        SystemConstants.AGENT_TASK_FAILED, null,
                        "任务执行超时，系统已自动终止并释放冻结额度", 0, 0);
                if (settled) {
                    log.warn("任务超时自动终止并释放额度，taskId={}", task.getId());
                }
            } catch (Exception e) {
                log.error("超时任务结算失败，taskId={}", task.getId(), e);
            }
        }
    }

    /** 每 5 分钟对账用户冻结额度与活动任务预占之和，返回不一致的用户数 */
    @Scheduled(fixedDelay = 300_000)
    public int reconcileFrozenQuota() {
        int mismatches = 0;
        List<Map<String, Object>> users = userInfoMapper.selectMaps(new QueryWrapper<UserInfo>()
                .select("user_id", "frozen_quota")
                .gt("frozen_quota", 0)
                .last("LIMIT 200"));
        for (Map<String, Object> row : users) {
            long userId = ((Number) row.get("user_id")).longValue();
            long frozen = ((Number) row.get("frozen_quota")).longValue();
            List<Map<String, Object>> active = taskMapper.selectMaps(new QueryWrapper<AgentTask>()
                    .select("IFNULL(SUM(reserved_quota),0) AS reserved")
                    .eq("user_id", userId)
                    .in("status", SystemConstants.AGENT_TASK_QUEUED,
                            SystemConstants.AGENT_TASK_RUNNING));
            long reserved = active.isEmpty() ? 0 : ((Number) active.get(0).get("reserved")).longValue();
            if (reserved != frozen) {
                mismatches++;
                log.warn("冻结额度对账不一致，userId={} frozen={} activeReserved={}（以任务为准可排查）",
                        userId, frozen, reserved);
            }
        }
        return mismatches;
    }
}
