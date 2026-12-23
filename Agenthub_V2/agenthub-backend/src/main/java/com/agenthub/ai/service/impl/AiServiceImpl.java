package com.agenthub.ai.service.impl;

import cn.hutool.core.util.StrUtil;
import com.agenthub.ai.dto.TaskSubmitDTO;
import com.agenthub.ai.entity.AgentSession;
import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.executor.AgentTaskExecutor;
import com.agenthub.ai.mapper.AgentSessionMapper;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.service.AiService;
import com.agenthub.ai.sse.SseEmitterManager;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.market.entity.Agent;
import com.agenthub.market.entity.UserAgent;
import com.agenthub.market.mapper.AgentMapper;
import com.agenthub.market.mapper.UserAgentMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import org.springframework.stereotype.Service;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * AI 会话与任务实现（方案 3.5/5.6）：
 * 会话归属校验、任务异步提交、SSE 订阅（已完成任务直接回放结果）、取消
 */
@Service
public class AiServiceImpl implements AiService {

    @Resource
    private AgentSessionMapper sessionMapper;
    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private AgentMapper agentMapper;
    @Resource
    private UserAgentMapper userAgentMapper;
    @Resource
    private AgentTaskExecutor taskExecutor;
    @Resource
    private SseEmitterManager sseEmitterManager;
    @Resource
    private RedisIdWorker redisIdWorker;
    @Resource
    private com.agenthub.ai.quota.QuotaService quotaService;
    @Resource
    private com.agenthub.config.PlatformProperties platformProperties;

    @Override
    public Result createSession(Long agentId, String title) {
        Long userId = UserHolder.getUserId();
        Agent agent = agentMapper.selectById(agentId);
        if (agent == null) {
            throw new BizException("Agent 不存在");
        }
        if (agent.getStatus() != null && agent.getStatus() == 0) {
            throw new BizException("Agent 已下架");
        }
        boolean systemAgent = agent.getIsSystem() != null && agent.getIsSystem() == 1;
        if (!systemAgent) {
            long installed = userAgentMapper.selectCount(Wrappers.<UserAgent>lambdaQuery()
                    .eq(UserAgent::getUserId, userId)
                    .eq(UserAgent::getAgentId, agentId));
            if (installed == 0) {
                throw new BizException("请先将该 Agent 添加到工作台");
            }
        }
        AgentSession session = new AgentSession();
        session.setId(redisIdWorker.nextId("session"));
        session.setUserId(userId);
        session.setAgentId(agentId);
        session.setTitle(StrUtil.isNotBlank(title) ? title : "与「" + agent.getName() + "」的会话");
        sessionMapper.insert(session);
        return Result.ok(session.getId());
    }

    @Override
    public Result mySessions() {
        Long userId = UserHolder.getUserId();
        List<AgentSession> sessions = sessionMapper.selectList(Wrappers.<AgentSession>lambdaQuery()
                .eq(AgentSession::getUserId, userId)
                .orderByDesc(AgentSession::getUpdateTime));
        if (sessions.isEmpty()) {
            return Result.ok(new ArrayList<>());
        }
        List<Long> agentIds = sessions.stream().map(AgentSession::getAgentId).distinct().toList();
        Map<Long, Agent> agentMap = agentMapper.selectBatchIds(agentIds).stream()
                .collect(Collectors.toMap(Agent::getId, Function.identity()));
        List<Map<String, Object>> result = new ArrayList<>();
        for (AgentSession s : sessions) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", s.getId());
            item.put("agentId", s.getAgentId());
            Agent agent = agentMap.get(s.getAgentId());
            item.put("agentName", agent == null ? null : agent.getName());
            item.put("title", s.getTitle());
            item.put("createTime", s.getCreateTime());
            item.put("updateTime", s.getUpdateTime());
            result.add(item);
        }
        return Result.ok(result);
    }

    @Override
    public Result deleteSession(Long sessionId) {
        Long userId = UserHolder.getUserId();
        AgentSession session = sessionMapper.selectById(sessionId);
        if (session == null || !session.getUserId().equals(userId)) {
            throw new BizException("会话不存在");
        }
        taskMapper.delete(Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getSessionId, sessionId)
                .eq(AgentTask::getUserId, userId));
        sessionMapper.deleteById(sessionId);
        return Result.ok();
    }

    @Override
    public Result submitTask(TaskSubmitDTO dto) {
        Long userId = UserHolder.getUserId();
        AgentSession session = sessionMapper.selectById(dto.getSessionId());
        if (session == null || !session.getUserId().equals(userId)) {
            throw new BizException("会话不存在");
        }
        Agent agent = agentMapper.selectById(session.getAgentId());
        boolean systemAgent = agent != null && agent.getIsSystem() != null && agent.getIsSystem() == 1;
        String model = agent != null && agent.getModel() != null ? agent.getModel() : "deepseek-v4.1-flash";

        // E. 幂等键：同一用户相同 key 重复提交返回同一任务
        if (StrUtil.isNotBlank(dto.getIdempotencyKey())) {
            AgentTask existing = findByIdempotency(userId, dto.getIdempotencyKey());
            if (existing != null) {
                return Result.ok(existing.getId());
            }
        }
        // E. 用户并发任务上限，避免单用户占满执行资源
        long active = taskMapper.selectCount(Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getUserId, userId)
                .in(AgentTask::getStatus,
                        SystemConstants.AGENT_TASK_QUEUED, SystemConstants.AGENT_TASK_RUNNING));
        if (active >= platformProperties.getMaxUserTasks()) {
            throw new BizException("并发任务过多，请等待已有任务完成后再试");
        }

        AgentTask task = new AgentTask();
        task.setId(redisIdWorker.nextId("task"));
        task.setSessionId(session.getId());
        task.setUserId(userId);
        task.setAgentId(session.getAgentId());
        task.setModel(model);
        task.setConfigSnapshot(configSnapshot(agent));
        task.setPrompt(dto.getPrompt());
        task.setIdempotencyKey(StrUtil.trimToNull(dto.getIdempotencyKey()));
        task.setDocumentIds(dto.getDocumentIds());
        task.setStatus(SystemConstants.AGENT_TASK_QUEUED);
        try {
            taskMapper.insert(task);
        } catch (org.springframework.dao.DuplicateKeyException e) {
            // 并发重复提交：唯一索引兜底，返回已创建任务
            AgentTask existing = findByIdempotency(userId, dto.getIdempotencyKey());
            if (existing != null) {
                return Result.ok(existing.getId());
            }
            throw e;
        }

        // 非系统 Agent 按预估冻结额度（系统助手由平台承担，不扣用户额度）
        if (!systemAgent) {
            try {
                long reserved = quotaService.freeze(task.getId(), userId, model, dto.getPrompt());
                task.setReservedQuota(reserved);
                taskMapper.updateById(task);
            } catch (RuntimeException e) {
                // 冻结失败（余额不足等）：回滚已创建的任务记录
                taskMapper.deleteById(task.getId());
                throw e;
            }
        }
        taskExecutor.submit(task.getId());
        return Result.ok(task.getId());
    }

    private AgentTask findByIdempotency(Long userId, String key) {
        if (StrUtil.isBlank(key)) {
            return null;
        }
        return taskMapper.selectOne(Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getUserId, userId)
                .eq(AgentTask::getIdempotencyKey, key.trim())
                .last("LIMIT 1"));
    }

    /** Agent 配置快照：任务执行/计费使用提交时配置，不受后续管理端修改影响 */
    private String configSnapshot(Agent agent) {
        Map<String, Object> snapshot = new LinkedHashMap<>();
        if (agent != null) {
            snapshot.put("systemPrompt", agent.getSystemPrompt());
            snapshot.put("model", agent.getModel());
            snapshot.put("temperature", agent.getTemperature());
            snapshot.put("tools", agent.getTools());
            snapshot.put("isSystem", agent.getIsSystem());
        }
        return cn.hutool.json.JSONUtil.toJsonStr(snapshot);
    }

    @Override
    public Result taskDetail(Long taskId) {
        Long userId = UserHolder.getUserId();
        AgentTask task = taskMapper.selectById(taskId);
        if (task == null || !task.getUserId().equals(userId)) {
            throw new BizException("任务不存在");
        }
        return Result.ok(task);
    }

    @Override
    public SseEmitter taskEvents(Long taskId) {
        Long userId = UserHolder.getUserId();
        AgentTask task = taskMapper.selectById(taskId);
        if (task == null || !task.getUserId().equals(userId)) {
            throw new BizException("任务不存在");
        }
        SseEmitter emitter = sseEmitterManager.create(taskId);
        // 已结束的任务：直接回放结果
        if (isTerminal(task.getStatus())) {
            replay(emitter, task);
            return emitter;
        }
        // 注册后再次检查，避免注册瞬间任务刚好结束导致事件丢失
        AgentTask latest = taskMapper.selectById(taskId);
        if (latest != null && isTerminal(latest.getStatus())) {
            replay(emitter, latest);
        }
        return emitter;
    }

    @Override
    public Result cancelTask(Long taskId) {
        Long userId = UserHolder.getUserId();
        AgentTask task = taskMapper.selectById(taskId);
        if (task == null || !task.getUserId().equals(userId)) {
            throw new BizException("任务不存在");
        }
        if (isTerminal(task.getStatus())) {
            throw new BizException("任务已结束，无法取消");
        }
        if (task.getStatus() == SystemConstants.AGENT_TASK_QUEUED) {
            // 排队中取消：直接结束任务并释放已冻结额度（与执行器互斥，保证只释放一次）
            boolean cancelled = quotaService.finishTask(task,
                    SystemConstants.AGENT_TASK_CANCELLED, null, "任务已取消", 0, 0);
            if (!cancelled) {
                throw new BizException("任务状态已变化，请刷新后重试");
            }
            sseEmitterManager.complete(taskId, "任务已取消");
        } else {
            // 执行中：标记取消，执行器检测后中断流并结算释放
            taskExecutor.cancel(taskId);
        }
        return Result.ok();
    }

    @Override
    public Result myTasks(Integer current) {
        Long userId = UserHolder.getUserId();
        Page<AgentTask> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        taskMapper.selectPage(page, Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getUserId, userId)
                .orderByDesc(AgentTask::getCreateTime));
        return Result.ok(page);
    }

    @Override
    public Result usageStats(Integer days) {
        Long userId = UserHolder.getUserId();
        int span = days == null || days <= 0 ? 7 : Math.min(days, 90);
        LocalDateTime start = LocalDate.now().minusDays(span - 1L).atStartOfDay();
        List<AgentTask> tasks = taskMapper.selectList(Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getUserId, userId)
                .eq(AgentTask::getStatus, SystemConstants.AGENT_TASK_SUCCEEDED)
                .ge(AgentTask::getCreateTime, start));

        Map<String, Map<String, Object>> daily = new TreeMap<>();
        Map<String, Map<String, Object>> models = new TreeMap<>();
        long totalIn = 0;
        long totalOut = 0;
        long totalCost = 0;
        for (AgentTask task : tasks) {
            long in = task.getInputTokens() == null ? 0 : task.getInputTokens();
            long out = task.getOutputTokens() == null ? 0 : task.getOutputTokens();
            long cost = task.getQuotaCost() == null ? 0 : task.getQuotaCost();
            totalIn += in;
            totalOut += out;
            totalCost += cost;

            String date = task.getCreateTime() == null ? "unknown"
                    : task.getCreateTime().toLocalDate().toString();
            Map<String, Object> day = daily.computeIfAbsent(date, k -> {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("date", k);
                m.put("tasks", 0L);
                m.put("inputTokens", 0L);
                m.put("outputTokens", 0L);
                m.put("quotaCost", 0L);
                return m;
            });
            increment(day, "tasks", 1);
            increment(day, "inputTokens", in);
            increment(day, "outputTokens", out);
            increment(day, "quotaCost", cost);

            String model = task.getModel() == null ? "default" : task.getModel();
            Map<String, Object> modelItem = models.computeIfAbsent(model, k -> {
                Map<String, Object> m = new LinkedHashMap<>();
                m.put("model", k);
                m.put("tasks", 0L);
                m.put("inputTokens", 0L);
                m.put("outputTokens", 0L);
                m.put("quotaCost", 0L);
                return m;
            });
            increment(modelItem, "tasks", 1);
            increment(modelItem, "inputTokens", in);
            increment(modelItem, "outputTokens", out);
            increment(modelItem, "quotaCost", cost);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("days", span);
        result.put("totalTasks", (long) tasks.size());
        result.put("totalInputTokens", totalIn);
        result.put("totalOutputTokens", totalOut);
        result.put("totalCredits", totalCost);
        result.put("daily", new ArrayList<>(daily.values()));
        result.put("models", new ArrayList<>(models.values()));
        return Result.ok(result);
    }

    private void increment(Map<String, Object> map, String key, long value) {
        map.put(key, ((Number) map.getOrDefault(key, 0L)).longValue() + value);
    }

    private boolean isTerminal(Integer status) {
        return status != null && (status == SystemConstants.AGENT_TASK_SUCCEEDED
                || status == SystemConstants.AGENT_TASK_FAILED
                || status == SystemConstants.AGENT_TASK_CANCELLED);
    }

    private void replay(SseEmitter emitter, AgentTask task) {
        try {
            emitter.send(SseEmitter.event().name("done")
                    .data(task.getResult() == null ? (task.getErrorMessage() == null ? "" : task.getErrorMessage())
                            : task.getResult()));
            emitter.complete();
        } catch (Exception e) {
            emitter.completeWithError(e);
        }
    }
}
