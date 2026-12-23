package com.agenthub.ai.executor;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.sse.SseEmitterManager;
import com.agenthub.ai.tool.PlatformTools;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.market.entity.Agent;
import com.agenthub.market.mapper.AgentMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.SystemMessage;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.ai.tool.ToolCallback;
import org.springframework.ai.tool.method.MethodToolCallbackProvider;
import org.springframework.stereotype.Component;
import reactor.core.Disposable;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import java.util.stream.Collectors;

/**
 * Agent 任务执行器（方案 3.5/3.6）：
 * 异步线程消费任务 → Spring AI 流式调用模型（OpenAI 兼容协议接入百炼 deepseek-v4.1-flash）
 * → 按 Agent 配置注入系统提示词/温度/工具白名单 → 增量文本实时写入 SSE 并累积结果
 * → 完成/失败/取消后回写任务状态与 Token 用量。
 */
@Slf4j
@Component
public class AgentTaskExecutor {

    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private AgentMapper agentMapper;
    @Resource
    private SseEmitterManager sseEmitterManager;
    @Resource
    private PlatformTools platformTools;
    @Resource
    private ChatClient.Builder chatClientBuilder;
    @Resource
    private com.agenthub.ai.quota.QuotaService quotaService;
    @Resource
    private com.agenthub.knowledge.service.DocumentService documentService;
    @Resource
    private ModelRateLimiter modelRateLimiter;

    private final ExecutorService executor = new ThreadPoolExecutor(
            2, 4, 60, TimeUnit.SECONDS, new LinkedBlockingQueue<>(100),
            r -> new Thread(r, "agent-task-executor"));

    /** 任务取消标记 */
    private final Map<Long, AtomicBoolean> cancelFlags = new ConcurrentHashMap<>();

    public void submit(Long taskId) {
        executor.submit(() -> run(taskId));
    }

    /** 请求取消执行中的任务（执行线程检测到标记后中断流并落库为已取消） */
    public void cancel(Long taskId) {
        AtomicBoolean flag = cancelFlags.get(taskId);
        if (flag != null) {
            flag.set(true);
        }
    }

    private void run(Long taskId) {
        AgentTask task = taskMapper.selectById(taskId);
        if (task == null) {
            return;
        }
        // 状态 CAS：1 排队中 → 2 执行中；失败说明已被取消
        int started = taskMapper.update(null, Wrappers.<AgentTask>lambdaUpdate()
                .eq(AgentTask::getId, taskId)
                .eq(AgentTask::getStatus, SystemConstants.AGENT_TASK_QUEUED)
                .set(AgentTask::getStatus, SystemConstants.AGENT_TASK_RUNNING));
        if (started == 0) {
            return;
        }
        Agent agent = effectiveAgent(task, agentMapper.selectById(task.getAgentId()));
        // E. 模型调用限流：超限快速失败，避免打爆上游配额
        if (!modelRateLimiter.tryAcquire()) {
            finish(taskId, SystemConstants.AGENT_TASK_FAILED, null,
                    "模型调用达到平台限流阈值，请稍后重试", 0, 0);
            return;
        }
        StringBuilder buffer = new StringBuilder();
        AtomicInteger promptTokens = new AtomicInteger();
        AtomicInteger completionTokens = new AtomicInteger();
        AtomicBoolean cancelled = cancelFlags.computeIfAbsent(taskId, k -> new AtomicBoolean(false));
        try {
            List<Message> messages = buildMessages(task, agent);
            // 使用任务模型快照（提交时确定），保证计费与执行使用同一模型
            String model = task.getModel() != null ? task.getModel()
                    : (agent != null && agent.getModel() != null ? agent.getModel() : "deepseek-v4.1-flash");
            OpenAiChatOptions options = OpenAiChatOptions.builder()
                    .model(model)
                    .temperature(agent != null && agent.getTemperature() != null
                            ? agent.getTemperature().doubleValue() : 0.7)
                    .maxTokens(2048)
                    // 流式响应必须在请求中开启 usage 返回，否则无法获取 Token 用量
                    .streamUsage(true)
                    .build();

            ChatClient.ChatClientRequestSpec spec = chatClientBuilder.build().prompt()
                    .messages(messages)
                    .options(options);
            ToolCallback[] callbacks = resolveTools(agent);
            if (callbacks.length > 0) {
                spec = spec.toolCallbacks(callbacks)
                        .toolContext(Map.of("userId", task.getUserId()));
            }

            CountDownLatch latch = new CountDownLatch(1);
            AtomicReference<Throwable> error = new AtomicReference<>();
            Disposable subscription = spec.stream().chatResponse().subscribe(
                    resp -> handleChunk(resp, taskId, buffer, promptTokens, completionTokens, cancelled),
                    err -> {
                        error.set(err);
                        latch.countDown();
                    },
                    latch::countDown);

            // 等待完成，期间检测取消标记（真正中断流）
            while (!latch.await(200, TimeUnit.MILLISECONDS)) {
                if (cancelled.get()) {
                    subscription.dispose();
                    break;
                }
            }
            if (cancelled.get()) {
                finish(taskId, SystemConstants.AGENT_TASK_CANCELLED, null, "任务已取消",
                        promptTokens.get(), completionTokens.get());
                return;
            }
            if (error.get() != null) {
                throw new RuntimeException(error.get());
            }
            finish(taskId, SystemConstants.AGENT_TASK_SUCCEEDED, buffer.toString(), null,
                    promptTokens.get(), completionTokens.get());
        } catch (Exception e) {
            log.error("Agent 任务执行失败，taskId={}", taskId, e);
            finish(taskId, SystemConstants.AGENT_TASK_FAILED, null, e.getMessage(),
                    promptTokens.get(), completionTokens.get());
        } finally {
            cancelFlags.remove(taskId);
        }
    }

    /** 优先使用任务提交时的配置快照（E. Agent 配置快照），避免执行期配置漂移 */
    private Agent effectiveAgent(AgentTask task, Agent fallback) {
        if (task.getConfigSnapshot() == null || task.getConfigSnapshot().isBlank()) {
            return fallback;
        }
        try {
            Agent snapshot = cn.hutool.json.JSONUtil.toBean(task.getConfigSnapshot(), Agent.class);
            if (snapshot.getModel() == null && fallback != null) {
                snapshot.setModel(fallback.getModel());
            }
            if (snapshot.getSystemPrompt() == null && fallback != null) {
                snapshot.setSystemPrompt(fallback.getSystemPrompt());
            }
            if (snapshot.getTools() == null && fallback != null) {
                snapshot.setTools(fallback.getTools());
            }
            if (snapshot.getTemperature() == null && fallback != null) {
                snapshot.setTemperature(fallback.getTemperature());
            }
            if (snapshot.getIsSystem() == null && fallback != null) {
                snapshot.setIsSystem(fallback.getIsSystem());
            }
            return snapshot;
        } catch (Exception e) {
            log.warn("解析 Agent 配置快照失败，回退数据库配置，taskId={}", task.getId(), e);
            return fallback;
        }
    }

    private void handleChunk(ChatResponse resp, Long taskId, StringBuilder buffer,
                             AtomicInteger promptTokens, AtomicInteger completionTokens,
                             AtomicBoolean cancelled) {
        if (cancelled.get() || resp == null) {
            return;
        }
        if (resp.getResult() != null && resp.getResult().getOutput() != null) {
            String text = resp.getResult().getOutput().getText();
            if (text != null && !text.isEmpty()) {
                buffer.append(text);
                sseEmitterManager.send(taskId, text);
            }
        }
        Usage usage = resp.getMetadata() == null ? null : resp.getMetadata().getUsage();
        if (usage != null) {
            if (usage.getPromptTokens() != null && usage.getPromptTokens() > 0) {
                promptTokens.set(usage.getPromptTokens());
            }
            if (usage.getCompletionTokens() != null && usage.getCompletionTokens() > 0) {
                completionTokens.set(usage.getCompletionTokens());
            }
        }
    }

    private List<Message> buildMessages(AgentTask task, Agent agent) {
        List<Message> messages = new ArrayList<>();
        String systemPrompt = agent != null && agent.getSystemPrompt() != null
                ? agent.getSystemPrompt()
                : "你是 AgentHub 平台的智能助手，请用简洁的中文回答用户问题。";
        messages.add(new SystemMessage(systemPrompt));

        // 会话最近 3 轮成功任务作为上下文
        List<AgentTask> history = taskMapper.selectList(Wrappers.<AgentTask>lambdaQuery()
                .eq(AgentTask::getSessionId, task.getSessionId())
                .eq(AgentTask::getStatus, SystemConstants.AGENT_TASK_SUCCEEDED)
                .lt(AgentTask::getId, task.getId())
                .orderByDesc(AgentTask::getId)
                .last("LIMIT 3"));
        Collections.reverse(history);
        for (AgentTask h : history) {
            messages.add(new UserMessage(h.getPrompt()));
            if (h.getResult() != null && !h.getResult().isBlank()) {
                messages.add(new AssistantMessage(h.getResult()));
            }
        }
        // RAG：任务引用文档时检索相关片段注入上下文（检索失败不阻塞任务）
        String userPrompt = task.getPrompt();
        if (task.getDocumentIds() != null && !task.getDocumentIds().isBlank()) {
            String context = documentService.buildContext(
                    task.getUserId(), task.getDocumentIds(), task.getPrompt());
            if (context != null) {
                userPrompt = "以下是与问题相关的用户资料，请优先依据资料回答：\n"
                        + context + "\n用户问题：" + userPrompt;
            }
        }
        messages.add(new UserMessage(userPrompt));
        return messages;
    }

    /**
     * 按 Agent 配置的工具白名单（逗号分隔）过滤受控工具
     */
    private ToolCallback[] resolveTools(Agent agent) {
        if (agent == null || agent.getTools() == null || agent.getTools().isBlank()) {
            return new ToolCallback[0];
        }
        Set<String> allowed = Arrays.stream(agent.getTools().split(","))
                .map(String::trim)
                .filter(s -> !s.isEmpty())
                .collect(Collectors.toSet());
        ToolCallback[] all = MethodToolCallbackProvider.builder()
                .toolObjects(platformTools)
                .build()
                .getToolCallbacks();
        return Arrays.stream(all)
                .filter(cb -> allowed.contains(cb.getToolDefinition().name()))
                .toArray(ToolCallback[]::new);
    }

    private void finish(Long taskId, int status, String result, String error, int inputTokens, int outputTokens) {
        AgentTask task = taskMapper.selectById(taskId);
        if (task == null) {
            return;
        }
        // 任务终态、钱包结算与流水在同一事务内完成（QuotaService），仅成功结算一次
        boolean settled = quotaService.finishTask(task, status, result, error, inputTokens, outputTokens);
        if (settled) {
            sseEmitterManager.complete(taskId, status == SystemConstants.AGENT_TASK_SUCCEEDED ? result : error);
        }
    }
}
