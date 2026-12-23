package com.agenthub.ai.controller;

import com.agenthub.ai.dto.TaskSubmitDTO;
import com.agenthub.ai.service.AiService;
import com.agenthub.common.result.Result;
import jakarta.annotation.Resource;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/**
 * AI 会话与任务接口（方案 5.6，对应新增 /ai 路由）
 */
@RestController
@RequestMapping("/ai")
public class AiController {

    @Resource
    private AiService aiService;

    /**
     * 创建会话
     */
    @PostMapping("/session")
    public Result createSession(@RequestParam("agentId") Long agentId,
                                @RequestParam(value = "title", required = false) String title) {
        return aiService.createSession(agentId, title);
    }

    /**
     * 我的会话列表
     */
    @GetMapping("/session/of/me")
    public Result mySessions() {
        return aiService.mySessions();
    }

    /**
     * 删除会话及其任务
     */
    @DeleteMapping("/session/{sessionId}")
    public Result deleteSession(@PathVariable("sessionId") Long sessionId) {
        return aiService.deleteSession(sessionId);
    }

    /**
     * 提交任务（异步执行，返回任务号）
     */
    @PostMapping("/task")
    public Result submitTask(@Valid @RequestBody TaskSubmitDTO dto) {
        return aiService.submitTask(dto);
    }

    /**
     * 任务详情（断线恢复入口）
     */
    @GetMapping("/task/{taskId}")
    public Result taskDetail(@PathVariable("taskId") Long taskId) {
        return aiService.taskDetail(taskId);
    }

    /**
     * SSE 订阅任务进度与流式输出
     */
    @GetMapping("/task/{taskId}/events")
    public SseEmitter taskEvents(@PathVariable("taskId") Long taskId) {
        return aiService.taskEvents(taskId);
    }

    /**
     * 取消任务
     */
    @PutMapping("/task/cancel/{taskId}")
    public Result cancelTask(@PathVariable("taskId") Long taskId) {
        return aiService.cancelTask(taskId);
    }

    /**
     * 历史任务分页
     */
    @GetMapping("/task/of/me")
    public Result myTasks(@RequestParam(value = "current", defaultValue = "1") Integer current) {
        return aiService.myTasks(current);
    }

    /**
     * 用户 Token 与积分消费统计（按日/按模型）
     */
    @GetMapping("/usage/stats")
    public Result usageStats(@RequestParam(value = "days", defaultValue = "7") Integer days) {
        return aiService.usageStats(days);
    }
}
