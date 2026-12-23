package com.agenthub.ai.service;

import com.agenthub.ai.dto.TaskSubmitDTO;
import com.agenthub.common.result.Result;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

/**
 * AI 会话与任务服务
 */
public interface AiService {

    /** 创建会话（平台助手无需安装，专业 Agent 需先添加到工作台） */
    Result createSession(Long agentId, String title);

    /** 我的会话列表 */
    Result mySessions();

    /** 删除会话及其任务 */
    Result deleteSession(Long sessionId);

    /** 提交任务：异步执行，返回任务号 */
    Result submitTask(TaskSubmitDTO dto);

    /** 任务详情（状态与结果，校验归属） */
    Result taskDetail(Long taskId);

    /** SSE 订阅任务进度与流式输出 */
    SseEmitter taskEvents(Long taskId);

    /** 取消任务（排队中或执行中） */
    Result cancelTask(Long taskId);

    /** 历史任务分页 */
    Result myTasks(Integer current);

    /** 用户最近 N 天 Token 与积分消费统计（按日/按模型） */
    Result usageStats(Integer days);
}
