package com.agenthub;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;

import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 阶段 4 集成测试（调用真实模型 deepseek-v4.1-flash）：
 * 创建会话 → 提交任务 → 异步执行（含工具调用）→ 结果落库与用量统计；
 * 会话/任务归属校验；非系统 Agent 需先添加到工作台。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase4FlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    private String login() {
        String phone = "137" + String.format("%08d", ThreadLocalRandom.current().nextInt(100000000));
        restTemplate.postForObject("/user/code?phone=" + phone, null, Map.class);
        String code = stringRedisTemplate.opsForValue().get(RedisConstants.LOGIN_CODE_KEY + phone);
        assertNotNull(code);
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<?, ?> resp = restTemplate.postForObject("/user/login", new HttpEntity<>(form, headers), Map.class);
        assertEquals(Boolean.TRUE, resp.get("success"), "登录应成功");
        return String.valueOf(resp.get("data"));
    }

    private HttpHeaders auth(String token) {
        HttpHeaders h = new HttpHeaders();
        h.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        return h;
    }

    private Map<String, Object> post(String url, String token, Object body) {
        HttpHeaders h = auth(token);
        h.setContentType(MediaType.APPLICATION_JSON);
        return restTemplate.postForObject(url, new HttpEntity<>(body, h), Map.class);
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private Map<String, Object> put(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> taskDetail(long taskId, String token) {
        Map<String, Object> resp = get("/ai/task/" + taskId, token);
        return resp != null && Boolean.TRUE.equals(resp.get("success"))
                ? (Map<String, Object>) resp.get("data") : null;
    }

    private Map<String, Object> waitTerminal(long taskId, String token, long timeoutMs) throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            Map<String, Object> task = taskDetail(taskId, token);
            if (task != null) {
                int status = ((Number) task.get("status")).intValue();
                if (status == 3 || status == 4 || status == 5) {
                    TestSupport.assumeUpstreamOk(task);
                    return task;
                }
            }
            Thread.sleep(500);
        }
        return null;
    }

    @Test
    @Timeout(value = 180, unit = TimeUnit.SECONDS)
    void agentTaskWithToolCallAndUsage() throws Exception {
        String token = login();
        // 先签到获得 500 额度，验证工具能查到真实余额
        assertEquals(Boolean.TRUE, restTemplate.postForObject(
                "/user/sign", new HttpEntity<>(null, auth(token)), Map.class).get("success"));

        // 1. 平台助手无需安装即可创建会话
        Map<String, Object> sessionResp = post("/ai/session?agentId=1", token, null);
        assertEquals(Boolean.TRUE, sessionResp.get("success"), "创建会话应成功: " + sessionResp.get("error"));
        long sessionId = ((Number) sessionResp.get("data")).longValue();

        // 2. 提交任务：要求调用工具查询额度
        Map<String, Object> submit = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", "我的 Token 额度余额是多少？请先调用查询额度工具，再告诉我数字。"));
        assertEquals(Boolean.TRUE, submit.get("success"), "提交任务应成功: " + submit.get("error"));
        long taskId = ((Number) submit.get("data")).longValue();

        // 3. 轮询任务完成
        Map<String, Object> task = waitTerminal(taskId, token, 150_000);
        assertNotNull(task, "任务应在超时内完成");
        assertEquals(3, ((Number) task.get("status")).intValue(),
                "任务应成功: " + task.get("errorMessage"));
        String result = String.valueOf(task.get("result"));
        assertFalse(result.isBlank(), "任务结果不应为空");
        // 工具返回真实余额 500 点；模型回答应包含该数字
        assertTrue(result.contains("500"), "回答应包含工具查询到的额度 500: " + result);
        assertTrue(((Number) task.get("inputTokens")).intValue() > 0, "应记录输入 Token 数");
        assertTrue(((Number) task.get("outputTokens")).intValue() > 0, "应记录输出 Token 数");

        // 4. 历史任务列表包含该任务
        Map<String, Object> page = get("/ai/task/of/me?current=1", token);
        Map<?, ?> pageData = (Map<?, ?>) page.get("data");
        List<?> records = (List<?>) pageData.get("records");
        assertTrue(records.stream().anyMatch(r -> ((Number) ((Map<?, ?>) r).get("id")).longValue() == taskId),
                "历史任务应包含本次任务");

        // 5. 任务归属校验：他人不可查看
        String otherToken = login();
        Map<String, Object> foreign = get("/ai/task/" + taskId, otherToken);
        assertEquals(Boolean.FALSE, foreign.get("success"), "他人不应能查看任务");

        // 6. 已完成任务不可取消
        assertEquals(Boolean.FALSE, put("/ai/task/cancel/" + taskId, token).get("success"));
    }

    @Test
    void nonSystemAgentRequiresInstall() {
        String token = login();
        // 周报助手（id=2）未安装：创建会话被拦截
        Map<String, Object> blocked = post("/ai/session?agentId=2", token, null);
        assertEquals(Boolean.FALSE, blocked.get("success"));
        assertTrue(String.valueOf(blocked.get("error")).contains("工作台"));

        // 安装后可创建会话
        assertEquals(Boolean.TRUE,
                restTemplate.exchange("/agent/install/2/true", HttpMethod.PUT,
                        new HttpEntity<>(null, auth(token)), Map.class).getBody().get("success"));
        Map<String, Object> ok = post("/ai/session?agentId=2", token, null);
        assertEquals(Boolean.TRUE, ok.get("success"), "安装后应可创建会话: " + ok.get("error"));
    }
}
