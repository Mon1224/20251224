package com.agenthub;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.entity.PlatformCost;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.mapper.PlatformCostMapper;
import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.config.PricingProperties;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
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

import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 计费与运营集成测试（B）：
 * 模型差异化定价配置、冻结-结算、平台成本流水、用户用量统计、系统助手免费但记平台成本。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class BillingFlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private PricingProperties pricingProperties;
    @Resource
    private PlatformCostMapper platformCostMapper;
    @Resource
    private AgentTaskMapper taskMapper;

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
        assertEquals(Boolean.TRUE, resp.get("success"));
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

    private Map<String, Object> put(String url, String token, Object body) {
        HttpHeaders h = auth(token);
        h.setContentType(MediaType.APPLICATION_JSON);
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(body, h), Map.class).getBody();
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> data(Map<String, Object> resp) {
        assertOk(resp);
        return (Map<String, Object>) resp.get("data");
    }

    private void recharge(String token) {
        Map<String, Object> created = post("/package-order/1", token, null);
        assertOk(created);
        long orderId = ((Number) created.get("data")).longValue();
        assertOk(put("/package-order/pay/" + orderId, token, null));
    }

    private Map<String, Object> waitTask(long taskId, String token, long timeoutMs) throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            Map<String, Object> resp = get("/ai/task/" + taskId, token);
            if (resp != null && Boolean.TRUE.equals(resp.get("success"))) {
                Map<String, Object> task = (Map<String, Object>) resp.get("data");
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
    @Timeout(value = 300, unit = TimeUnit.SECONDS)
    @SuppressWarnings("unchecked")
    void modelPricingFreezeSettleAndPlatformCost() throws Exception {
        // 0. 差异化定价配置生效
        assertEquals(800L, pricingProperties.cost("qwen-plus", 1000, 0));
        assertEquals(1200L, pricingProperties.cost("qwen-plus", 0, 1000));
        assertEquals(1000L, pricingProperties.cost("deepseek-v4.1-flash", 1000, 0));
        assertEquals(500L, pricingProperties.cost("unknown-model", 500, 0));

        String token = login();
        recharge(token);
        assertOk(put("/agent/install/2/true", token, null));

        // 1. 专业 Agent 任务：按模型单价冻结 → 结算
        Map<String, Object> session = post("/ai/session?agentId=2", token, null);
        assertOk(session);
        long sessionId = ((Number) session.get("data")).longValue();
        String prompt = "请用一句话写本周工作周报的开头。";
        long inputEstimate = (long) Math.ceil(prompt.length() / 2.0);
        long estimate = pricingProperties.cost("qwen-plus", inputEstimate, 2048);
        Map<String, Object> submit = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", prompt));
        assertOk(submit);
        long taskId = ((Number) submit.get("data")).longValue();

        Map<String, Object> wallet1 = data(get("/user/wallet", token));
        assertEquals(1_000_000L - estimate, ((Number) wallet1.get("credits")).longValue());
        assertEquals(estimate, ((Number) wallet1.get("frozenQuota")).longValue());

        Map<String, Object> task = waitTask(taskId, token, 240_000);
        assertNotNull(task, "任务应在超时内完成");
        assertEquals(3, ((Number) task.get("status")).intValue(), "任务应成功: " + task.get("errorMessage"));
        long inputTokens = ((Number) task.get("inputTokens")).longValue();
        long outputTokens = ((Number) task.get("outputTokens")).longValue();
        long cost = pricingProperties.cost("qwen-plus", inputTokens, outputTokens);
        assertEquals(cost, ((Number) task.get("quotaCost")).longValue());
        assertEquals("qwen-plus", task.get("model"));

        Map<String, Object> wallet2 = data(get("/user/wallet", token));
        assertEquals(0L, ((Number) wallet2.get("frozenQuota")).longValue());
        assertEquals(1_000_000L - cost, ((Number) wallet2.get("credits")).longValue());

        // 2. 平台成本流水已记录
        List<PlatformCost> costs = platformCostMapper.selectList(Wrappers.<PlatformCost>lambdaQuery()
                .eq(PlatformCost::getTaskId, taskId));
        assertEquals(1, costs.size(), "应产生一条平台成本流水");
        assertEquals("qwen-plus", costs.get(0).getModel());
        assertEquals(cost, costs.get(0).getCostCredits());
        assertEquals(inputTokens, costs.get(0).getInputTokens());
        assertEquals(outputTokens, costs.get(0).getOutputTokens());

        // 3. 用户用量统计
        Map<String, Object> stats = data(get("/ai/usage/stats?days=7", token));
        assertTrue(((Number) stats.get("totalTasks")).longValue() >= 1);
        assertTrue(((Number) stats.get("totalCredits")).longValue() >= cost);
        List<?> models = (List<?>) stats.get("models");
        assertTrue(models.stream().anyMatch(m -> "qwen-plus".equals(((Map<?, ?>) m).get("model"))));

        // 4. 系统助手：不扣用户额度，但平台成本照记
        Map<String, Object> sysSession = post("/ai/session?agentId=1", token, null);
        assertOk(sysSession);
        long sysSessionId = ((Number) sysSession.get("data")).longValue();
        Map<String, Object> sysSubmit = post("/ai/task", token,
                Map.of("sessionId", sysSessionId, "prompt", "用一句话介绍你自己。"));
        assertOk(sysSubmit);
        long sysTaskId = ((Number) sysSubmit.get("data")).longValue();
        long creditsBeforeSys = ((Number) data(get("/user/wallet", token)).get("credits")).longValue();

        Map<String, Object> sysTask = waitTask(sysTaskId, token, 240_000);
        assertNotNull(sysTask);
        assertEquals(3, ((Number) sysTask.get("status")).intValue());
        assertEquals(0L, ((Number) sysTask.get("quotaCost")).longValue(), "系统助手不扣用户额度");
        assertEquals(0L, ((Number) sysTask.get("reservedQuota")).longValue());
        assertEquals(creditsBeforeSys, ((Number) data(get("/user/wallet", token)).get("credits")).longValue());

        List<PlatformCost> sysCosts = platformCostMapper.selectList(Wrappers.<PlatformCost>lambdaQuery()
                .eq(PlatformCost::getTaskId, sysTaskId));
        assertEquals(1, sysCosts.size(), "系统助手也应记录平台成本");
        assertTrue(sysCosts.get(0).getCostCredits() > 0);
        AgentTask sysEntity = taskMapper.selectById(sysTaskId);
        assertEquals("qwen-plus", sysEntity.getModel());
    }
}
