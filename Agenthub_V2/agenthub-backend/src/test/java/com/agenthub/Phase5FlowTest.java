package com.agenthub;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.quota.QuotaService;
import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.config.PricingProperties;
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
 * 阶段 5 集成测试：额度计量。
 * - 余额不足拒绝提交（不产生任务记录）
 * - 提交冻结 → 成功按真实 Usage 结算退款 → 流水正确
 * - 重复结算幂等
 * - 取消释放冻结额度
 * - 系统助手不扣用户额度
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase5FlowTest {

    private static final long PACKAGE_ID = 1L;
    private static final long AGENT_WEEKLY = 2L;
    private static final long AGENT_SYSTEM = 1L;

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private AgentTaskMapper agentTaskMapper;
    @Resource
    private QuotaService quotaService;
    @Resource
    private PricingProperties pricingProperties;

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

    private Map<String, Object> put(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    private Map<String, Object> wallet(String token) {
        return (Map<String, Object>) get("/user/wallet", token).get("data");
    }

    private void recharge(String token) {
        Map<String, Object> created = post("/package-order/" + PACKAGE_ID, token, null);
        assertOk(created);
        long orderId = ((Number) created.get("data")).longValue();
        assertOk(put("/package-order/pay/" + orderId, token));
    }

    private long installAgent(String token, long agentId) {
        assertOk(put("/agent/install/" + agentId + "/true", token));
        return agentId;
    }

    private long createSession(String token, long agentId) {
        Map<String, Object> resp = post("/ai/session?agentId=" + agentId, token, null);
        assertOk(resp);
        return ((Number) resp.get("data")).longValue();
    }

    private long submitTask(String token, long sessionId, String prompt) {
        Map<String, Object> resp = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", prompt));
        assertOk(resp);
        return ((Number) resp.get("data")).longValue();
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

    /** 预估额度与 QuotaService 保持一致：输入按字符数一半 + 输出上限，按 Agent 模型单价折算 */
    private long expectedEstimate(String prompt) {
        long inputEstimate = (long) Math.ceil(prompt.length() / 2.0);
        return pricingProperties.cost("qwen-plus", inputEstimate, 2048);
    }

    @Test
    void insufficientQuotaRejected() {
        String token = login();
        installAgent(token, AGENT_WEEKLY);
        long sessionId = createSession(token, AGENT_WEEKLY);

        Map<String, Object> resp = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", "写一句周报。"));
        assertEquals(Boolean.FALSE, resp.get("success"), "余额不足应拒绝提交");
        assertTrue(String.valueOf(resp.get("error")).contains("额度不足"), "应提示额度不足");

        // 不产生任务记录，钱包不变
        Map<String, Object> page = get("/ai/task/of/me?current=1", token);
        Map<?, ?> pageData = (Map<?, ?>) page.get("data");
        assertEquals(0, ((Number) pageData.get("total")).intValue(), "失败提交不应产生任务");
        assertEquals(0L, ((Number) wallet(token).get("credits")).longValue());
    }

    @Test
    @Timeout(value = 180, unit = TimeUnit.SECONDS)
    void freezeSettleRefundAndLedger() throws Exception {
        String token = login();
        recharge(token); // 余额 1,000,000
        installAgent(token, AGENT_WEEKLY);
        long sessionId = createSession(token, AGENT_WEEKLY);

        String prompt = "请用一句话写一个本周工作周报的开头。";
        long estimate = expectedEstimate(prompt);
        long balance = ((Number) wallet(token).get("credits")).longValue();
        assertEquals(1_000_000L, balance);

        // 提交后立即冻结
        long taskId = submitTask(token, sessionId, prompt);
        Map<String, Object> afterSubmit = wallet(token);
        assertEquals(balance - estimate, ((Number) afterSubmit.get("credits")).longValue(), "应冻结预估额度");
        assertEquals(estimate, ((Number) afterSubmit.get("frozenQuota")).longValue(), "冻结额度应等于预估");
        Map<String, Object> task0 = taskDetail(taskId, token);
        assertEquals(estimate, ((Number) task0.get("reservedQuota")).longValue(), "任务应记录预估冻结额度");

        // 等待执行完成，按真实 Usage 结算
        Map<String, Object> task = waitTerminal(taskId, token, 150_000);
        assertNotNull(task, "任务应在超时内完成");
        assertEquals(3, ((Number) task.get("status")).intValue(), "任务应成功: " + task.get("errorMessage"));
        long cost = ((Number) task.get("quotaCost")).longValue();
        assertTrue(cost > 0, "实际消费应大于 0");
        assertTrue(cost <= estimate, "结算不应超过冻结额度");

        Map<String, Object> finalWallet = wallet(token);
        assertEquals(0L, ((Number) finalWallet.get("frozenQuota")).longValue(), "结算后冻结额度应清零");
        assertEquals(balance - cost, ((Number) finalWallet.get("credits")).longValue(),
                "余额应等于初始余额减去实际消费");

        // 流水：冻结(type3, -estimate) + 差额退回(type4, estimate-cost)
        Map<?, ?> ledger3 = (Map<?, ?>) get("/user/wallet/log?current=1&type=3", token).get("data");
        List<?> records3 = (List<?>) ledger3.get("records");
        assertFalse(records3.isEmpty());
        assertEquals(-estimate, ((Number) ((Map<?, ?>) records3.get(0)).get("delta")).longValue());
        Map<?, ?> ledger4 = (Map<?, ?>) get("/user/wallet/log?current=1&type=4", token).get("data");
        List<?> records4 = (List<?>) ledger4.get("records");
        if (estimate - cost > 0) {
            assertFalse(records4.isEmpty(), "应有差额退回流水");
            assertEquals(estimate - cost, ((Number) ((Map<?, ?>) records4.get(0)).get("delta")).longValue());
        }

        // 重复结算幂等：再次 finishTask 返回 false 且钱包不变
        AgentTask entity = agentTaskMapper.selectById(taskId);
        boolean again = quotaService.finishTask(entity, SystemConstants.AGENT_TASK_SUCCEEDED,
                "重复结算", null, 999, 999);
        assertFalse(again, "终态任务不应重复结算");
        Map<String, Object> walletAfter = wallet(token);
        assertEquals(finalWallet.get("credits"), walletAfter.get("credits"));
        assertEquals(finalWallet.get("frozenQuota"), walletAfter.get("frozenQuota"));
    }

    @Test
    @Timeout(value = 180, unit = TimeUnit.SECONDS)
    void cancelReleasesFrozenQuota() throws Exception {
        String token = login();
        recharge(token);
        installAgent(token, AGENT_WEEKLY);
        long sessionId = createSession(token, AGENT_WEEKLY);
        long balance = ((Number) wallet(token).get("credits")).longValue();

        long taskId = submitTask(token, sessionId, "写一句周报。");
        long frozenAfterSubmit = ((Number) wallet(token).get("frozenQuota")).longValue();
        assertTrue(frozenAfterSubmit > 0);

        put("/ai/task/cancel/" + taskId, token);
        Map<String, Object> task = waitTerminal(taskId, token, 120_000);
        assertNotNull(task, "任务应在超时内结束");
        int status = ((Number) task.get("status")).intValue();
        assertTrue(status == 3 || status == 5, "任务应为成功或已取消，实际 " + status);

        Map<String, Object> wallet = wallet(token);
        assertEquals(0L, ((Number) wallet.get("frozenQuota")).longValue(), "结束后冻结额度必须清零");
        if (status == 5) {
            assertEquals(balance, ((Number) wallet.get("credits")).longValue(), "取消应全额释放");
        } else {
            long cost = ((Number) task.get("quotaCost")).longValue();
            assertEquals(balance - cost, ((Number) wallet.get("credits")).longValue());
        }
    }

    @Test
    @Timeout(value = 180, unit = TimeUnit.SECONDS)
    void systemAssistantDoesNotCharge() throws Exception {
        String token = login();
        long sessionId = createSession(token, AGENT_SYSTEM);
        long taskId = submitTask(token, sessionId, "用一句话介绍你自己。");

        Map<String, Object> afterSubmit = wallet(token);
        assertEquals(0L, ((Number) afterSubmit.get("frozenQuota")).longValue(), "系统助手不冻结用户额度");

        Map<String, Object> task = waitTerminal(taskId, token, 150_000);
        assertNotNull(task);
        assertEquals(3, ((Number) task.get("status")).intValue());
        assertEquals(0L, ((Number) task.get("quotaCost")).longValue(), "系统助手不产生消费");
        assertEquals(0L, ((Number) task.get("reservedQuota")).longValue(), "系统助手无冻结");
        assertEquals(0L, ((Number) wallet(token).get("credits")).longValue(), "用户额度不变");
    }
}
