package com.agenthub;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.util.RedisIdWorker;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;

import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * E/G 集成测试：
 * 任务幂等键、配置快照、用户并发上限、验证码限流、工作流编辑/删除、评论点赞、消息通知、工作流图片上传。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class GovernanceFlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private RedisIdWorker redisIdWorker;

    private String randomPhone() {
        return "137" + String.format("%08d", ThreadLocalRandom.current().nextInt(100000000));
    }

    private String login(String phone) {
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

    private String login() {
        return login(randomPhone());
    }

    private HttpHeaders auth(String token) {
        HttpHeaders h = new HttpHeaders();
        h.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        return h;
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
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

    private Map<String, Object> delete(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.DELETE, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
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
                    return task;
                }
            }
            Thread.sleep(400);
        }
        return null;
    }

    @Test
    @Timeout(value = 240, unit = TimeUnit.SECONDS)
    @SuppressWarnings("unchecked")
    void idempotencyConcurrencyRateLimitAndCommunity() throws Exception {
        String token = login();
        recharge(token);
        assertOk(put("/agent/install/2/true", token, null));
        Map<String, Object> session = post("/ai/session?agentId=2", token, null);
        assertOk(session);
        long sessionId = ((Number) session.get("data")).longValue();

        // 1. 幂等键：重复提交返回同一任务
        String key = "idem-" + System.currentTimeMillis();
        Map<String, Object> first = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", "写一句周报开头。", "idempotencyKey", key));
        assertOk(first);
        long taskId = ((Number) first.get("data")).longValue();
        Map<String, Object> second = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", "写一句周报开头。", "idempotencyKey", key));
        assertOk(second);
        assertEquals(taskId, ((Number) second.get("data")).longValue(), "幂等键重复提交应返回同一任务");

        // 2. 配置快照落库
        AgentTask entity = taskMapper.selectById(taskId);
        assertNotNull(entity.getConfigSnapshot(), "应记录 Agent 配置快照");
        assertTrue(entity.getConfigSnapshot().contains("systemPrompt"));
        assertEquals("qwen-plus", entity.getModel());
        // 注：上游模型欠费/不可用时任务会失败，幂等与快照断言不依赖模型执行结果
        assertOk(get("/ai/task/" + taskId, token));

        // 3. 用户并发任务上限：构造 3 个排队任务，验证第 4 个提交被拒绝
        Map<?, ?> me = (Map<?, ?>) get("/user/me", token).get("data");
        long userId = ((Number) me.get("id")).longValue();
        java.util.List<Long> injected = new java.util.ArrayList<>();
        for (int i = 0; i < 3; i++) {
            AgentTask queued = new AgentTask();
            queued.setId(redisIdWorker.nextId("task"));
            queued.setSessionId(0L);
            queued.setUserId(userId);
            queued.setAgentId(1L);
            queued.setModel("qwen-plus");
            queued.setPrompt("并发占位 " + i);
            queued.setStatus(com.agenthub.common.constant.SystemConstants.AGENT_TASK_QUEUED);
            queued.setReservedQuota(0L);
            queued.setInputTokens(0);
            queued.setOutputTokens(0);
            queued.setQuotaCost(0L);
            taskMapper.insert(queued);
            injected.add(queued.getId());
        }
        Map<String, Object> overflow = post("/ai/task", token,
                Map.of("sessionId", sessionId, "prompt", "超出并发",
                        "idempotencyKey", "cc-overflow-" + System.currentTimeMillis()));
        assertEquals(Boolean.FALSE, overflow.get("success"), "超过并发上限应被拒绝");
        assertTrue(String.valueOf(overflow.get("error")).contains("并发"));
        for (Long id : injected) {
            taskMapper.deleteById(id);
        }

        // 4. 验证码发送限流（同手机号 5 次/分钟）
        String freshPhone = randomPhone();
        for (int i = 0; i < 5; i++) {
            Map<?, ?> okResp = restTemplate.postForObject("/user/code?phone=" + freshPhone, null, Map.class);
            assertEquals(Boolean.TRUE, okResp.get("success"), "第 " + (i + 1) + " 次应成功");
        }
        Map<?, ?> limited = restTemplate.postForObject("/user/code?phone=" + freshPhone, null, Map.class);
        assertEquals(Boolean.FALSE, limited.get("success"), "第 6 次应被限流");
        assertTrue(String.valueOf(limited.get("error")).contains("频繁"));

        // 5. 工作流编辑 / 评论点赞 / 通知 / 删除
        String tokenB = login();
        String title = "治理测试-" + System.currentTimeMillis();
        Map<String, Object> published = post("/workflow", token, Map.of("title", title, "content", "内容"));
        assertOk(published);
        long workflowId = ((Number) published.get("data")).longValue();

        assertOk(put("/workflow/like/" + workflowId, tokenB, null));
        assertOk(put("/workflow/collect/" + workflowId, tokenB, null));
        Map<String, Object> comment = post("/workflow-comments", tokenB,
                Map.of("workflowId", workflowId, "content", "很棒的工作流"));
        assertOk(comment);
        long commentId = ((Number) comment.get("data")).longValue();

        // A 收到点赞/收藏/评论通知
        Map<String, Object> unread = get("/notification/unread-count", token);
        assertOk(unread);
        assertTrue(((Number) ((Map<?, ?>) unread.get("data")).get("unread")).longValue() >= 3,
                "作者应收到点赞/收藏/评论通知");

        // A 编辑工作流
        assertOk(put("/workflow", token, Map.of("id", workflowId, "title", title + "-改")));
        Map<String, Object> detail = get("/workflow/" + workflowId, token);
        assertOk(detail);
        assertEquals(title + "-改", ((Map<?, ?>) detail.get("data")).get("title"));

        // A 给 B 的评论点赞
        assertOk(put("/workflow-comments/like/" + commentId, token, null));
        Map<String, Object> commentsPage = get("/workflow-comments/of/" + workflowId, token);
        assertOk(commentsPage);
        Map<?, ?> firstComment = (Map<?, ?>) ((List<?>) ((Map<?, ?>) commentsPage.get("data")).get("records")).get(0);
        assertEquals(1, ((Number) firstComment.get("liked")).intValue());
        assertEquals(Boolean.TRUE, firstComment.get("likedByMe"));

        // A 删除工作流
        assertOk(delete("/workflow/" + workflowId, token));
        Map<String, Object> gone = get("/workflow/" + workflowId, token);
        assertEquals(Boolean.FALSE, gone.get("success"));

        // 6. 工作流图片上传 / 访问 / 删除
        MultiValueMap<String, Object> form = new LinkedMultiValueMap<>();
        byte[] png = new byte[]{(byte) 0x89, 'P', 'N', 'G', 13, 10, 26, 10, 1, 2, 3, 4};
        form.add("file", new ByteArrayResource(png) {
            @Override
            public String getFilename() {
                return "cover-" + System.currentTimeMillis() + ".png";
            }
        });
        HttpHeaders headers = auth(token);
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        Map<String, Object> uploaded = restTemplate.postForObject("/upload/workflow",
                new HttpEntity<>(form, headers), Map.class);
        assertOk(uploaded);
        Map<?, ?> image = (Map<?, ?>) uploaded.get("data");
        String url = String.valueOf(image.get("url"));
        String name = String.valueOf(image.get("name"));
        assertTrue(url.startsWith("/uploads/workflows/"));
        var imageResp = restTemplate.getForEntity(url, byte[].class);
        assertEquals(200, imageResp.getStatusCode().value(), "上传图片应可访问");
        assertOk(get("/upload/workflow/delete?name=" + name, token));
        assertEquals(404, restTemplate.getForEntity(url, byte[].class).getStatusCode().value());
    }
}
