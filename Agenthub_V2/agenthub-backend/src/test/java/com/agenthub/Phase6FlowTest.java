package com.agenthub;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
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
 * 阶段 6 集成测试：文档上传解析入库（Qdrant + 本地 embedding）、RAG 检索、任务引用文档问答、
 * 跨用户隔离、删除后检索为空。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase6FlowTest {

    private static final String DOC_CONTENT = """
            2026 年度经营计划（内部资料）
            一、年度目标：公司 2026 年度营业收入目标为 1.2 亿元，同比增长 30%；新增付费用户 50 万。
            二、核心举措：优化 Token 套餐定价，拓展企业客户市场；上线 Agent 市场与工作流社区。
            三、风险控制：控制模型调用成本，AI 任务额度实行预冻结与按实际用量结算。
            """;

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

    private Map<String, Object> delete(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.DELETE, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private long upload(String token, String filename, String content) {
        ByteArrayResource resource = new ByteArrayResource(content.getBytes(StandardCharsets.UTF_8)) {
            @Override
            public String getFilename() {
                return filename;
            }
        };
        MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
        body.add("file", resource);
        HttpHeaders headers = auth(token);
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        Map<?, ?> resp = restTemplate.postForObject("/upload/document", new HttpEntity<>(body, headers), Map.class);
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "上传应成功: " + resp.get("error"));
        return ((Number) resp.get("data")).longValue();
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> documentStatus(long docId, String token) {
        Map<String, Object> resp = get("/upload/document/of/me", token);
        List<Map<String, Object>> docs = (List<Map<String, Object>>) resp.get("data");
        return docs.stream()
                .filter(d -> ((Number) d.get("id")).longValue() == docId)
                .findFirst().orElse(null);
    }

    private Map<String, Object> waitDocumentReady(long docId, String token, long timeoutMs) throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            Map<String, Object> doc = documentStatus(docId, token);
            if (doc != null) {
                int status = ((Number) doc.get("status")).intValue();
                if (status == 3 || status == 4) {
                    return doc;
                }
            }
            Thread.sleep(500);
        }
        return null;
    }

    @SuppressWarnings("unchecked")
    private List<Map<String, Object>> search(String token, String query, List<Long> docIds) {
        Map<String, Object> body = new java.util.HashMap<>();
        body.put("query", query);
        if (docIds != null) {
            body.put("documentIds", docIds);
        }
        Map<String, Object> resp = post("/ai/knowledge/search", token, body);
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "检索应成功: " + resp.get("error"));
        return (List<Map<String, Object>>) resp.get("data");
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> taskDetail(long taskId, String token) {
        Map<String, Object> resp = get("/ai/task/" + taskId, token);
        return resp != null && Boolean.TRUE.equals(resp.get("success"))
                ? (Map<String, Object>) resp.get("data") : null;
    }

    private Map<String, Object> waitTask(long taskId, String token, long timeoutMs) throws InterruptedException {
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
    @Timeout(value = 240, unit = TimeUnit.SECONDS)
    void uploadSearchRagTaskAndIsolation() throws Exception {
        String tokenA = login();

        // 1. 上传文档并等待解析入库
        long docId = upload(tokenA, "company-plan.txt", DOC_CONTENT);
        Map<String, Object> doc = waitDocumentReady(docId, tokenA, 90_000);
        assertNotNull(doc, "文档应在超时内完成解析");
        assertEquals(3, ((Number) doc.get("status")).intValue(), "文档应解析可用");

        // 2. 检索：命中文档中的年度目标
        List<Map<String, Object>> hits = search(tokenA, "公司2026年度营业收入目标是多少", null);
        assertFalse(hits.isEmpty(), "检索应命中文档片段");
        assertTrue(hits.stream().anyMatch(h -> String.valueOf(h.get("text")).contains("30%")),
                "检索片段应包含年度目标数据");

        // 3. RAG 任务：引用文档回答（系统助手免费，不扣额度）
        Map<String, Object> sessionResp = post("/ai/session?agentId=1", tokenA, null);
        assertEquals(Boolean.TRUE, sessionResp.get("success"), "创建会话应成功");
        long sessionId = ((Number) sessionResp.get("data")).longValue();
        Map<String, Object> submit = post("/ai/task", tokenA,
                Map.of("sessionId", sessionId, "prompt",
                        "根据我上传的资料，公司2026年度营业收入目标是多少？请引用资料中的数字。",
                        "documentIds", String.valueOf(docId)));
        assertEquals(Boolean.TRUE, submit.get("success"), "提交任务应成功: " + submit.get("error"));
        long taskId = ((Number) submit.get("data")).longValue();

        Map<String, Object> task = waitTask(taskId, tokenA, 180_000);
        assertNotNull(task, "任务应在超时内完成");
        assertEquals(3, ((Number) task.get("status")).intValue(), "任务应成功: " + task.get("errorMessage"));
        String result = String.valueOf(task.get("result"));
        assertTrue(result.contains("30") || result.contains("1.2"), "回答应引用资料中的目标数字: " + result);

        // 4. 跨用户隔离：用户 B 检索不到 A 的文档（即使传入 A 的 documentIds）
        String tokenB = login();
        List<Map<String, Object>> bHits = search(tokenB, "公司2026年度营业收入目标是多少", List.of(docId));
        assertTrue(bHits.isEmpty(), "用户 B 不应检索到用户 A 的文档");

        // 5. 删除文档后 A 检索为空
        Map<String, Object> del = delete("/upload/document/" + docId, tokenA);
        assertEquals(Boolean.TRUE, del.get("success"), "删除文档应成功");
        List<Map<String, Object>> afterDelete = search(tokenA, "公司2026年度营业收入目标是多少", null);
        assertTrue(afterDelete.isEmpty(), "删除后不应再检索到该文档内容");
    }
}
