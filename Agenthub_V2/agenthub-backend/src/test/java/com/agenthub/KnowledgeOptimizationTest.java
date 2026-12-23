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
import org.springframework.http.ResponseEntity;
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
 * D. RAG 增强集成测试：
 * 多知识库、上传解析、Chunk 查看、BM25+向量混合检索、重解析、Actuator 健康检查。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class KnowledgeOptimizationTest {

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
        assertEquals(Boolean.TRUE, resp.get("success"));
        return String.valueOf(resp.get("data"));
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

    private Map<String, Object> delete(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.DELETE, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    @SuppressWarnings("unchecked")
    private List<?> dataList(Map<String, Object> resp) {
        assertOk(resp);
        return (List<?>) resp.get("data");
    }

    private void awaitReady(String token, Long knowledgeBaseId, long docId, long timeoutMs)
            throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            Map<String, Object> resp = get("/upload/document/of/me?knowledgeBaseId=" + knowledgeBaseId, token);
            if (resp != null && Boolean.TRUE.equals(resp.get("success"))) {
                List<?> docs = (List<?>) resp.get("data");
                for (Object o : docs) {
                    Map<?, ?> doc = (Map<?, ?>) o;
                    if (((Number) doc.get("id")).longValue() == docId) {
                        int status = ((Number) doc.get("status")).intValue();
                        if (status == 3) {
                            return;
                        }
                        if (status == 4) {
                            throw new AssertionError("文档解析失败，docId=" + docId);
                        }
                    }
                }
            }
            Thread.sleep(500);
        }
        throw new AssertionError("文档解析超时，docId=" + docId);
    }

    @Test
    @Timeout(value = 240, unit = TimeUnit.SECONDS)
    @SuppressWarnings("unchecked")
    void knowledgeBaseHybridSearchChunksAndReparse() throws Exception {
        String token = login();

        // 1. 创建知识库
        Map<String, Object> created = post("/knowledge/base", token,
                Map.of("name", "测试库-" + System.currentTimeMillis(), "description", "集成测试"));
        assertOk(created);
        long kbId = ((Number) created.get("data")).longValue();
        List<?> kbs = dataList(get("/knowledge/base/of/me", token));
        assertTrue(kbs.stream().anyMatch(k -> ((Number) ((Map<?, ?>) k).get("id")).longValue() == kbId));

        // 2. 上传 txt 到知识库
        String content = "量子纠缠实验记录\n"
                + "量子计算使用量子比特（qubit）进行并行计算，可在某些任务上超越经典计算机。\n"
                + "本文档用于验证 BM25 关键词召回与向量召回的混合检索能力。\n";
        MultiValueMap<String, Object> form = new LinkedMultiValueMap<>();
        form.add("file", new ByteArrayResource(content.getBytes(StandardCharsets.UTF_8)) {
            @Override
            public String getFilename() {
                return "kb-test-" + System.currentTimeMillis() + ".txt";
            }
        });
        form.add("knowledgeBaseId", String.valueOf(kbId));
        HttpHeaders headers = auth(token);
        headers.setContentType(MediaType.MULTIPART_FORM_DATA);
        Map<String, Object> uploaded = restTemplate.postForObject("/upload/document",
                new HttpEntity<>(form, headers), Map.class);
        assertOk(uploaded);
        long docId = ((Number) uploaded.get("data")).longValue();
        awaitReady(token, kbId, docId, 120_000);

        // 3. Chunk 列表
        List<?> chunks = dataList(get("/upload/document/" + docId + "/chunks", token));
        assertFalse(chunks.isEmpty(), "解析后应有 Chunk");
        assertTrue(chunks.stream().anyMatch(c -> String.valueOf(((Map<?, ?>) c).get("text")).contains("量子")));

        // 4. 混合检索：关键词 + 语义
        Map<String, Object> searchResp = post("/ai/knowledge/search", token,
                Map.of("query", "量子比特并行计算", "topK", 3));
        List<?> hits = dataList(searchResp);
        assertFalse(hits.isEmpty(), "混合检索应有命中");
        assertTrue(hits.stream().anyMatch(h -> String.valueOf(((Map<?, ?>) h).get("text")).contains("量子")));

        // 5. 重解析：Chunk 重建
        assertOk(post("/upload/document/" + docId + "/reparse", token, null));
        Thread.sleep(500);
        awaitReady(token, kbId, docId, 120_000);
        List<?> chunksAfter = dataList(get("/upload/document/" + docId + "/chunks", token));
        assertFalse(chunksAfter.isEmpty(), "重解析后 Chunk 应存在");

        // 6. Actuator 健康检查
        ResponseEntity<Map> health = restTemplate.exchange("/actuator/health", HttpMethod.GET,
                new HttpEntity<>(null), Map.class);
        assertEquals(200, health.getStatusCode().value());
        assertEquals("UP", health.getBody().get("status"));

        // 7. 删除知识库：文档回落到默认库
        assertOk(delete("/knowledge/base/" + kbId, token));
        List<?> allDocs = dataList(get("/upload/document/of/me", token));
        assertTrue(allDocs.stream().anyMatch(d -> ((Number) ((Map<?, ?>) d).get("id")).longValue() == docId),
                "删除知识库后文档应保留在默认库");

        // 清理
        assertOk(delete("/upload/document/" + docId, token));
    }
}
