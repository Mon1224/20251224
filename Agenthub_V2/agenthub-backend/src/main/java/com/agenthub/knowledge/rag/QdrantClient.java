package com.agenthub.knowledge.rag;

import jakarta.annotation.Resource;
import lombok.Data;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Qdrant REST 客户端（向量写入与检索）。
 * 每个 chunk 为一个 point：payload 携带 user_id/document_id/name/chunk_index/text，
 * 检索时强制按 user_id 过滤，保证跨用户数据隔离。
 */
@Slf4j
@Component
public class QdrantClient {

    @Resource
    private RagProperties properties;

    private RestClient rest;

    private RestClient client() {
        if (rest == null) {
            rest = RestClient.builder().baseUrl(properties.getQdrantUrl()).build();
        }
        return rest;
    }

    /** 集合不存在则创建（幂等） */
    public synchronized void ensureCollection() {
        try {
            client().get().uri("/collections/{c}", properties.getCollection())
                    .retrieve().toBodilessEntity();
        } catch (RestClientResponseException e) {
            if (e.getStatusCode().value() == 404) {
                Map<String, Object> body = Map.of(
                        "vectors", Map.of("size", properties.getVectorSize(), "distance", "Cosine"));
                client().put().uri("/collections/{c}", properties.getCollection())
                        .body(body).retrieve().toBodilessEntity();
                log.info("已创建 Qdrant 集合 {}", properties.getCollection());
            } else {
                throw e;
            }
        }
    }

    /** 批量写入向量点 */
    @SuppressWarnings("unchecked")
    public void upsert(List<Point> points) {
        if (points.isEmpty()) {
            return;
        }
        List<Map<String, Object>> payload = new ArrayList<>();
        for (Point p : points) {
            payload.add(Map.of(
                    "id", p.getId(),
                    "vector", p.getVector(),
                    "payload", p.getPayload()));
        }
        client().put().uri("/collections/{c}/points?wait=true", properties.getCollection())
                .body(Map.of("points", payload)).retrieve().toBodilessEntity();
    }

    /** 滚动拉取用户 chunk（用于 BM25 混合检索与 Chunk 管理） */
    @SuppressWarnings("unchecked")
    public List<Hit> scroll(Long userId, List<Long> documentIds, int limit) {
        List<Map<String, Object>> must = new ArrayList<>();
        must.add(Map.of("key", "user_id", "match", Map.of("value", userId)));
        if (documentIds != null && !documentIds.isEmpty()) {
            must.add(Map.of("key", "document_id", "match", Map.of("any", documentIds)));
        }
        Map<String, Object> body = new HashMap<>();
        body.put("limit", limit);
        body.put("with_payload", true);
        body.put("filter", Map.of("must", must));
        Map<String, Object> resp = client().post()
                .uri("/collections/{c}/points/scroll", properties.getCollection())
                .body(body).retrieve().body(Map.class);
        List<Hit> hits = new ArrayList<>();
        if (resp == null) {
            return hits;
        }
        Map<String, Object> result = (Map<String, Object>) resp.get("result");
        if (result == null) {
            return hits;
        }
        List<Map<String, Object>> points = (List<Map<String, Object>>) result.get("points");
        if (points == null) {
            return hits;
        }
        for (Map<String, Object> item : points) {
            Map<String, Object> p = (Map<String, Object>) item.get("payload");
            Hit hit = new Hit();
            hit.setScore(0);
            hit.setUserId(((Number) p.get("user_id")).longValue());
            hit.setDocumentId(((Number) p.get("document_id")).longValue());
            hit.setName((String) p.get("name"));
            hit.setChunkIndex(((Number) p.get("chunk_index")).intValue());
            hit.setText((String) p.get("text"));
            hits.add(hit);
        }
        return hits;
    }

    /** 向量检索：按用户过滤（可选文档范围），返回命中点 */
    @SuppressWarnings("unchecked")
    public List<Hit> search(List<Float> vector, Long userId, List<Long> documentIds, int limit) {
        Map<String, Object> userFilter = Map.of("key", "user_id", "match", Map.of("value", userId));
        List<Map<String, Object>> must = new ArrayList<>();
        must.add(userFilter);
        if (documentIds != null && !documentIds.isEmpty()) {
            must.add(Map.of("key", "document_id", "match", Map.of("any", documentIds)));
        }
        Map<String, Object> body = new HashMap<>();
        body.put("vector", vector);
        body.put("limit", limit);
        body.put("with_payload", true);
        body.put("filter", Map.of("must", must));

        Map<String, Object> resp = client().post()
                .uri("/collections/{c}/points/search", properties.getCollection())
                .body(body).retrieve().body(Map.class);
        List<Hit> hits = new ArrayList<>();
        if (resp == null) {
            return hits;
        }
        List<Map<String, Object>> result = (List<Map<String, Object>>) resp.get("result");
        if (result == null) {
            return hits;
        }
        for (Map<String, Object> item : result) {
            Hit hit = new Hit();
            hit.setScore(((Number) item.get("score")).doubleValue());
            Map<String, Object> p = (Map<String, Object>) item.get("payload");
            hit.setUserId(((Number) p.get("user_id")).longValue());
            hit.setDocumentId(((Number) p.get("document_id")).longValue());
            hit.setName((String) p.get("name"));
            hit.setChunkIndex(((Number) p.get("chunk_index")).intValue());
            hit.setText((String) p.get("text"));
            hits.add(hit);
        }
        return hits;
    }

    /** 删除某文档的全部向量点（按用户+文档过滤） */
    public void deleteByDocument(Long userId, Long documentId) {
        Map<String, Object> body = Map.of("filter", Map.of("must", List.of(
                Map.of("key", "user_id", "match", Map.of("value", userId)),
                Map.of("key", "document_id", "match", Map.of("value", documentId)))));
        client().post().uri("/collections/{c}/points/delete?wait=true", properties.getCollection())
                .body(body).retrieve().toBodilessEntity();
    }

    @Data
    public static class Point {
        private Long id;
        private List<Float> vector;
        private Map<String, Object> payload;

        public Point(Long id, List<Float> vector, Map<String, Object> payload) {
            this.id = id;
            this.vector = vector;
            this.payload = payload;
        }
    }

    @Data
    public static class Hit {
        private double score;
        private Long userId;
        private Long documentId;
        private String name;
        private int chunkIndex;
        private String text;
    }
}
