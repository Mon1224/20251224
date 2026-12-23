package com.agenthub.knowledge.rag;

import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 本地推理 sidecar 客户端：embedding（Qwen3-Embedding-0.6B）与 rerank（bge-reranker-base）
 */
@Slf4j
@Component
public class EmbeddingClient {

    @Resource
    private RagProperties properties;

    private RestClient rest;

    private RestClient client() {
        if (rest == null) {
            rest = RestClient.builder().baseUrl(properties.getEmbeddingUrl()).build();
        }
        return rest;
    }

    @SuppressWarnings("unchecked")
    public List<Float> embed(String text) {
        Map<String, Object> resp = client().post().uri("/embed")
                .body(Map.of("texts", List.of(text)))
                .retrieve().body(Map.class);
        List<List<Double>> vectors = (List<List<Double>>) resp.get("vectors");
        return toFloats(vectors.get(0));
    }

    @SuppressWarnings("unchecked")
    public List<List<Float>> embedBatch(List<String> texts) {
        Map<String, Object> resp = client().post().uri("/embed")
                .body(Map.of("texts", texts))
                .retrieve().body(Map.class);
        List<List<Double>> vectors = (List<List<Double>>) resp.get("vectors");
        List<List<Float>> result = new ArrayList<>();
        for (List<Double> v : vectors) {
            result.add(toFloats(v));
        }
        return result;
    }

    @SuppressWarnings("unchecked")
    public List<Double> rerank(String query, List<String> documents) {
        if (documents.isEmpty()) {
            return List.of();
        }
        Map<String, Object> resp = client().post().uri("/rerank")
                .body(Map.of("query", query, "documents", documents))
                .retrieve().body(Map.class);
        List<Double> scores = new ArrayList<>();
        for (Object s : (List<Object>) resp.get("scores")) {
            scores.add(((Number) s).doubleValue());
        }
        return scores;
    }

    private List<Float> toFloats(List<Double> vector) {
        List<Float> result = new ArrayList<>(vector.size());
        for (Double d : vector) {
            result.add(d.floatValue());
        }
        return result;
    }
}
