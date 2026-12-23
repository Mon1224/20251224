package com.agenthub.knowledge.rag;

import lombok.Data;
import org.springframework.boot.context.properties.ConfigurationProperties;
import org.springframework.stereotype.Component;

/**
 * RAG 配置：本地推理 sidecar 与 Qdrant
 */
@Data
@Component
@ConfigurationProperties(prefix = "agenthub.rag")
public class RagProperties {

    /** 推理 sidecar 地址（/embed、/rerank） */
    private String embeddingUrl = "http://127.0.0.1:8009";

    /** Qdrant REST 地址 */
    private String qdrantUrl = "http://127.0.0.1:6333";

    /** 向量集合名 */
    private String collection = "agenthub_docs";

    /** 向量维度（Qwen3-Embedding-0.6B 输出 1024） */
    private int vectorSize = 1024;

    /** 切分块大小（字符） */
    private int chunkSize = 400;

    /** 切分重叠（字符） */
    private int chunkOverlap = 80;

    /** 向量召回数量 */
    private int retrieveTopK = 8;

    /** rerank 后保留数量 */
    private int rerankTopN = 4;

    /** 上传文件存储目录 */
    private String uploadDir;

    // ---------------- D. RAG 增强 ----------------

    /** 是否启用 BM25 + 向量混合检索 */
    private boolean hybridEnabled = true;

    /** BM25 召回数量 */
    private int bm25TopK = 20;

    /** BM25 索引候选 chunk 上限（按用户文档滚动拉取） */
    private int bm25MaxDocs = 300;

    /** BM25 中文停用词文件路径（Qdrantbm25 提供的 chinese.txt） */
    private String bm25StopwordsPath = "E:/models/Qdrantbm25/chinese.txt";
}
