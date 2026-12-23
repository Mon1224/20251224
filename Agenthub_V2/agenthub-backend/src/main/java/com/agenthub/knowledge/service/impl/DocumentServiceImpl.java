package com.agenthub.knowledge.service.impl;

import cn.hutool.core.util.IdUtil;
import cn.hutool.core.util.StrUtil;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.knowledge.entity.Document;
import com.agenthub.knowledge.entity.KnowledgeBase;
import com.agenthub.knowledge.mapper.DocumentMapper;
import com.agenthub.knowledge.mapper.KnowledgeBaseMapper;
import com.agenthub.knowledge.rag.Bm25Index;
import com.agenthub.knowledge.rag.DocumentParser;
import com.agenthub.knowledge.rag.EmbeddingClient;
import com.agenthub.knowledge.rag.QdrantClient;
import com.agenthub.knowledge.rag.RagProperties;
import com.agenthub.knowledge.rag.TextSplitter;
import com.agenthub.knowledge.service.DocumentService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

/**
 * 文档与 RAG 检索实现（V2 增强）：
 * 上传 → 存盘 → tb_document → 异步解析切分 → Qwen3-Embedding → Qdrant；
 * 检索：向量召回 + BM25 关键词召回（RRF 融合）→ bge-reranker 精排；
 * 支持多知识库、失败重解析、Chunk 查看。
 */
@Slf4j
@Service
public class DocumentServiceImpl implements DocumentService {

    private static final List<String> ALLOWED_TYPES = List.of("pdf", "docx", "txt", "md");

    @Resource
    private DocumentMapper documentMapper;
    @Resource
    private KnowledgeBaseMapper knowledgeBaseMapper;
    @Resource
    private RagProperties properties;
    @Resource
    private DocumentParser documentParser;
    @Resource
    private TextSplitter textSplitter;
    @Resource
    private EmbeddingClient embeddingClient;
    @Resource
    private QdrantClient qdrantClient;
    @Resource
    private RedisIdWorker redisIdWorker;

    private final ExecutorService parseExecutor = Executors.newFixedThreadPool(2,
            new java.util.concurrent.ThreadFactory() {
                private final AtomicInteger seq = new AtomicInteger(1);

                @Override
                public Thread newThread(Runnable r) {
                    return new Thread(r, "document-parser-" + seq.getAndIncrement());
                }
            });

    @Override
    public Result upload(MultipartFile file, Long knowledgeBaseId) {
        if (file == null || file.isEmpty()) {
            throw new BizException("请选择要上传的文件");
        }
        String originalName = file.getOriginalFilename();
        if (originalName == null || !originalName.contains(".")) {
            throw new BizException("文件格式不支持");
        }
        String type = originalName.substring(originalName.lastIndexOf('.') + 1).toLowerCase();
        if (!ALLOWED_TYPES.contains(type)) {
            throw new BizException("仅支持 pdf、docx、txt、md 格式");
        }
        Long userId = UserHolder.getUserId();
        if (knowledgeBaseId != null) {
            KnowledgeBase kb = knowledgeBaseMapper.selectById(knowledgeBaseId);
            if (kb == null || !kb.getUserId().equals(userId)) {
                throw new BizException("知识库不存在");
            }
        }
        try {
            Path dir = Paths.get(properties.getUploadDir(), String.valueOf(userId));
            Files.createDirectories(dir);
            Path target = dir.resolve(IdUtil.fastSimpleUUID() + "." + type);
            Files.copy(file.getInputStream(), target);

            Document doc = new Document();
            doc.setId(redisIdWorker.nextId("doc"));
            doc.setUserId(userId);
            doc.setKnowledgeBaseId(knowledgeBaseId);
            doc.setName(originalName);
            doc.setPath(target.toString());
            doc.setType(type);
            doc.setSize(file.getSize());
            doc.setStatus(SystemConstants.DOCUMENT_UPLOADED);
            documentMapper.insert(doc);

            parseExecutor.submit(() -> process(doc));
            return Result.ok(doc.getId());
        } catch (Exception e) {
            log.error("文档上传失败", e);
            throw new BizException("文档上传失败：" + e.getMessage());
        }
    }

    /** 异步解析：解析文本 → 切分 → 向量化 → 写入 Qdrant */
    private void process(Document doc) {
        updateStatus(doc.getId(), SystemConstants.DOCUMENT_PROCESSING);
        try {
            String text = documentParser.parse(Paths.get(doc.getPath()), doc.getType());
            List<String> chunks = textSplitter.split(text);
            if (chunks.isEmpty()) {
                log.warn("文档无可解析文本，documentId={}", doc.getId());
                updateStatus(doc.getId(), SystemConstants.DOCUMENT_FAILED);
                return;
            }
            List<List<Float>> vectors = embeddingClient.embedBatch(chunks);
            qdrantClient.ensureCollection();
            List<QdrantClient.Point> points = new ArrayList<>();
            for (int i = 0; i < chunks.size(); i++) {
                Map<String, Object> payload = new HashMap<>();
                payload.put("user_id", doc.getUserId());
                payload.put("document_id", doc.getId());
                payload.put("name", doc.getName());
                payload.put("chunk_index", i);
                payload.put("text", chunks.get(i));
                points.add(new QdrantClient.Point(redisIdWorker.nextId("chunk"), vectors.get(i), payload));
            }
            qdrantClient.upsert(points);
            updateStatus(doc.getId(), SystemConstants.DOCUMENT_READY);
            log.info("文档解析完成，documentId={}，chunks={}", doc.getId(), chunks.size());
        } catch (Exception e) {
            log.error("文档解析失败，documentId={}", doc.getId(), e);
            updateStatus(doc.getId(), SystemConstants.DOCUMENT_FAILED);
        }
    }

    private void updateStatus(Long documentId, int status) {
        Document update = new Document();
        update.setId(documentId);
        update.setStatus(status);
        documentMapper.updateById(update);
    }

    private Document loadOwned(Long documentId) {
        Document doc = documentMapper.selectById(documentId);
        if (doc == null || !doc.getUserId().equals(UserHolder.getUserId())) {
            throw new BizException("文档不存在");
        }
        return doc;
    }

    @Override
    public Result list(Long knowledgeBaseId) {
        Long userId = UserHolder.getUserId();
        List<Document> docs = documentMapper.selectList(Wrappers.<Document>lambdaQuery()
                .eq(Document::getUserId, userId)
                .eq(knowledgeBaseId != null, Document::getKnowledgeBaseId, knowledgeBaseId)
                .orderByDesc(Document::getCreateTime));
        docs.forEach(d -> d.setPath(null));
        return Result.ok(docs);
    }

    @Override
    public Result delete(Long documentId) {
        Document doc = loadOwned(documentId);
        try {
            qdrantClient.deleteByDocument(doc.getUserId(), documentId);
        } catch (Exception e) {
            log.warn("删除 Qdrant 向量失败（继续删除元数据），documentId={}", documentId, e);
        }
        try {
            Files.deleteIfExists(Paths.get(doc.getPath()));
        } catch (Exception e) {
            log.warn("删除文件失败，path={}", doc.getPath(), e);
        }
        documentMapper.deleteById(documentId);
        return Result.ok();
    }

    @Override
    public Result reparse(Long documentId) {
        Document doc = loadOwned(documentId);
        if (doc.getStatus() != null && doc.getStatus() == SystemConstants.DOCUMENT_PROCESSING) {
            throw new BizException("文档正在解析中，请稍后再试");
        }
        try {
            qdrantClient.deleteByDocument(doc.getUserId(), documentId);
        } catch (Exception e) {
            log.warn("重建前清理旧向量失败，documentId={}", documentId, e);
        }
        updateStatus(documentId, SystemConstants.DOCUMENT_UPLOADED);
        Document fresh = documentMapper.selectById(documentId);
        parseExecutor.submit(() -> process(fresh));
        return Result.ok();
    }

    @Override
    public Result chunks(Long documentId) {
        Document doc = loadOwned(documentId);
        List<QdrantClient.Hit> hits = qdrantClient.scroll(
                doc.getUserId(), List.of(documentId), 1000);
        hits.sort(Comparator.comparingInt(QdrantClient.Hit::getChunkIndex));
        List<Map<String, Object>> records = new ArrayList<>();
        for (QdrantClient.Hit hit : hits) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("chunkIndex", hit.getChunkIndex());
            item.put("text", hit.getText());
            records.add(item);
        }
        return Result.ok(records);
    }

    @Override
    public List<Map<String, Object>> search(Long userId, String query, List<Long> documentIds, Integer topK) {
        int rerankN = topK == null || topK <= 0 ? properties.getRerankTopN() : Math.min(topK, 20);
        qdrantClient.ensureCollection();
        List<Float> vector = embeddingClient.embed(query);
        List<QdrantClient.Hit> hits = qdrantClient.search(vector, userId, documentIds,
                properties.getRetrieveTopK());
        if (properties.isHybridEnabled()) {
            hits = fuseHybrid(userId, query, documentIds, hits);
        }
        if (hits.isEmpty()) {
            return List.of();
        }
        List<Double> scores = embeddingClient.rerank(query,
                hits.stream().map(QdrantClient.Hit::getText).collect(Collectors.toList()));
        List<int[]> order = new ArrayList<>();
        for (int i = 0; i < hits.size() && i < scores.size(); i++) {
            order.add(new int[]{i, (int) (scores.get(i) * 1_000_000)});
        }
        order.sort(Comparator.comparingInt((int[] a) -> a[1]).reversed());
        List<Map<String, Object>> result = new ArrayList<>();
        for (int i = 0; i < Math.min(rerankN, order.size()); i++) {
            QdrantClient.Hit hit = hits.get(order.get(i)[0]);
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("documentId", hit.getDocumentId());
            item.put("name", hit.getName());
            item.put("chunkIndex", hit.getChunkIndex());
            item.put("text", hit.getText());
            item.put("score", scores.get(order.get(i)[0]));
            result.add(item);
        }
        return result;
    }

    /**
     * 混合召回：BM25 关键词召回与向量召回通过 RRF（Reciprocal Rank Fusion）融合
     */
    private List<QdrantClient.Hit> fuseHybrid(Long userId, String query, List<Long> documentIds,
                                              List<QdrantClient.Hit> vectorHits) {
        List<QdrantClient.Hit> chunks;
        try {
            chunks = qdrantClient.scroll(userId, documentIds, properties.getBm25MaxDocs());
        } catch (Exception e) {
            log.warn("BM25 候选拉取失败，退化为纯向量检索", e);
            return vectorHits;
        }
        if (chunks.isEmpty()) {
            return vectorHits;
        }
        Set<String> stopwords = Bm25Index.loadStopwords(properties.getBm25StopwordsPath());
        List<String> texts = chunks.stream().map(QdrantClient.Hit::getText).collect(Collectors.toList());
        Bm25Index index = new Bm25Index(texts, stopwords);
        List<Integer> bm25Order = index.search(query, stopwords, properties.getBm25TopK());

        Map<String, Double> scores = new LinkedHashMap<>();
        Map<String, QdrantClient.Hit> hitMap = new LinkedHashMap<>();
        for (int rank = 0; rank < vectorHits.size(); rank++) {
            QdrantClient.Hit hit = vectorHits.get(rank);
            String key = hit.getDocumentId() + ":" + hit.getChunkIndex();
            hitMap.put(key, hit);
            scores.merge(key, 1.0 / (60 + rank + 1), Double::sum);
        }
        for (int rank = 0; rank < bm25Order.size(); rank++) {
            QdrantClient.Hit hit = chunks.get(bm25Order.get(rank));
            String key = hit.getDocumentId() + ":" + hit.getChunkIndex();
            hitMap.putIfAbsent(key, hit);
            scores.merge(key, 1.0 / (60 + rank + 1), Double::sum);
        }
        return scores.entrySet().stream()
                .sorted(Comparator.comparingDouble((Map.Entry<String, Double> e) -> e.getValue()).reversed())
                .limit(properties.getRetrieveTopK())
                .map(e -> hitMap.get(e.getKey()))
                .filter(Objects::nonNull)
                .collect(Collectors.toList());
    }

    @Override
    public String buildContext(Long userId, String documentIdsCsv, String query) {
        if (StrUtil.isBlank(documentIdsCsv)) {
            return null;
        }
        try {
            List<Long> ids = Arrays.stream(documentIdsCsv.split(","))
                    .map(String::trim)
                    .filter(StrUtil::isNotBlank)
                    .map(Long::parseLong)
                    .collect(Collectors.toList());
            if (ids.isEmpty()) {
                return null;
            }
            List<Map<String, Object>> hits = search(userId, query, ids, properties.getRerankTopN());
            if (hits.isEmpty()) {
                return null;
            }
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < hits.size(); i++) {
                sb.append("[资料").append(i + 1).append("] ").append(hits.get(i).get("text")).append('\n');
            }
            return sb.toString();
        } catch (Exception e) {
            log.warn("文档检索失败，任务将不带资料继续执行，userId={}", userId, e);
            return null;
        }
    }
}
