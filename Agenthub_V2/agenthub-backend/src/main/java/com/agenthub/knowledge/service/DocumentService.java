package com.agenthub.knowledge.service;

import com.agenthub.common.result.Result;
import org.springframework.web.multipart.MultipartFile;

import java.util.List;
import java.util.Map;

/**
 * 文档与 RAG 检索服务：上传解析入库、检索、任务上下文构建、删除、重解析、Chunk 管理
 */
public interface DocumentService {

    /** 上传文档：保存文件、落库、异步解析切分并写入 Qdrant（可指定知识库） */
    Result upload(MultipartFile file, Long knowledgeBaseId);

    /** 我的文档列表（可按知识库过滤，null 表示全部） */
    Result list(Long knowledgeBaseId);

    /** 删除文档及其向量 */
    Result delete(Long documentId);

    /** 重新解析（失败/可用文档可重建向量） */
    Result reparse(Long documentId);

    /** 查看文档的 Chunk 列表 */
    Result chunks(Long documentId);

    /** 检索文档片段（强制按当前用户过滤；支持 BM25+向量混合） */
    List<Map<String, Object>> search(Long userId, String query, List<Long> documentIds, Integer topK);

    /** 为任务构建参考资料上下文；检索失败返回 null（不阻塞任务） */
    String buildContext(Long userId, String documentIdsCsv, String query);
}
