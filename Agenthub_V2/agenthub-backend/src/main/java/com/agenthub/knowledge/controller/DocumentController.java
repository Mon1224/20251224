package com.agenthub.knowledge.controller;

import com.agenthub.common.result.Result;
import com.agenthub.knowledge.service.DocumentService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

/**
 * 文档上传与查询接口（V2 增强：知识库归属 / 重解析 / Chunk 查看）
 */
@RestController
@RequestMapping("/upload/document")
public class DocumentController {

    @Resource
    private DocumentService documentService;

    /**
     * 上传文档（pdf/docx/txt/md），可指定知识库，异步解析入库
     */
    @PostMapping
    public Result upload(@RequestParam("file") MultipartFile file,
                         @RequestParam(value = "knowledgeBaseId", required = false) Long knowledgeBaseId) {
        return documentService.upload(file, knowledgeBaseId);
    }

    /**
     * 我的文档列表（含解析状态，可按知识库过滤）
     */
    @GetMapping("/of/me")
    public Result list(@RequestParam(value = "knowledgeBaseId", required = false) Long knowledgeBaseId) {
        return documentService.list(knowledgeBaseId);
    }

    /**
     * 删除文档及其向量
     */
    @DeleteMapping("/{id}")
    public Result delete(@PathVariable("id") Long documentId) {
        return documentService.delete(documentId);
    }

    /**
     * 重新解析（失败/可用文档可重建向量）
     */
    @PostMapping("/{id}/reparse")
    public Result reparse(@PathVariable("id") Long documentId) {
        return documentService.reparse(documentId);
    }

    /**
     * 查看文档 Chunk 列表
     */
    @GetMapping("/{id}/chunks")
    public Result chunks(@PathVariable("id") Long documentId) {
        return documentService.chunks(documentId);
    }
}
