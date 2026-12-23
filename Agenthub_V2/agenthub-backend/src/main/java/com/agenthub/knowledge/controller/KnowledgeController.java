package com.agenthub.knowledge.controller;

import com.agenthub.common.context.UserHolder;
import com.agenthub.common.result.Result;
import com.agenthub.knowledge.dto.KnowledgeSearchDTO;
import com.agenthub.knowledge.service.DocumentService;
import jakarta.annotation.Resource;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * RAG 检索接口：向量召回 + rerank 精排，强制按当前用户隔离
 */
@RestController
@RequestMapping("/ai/knowledge")
public class KnowledgeController {

    @Resource
    private DocumentService documentService;

    @PostMapping("/search")
    public Result search(@Valid @RequestBody KnowledgeSearchDTO dto) {
        return Result.ok(documentService.search(
                UserHolder.getUserId(), dto.getQuery(), dto.getDocumentIds(), dto.getTopK()));
    }
}
