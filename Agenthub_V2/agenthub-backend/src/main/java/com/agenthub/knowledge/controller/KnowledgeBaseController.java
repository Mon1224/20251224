package com.agenthub.knowledge.controller;

import com.agenthub.common.result.Result;
import com.agenthub.knowledge.dto.KnowledgeBaseDTO;
import com.agenthub.knowledge.service.KnowledgeBaseService;
import jakarta.annotation.Resource;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * 知识库管理接口（D. 多知识库）
 */
@RestController
@RequestMapping("/knowledge/base")
public class KnowledgeBaseController {

    @Resource
    private KnowledgeBaseService knowledgeBaseService;

    @PostMapping
    public Result create(@Valid @RequestBody KnowledgeBaseDTO dto) {
        return knowledgeBaseService.create(dto.getName(), dto.getDescription());
    }

    @GetMapping("/of/me")
    public Result list() {
        return knowledgeBaseService.list();
    }

    @PutMapping("/{id}")
    public Result update(@PathVariable("id") Long id, @Valid @RequestBody KnowledgeBaseDTO dto) {
        return knowledgeBaseService.update(id, dto.getName(), dto.getDescription());
    }

    @DeleteMapping("/{id}")
    public Result delete(@PathVariable("id") Long id) {
        return knowledgeBaseService.delete(id);
    }
}
