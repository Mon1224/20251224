package com.agenthub.knowledge.dto;

import jakarta.validation.constraints.NotBlank;
import lombok.Data;

import java.util.List;

/**
 * 知识库检索请求
 */
@Data
public class KnowledgeSearchDTO {

    @NotBlank(message = "检索内容不能为空")
    private String query;

    /** 限定文档范围（为空表示当前用户全部可用文档） */
    private List<Long> documentIds;

    /** 返回条数（默认取 rerank-top-n） */
    private Integer topK;
}
