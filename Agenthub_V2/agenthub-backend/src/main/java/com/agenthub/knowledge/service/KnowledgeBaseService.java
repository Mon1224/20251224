package com.agenthub.knowledge.service;

import com.agenthub.common.result.Result;

/**
 * 知识库管理服务（D. 多知识库）
 */
public interface KnowledgeBaseService {

    /** 新建知识库 */
    Result create(String name, String description);

    /** 我的知识库列表 */
    Result list();

    /** 重命名/更新描述 */
    Result update(Long id, String name, String description);

    /** 删除知识库（其下文档移入默认库） */
    Result delete(Long id);
}
