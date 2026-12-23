package com.agenthub.market.service;

import com.agenthub.common.result.Result;

/**
 * Agent 分类服务
 */
public interface AgentTypeService {

    /** 查询 Agent 分类列表（Redis 缓存） */
    Result list();
}
