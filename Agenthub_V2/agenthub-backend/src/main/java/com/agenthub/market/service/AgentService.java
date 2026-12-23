package com.agenthub.market.service;

import com.agenthub.common.result.Result;

/**
 * Agent 应用市场与用户工作台服务
 */
public interface AgentService {

    /** 按分类分页查询 Agent，支持名称关键词 */
    Result queryByType(Long typeId, Integer current, String keyword);

    /** 按名称关键词分页查询 Agent */
    Result queryByName(String name, Integer current);

    /** Agent 详情（逻辑过期缓存 + 互斥锁防击穿） */
    Result queryById(Long id);

    /** 添加/移除 Agent 到工作台（写 tb_user_agent，同步 sold） */
    Result install(Long agentId, Boolean isInstall);

    /** 当前用户是否已添加该 Agent */
    Result isInstalled(Long agentId);

    /** 我的工作台 Agent 列表 */
    Result myAgents();
}
