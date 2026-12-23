package com.agenthub.market.controller;

import com.agenthub.common.result.Result;
import com.agenthub.market.service.AgentTypeService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Agent 分类接口（对应原项目 /shop-type 路由）
 */
@RestController
@RequestMapping("/agent-type")
public class AgentTypeController {

    @Resource
    private AgentTypeService agentTypeService;

    /**
     * 查询 Agent 分类列表（Redis 缓存）
     */
    @GetMapping("/list")
    public Result list() {
        return agentTypeService.list();
    }
}
