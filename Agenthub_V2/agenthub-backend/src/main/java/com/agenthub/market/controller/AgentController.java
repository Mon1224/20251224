package com.agenthub.market.controller;

import com.agenthub.common.result.Result;
import com.agenthub.market.service.AgentService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * Agent 应用市场与工作台接口（对应原项目 /shop/** 路由，新增安装/移除）
 */
@RestController
@RequestMapping("/agent")
public class AgentController {

    @Resource
    private AgentService agentService;

    /**
     * 按分类分页查询 Agent（原 /shop/of/type，去掉 x、y 地理参数）
     */
    @GetMapping("/of/type")
    public Result queryByType(
            @RequestParam(value = "typeId", required = false) Long typeId,
            @RequestParam(value = "current", defaultValue = "1") Integer current,
            @RequestParam(value = "keyword", required = false) String keyword) {
        return agentService.queryByType(typeId, current, keyword);
    }

    /**
     * 按名称关键词搜索 Agent（原 /shop/of/name）
     */
    @GetMapping("/of/name")
    public Result queryByName(
            @RequestParam(value = "name", required = false) String name,
            @RequestParam(value = "current", defaultValue = "1") Integer current) {
        return agentService.queryByName(name, current);
    }

    /**
     * 我的工作台 Agent 列表
     */
    @GetMapping("/of/me")
    public Result myAgents() {
        return agentService.myAgents();
    }

    /**
     * 是否已添加该 Agent 到工作台
     */
    @GetMapping("/install/or/not/{id}")
    public Result isInstalled(@PathVariable("id") Long agentId) {
        return agentService.isInstalled(agentId);
    }

    /**
     * 添加 / 移除 Agent 到工作台（true 添加，false 移除）
     */
    @PutMapping("/install/{id}/{isInstall}")
    public Result install(@PathVariable("id") Long agentId,
                          @PathVariable("isInstall") Boolean isInstall) {
        return agentService.install(agentId, isInstall);
    }

    /**
     * Agent 详情（缓存穿透/击穿方案沿用原项目）
     */
    @GetMapping("/{id}")
    public Result queryById(@PathVariable("id") Long id) {
        return agentService.queryById(id);
    }
}
