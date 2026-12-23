package com.agenthub.workflow.controller;

import com.agenthub.common.ratelimit.RateLimit;
import com.agenthub.common.result.Result;
import com.agenthub.workflow.entity.Workflow;
import com.agenthub.workflow.service.WorkflowService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 工作流社区接口（对应原项目 /blog 路由）
 */
@RestController
@RequestMapping("/workflow")
public class WorkflowController {

    @Resource
    private WorkflowService workflowService;

    /**
     * 发布工作流（title/images/content）
     */
    @PostMapping
    @RateLimit(name = "workflow-publish", limit = 5, windowSeconds = 60)
    public Result save(@RequestBody Workflow workflow) {
        return workflowService.save(workflow);
    }

    /**
     * 编辑工作流（仅作者）
     */
    @PutMapping
    public Result update(@RequestBody Workflow workflow) {
        return workflowService.update(workflow);
    }

    /**
     * 删除工作流（仅作者）
     */
    @DeleteMapping("/{id}")
    public Result delete(@PathVariable("id") Long workflowId) {
        return workflowService.delete(workflowId);
    }

    /**
     * 热门工作流（按点赞数排序）
     */
    @GetMapping("/hot")
    public Result hot() {
        return workflowService.hot();
    }

    /**
     * 我发布的工作流
     */
    @GetMapping("/of/me")
    public Result ofMe(@RequestParam(value = "current", defaultValue = "1") Integer current) {
        return workflowService.ofMe(current);
    }

    /**
     * 某用户主页的工作流
     */
    @GetMapping("/of/user")
    public Result ofUser(@RequestParam("id") Long userId,
                         @RequestParam(value = "current", defaultValue = "1") Integer current) {
        return workflowService.ofUser(userId, current);
    }

    /**
     * 关注作者的工作流 Feed 流（滚动分页：max + offset）
     */
    @GetMapping("/of/follow")
    public Result ofFollow(
            @RequestParam(value = "max", required = false) Long max,
            @RequestParam(value = "offset", defaultValue = "0") Integer offset) {
        return workflowService.ofFollow(max, offset);
    }

    /**
     * 点赞 / 取消点赞
     */
    @PutMapping("/like/{id}")
    public Result like(@PathVariable("id") Long workflowId) {
        return workflowService.like(workflowId);
    }

    /**
     * 最早点赞的用户列表
     */
    @GetMapping("/likes/{id}")
    public Result likes(@PathVariable("id") Long workflowId) {
        return workflowService.likes(workflowId);
    }

    /**
     * 收藏 / 取消收藏
     */
    @PutMapping("/collect/{id}")
    public Result collect(@PathVariable("id") Long workflowId) {
        return workflowService.collect(workflowId);
    }

    /**
     * 我的收藏列表
     */
    @GetMapping("/collect/of/me")
    public Result collectOfMe(@RequestParam(value = "current", defaultValue = "1") Integer current) {
        return workflowService.collectOfMe(current);
    }

    /**
     * 工作流详情（作者信息 + 当前用户点赞/收藏状态）
     */
    @GetMapping("/{id}")
    public Result detail(@PathVariable("id") Long workflowId) {
        return workflowService.detail(workflowId);
    }
}
