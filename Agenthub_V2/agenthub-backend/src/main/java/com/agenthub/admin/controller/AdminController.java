package com.agenthub.admin.controller;

import com.agenthub.admin.dto.AdminQuotaAdjustDTO;
import com.agenthub.admin.dto.SeckillPackageCreateDTO;
import com.agenthub.admin.service.AdminService;
import com.agenthub.commerce.entity.Package;
import com.agenthub.common.result.Result;
import com.agenthub.market.entity.Agent;
import jakarta.annotation.Resource;
import jakarta.validation.Valid;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 管理后台接口（A. 管理后台）：/admin/** 由 AdminInterceptor 做 ADMIN 角色校验
 */
@RestController
@RequestMapping("/admin")
public class AdminController {

    @Resource
    private AdminService adminService;

    /** 运营看板 */
    @GetMapping("/dashboard")
    public Result dashboard() {
        return adminService.dashboard();
    }

    // ---------------- Agent 管理 ----------------

    @GetMapping("/agents")
    public Result listAgents(@RequestParam(value = "current", defaultValue = "1") Integer current,
                             @RequestParam(value = "keyword", required = false) String keyword) {
        return adminService.listAgents(current, keyword);
    }

    @PostMapping("/agent")
    public Result createAgent(@RequestBody Agent agent) {
        return adminService.createAgent(agent);
    }

    @PutMapping("/agent")
    public Result updateAgent(@RequestBody Agent agent) {
        return adminService.updateAgent(agent);
    }

    @PutMapping("/agent/{id}/status/{status}")
    public Result updateAgentStatus(@PathVariable("id") Long agentId,
                                    @PathVariable("status") Integer status) {
        return adminService.updateAgentStatus(agentId, status);
    }

    // ---------------- 套餐管理 ----------------

    @GetMapping("/packages")
    public Result listPackages(@RequestParam(value = "current", defaultValue = "1") Integer current) {
        return adminService.listPackages(current);
    }

    @PostMapping("/package")
    public Result createPackage(@RequestBody Package pkg) {
        return adminService.createPackage(pkg);
    }

    @PostMapping("/package/seckill")
    public Result createSeckillPackage(@Valid @RequestBody SeckillPackageCreateDTO dto) {
        return adminService.createSeckillPackage(dto);
    }

    @PutMapping("/package/{id}/status/{status}")
    public Result updatePackageStatus(@PathVariable("id") Long packageId,
                                      @PathVariable("status") Integer status) {
        return adminService.updatePackageStatus(packageId, status);
    }

    // ---------------- 用户管理 ----------------

    @GetMapping("/users")
    public Result listUsers(@RequestParam(value = "current", defaultValue = "1") Integer current,
                            @RequestParam(value = "keyword", required = false) String keyword) {
        return adminService.listUsers(current, keyword);
    }

    @PutMapping("/user/{id}/status/{status}")
    public Result updateUserStatus(@PathVariable("id") Long userId,
                                   @PathVariable("status") Integer status) {
        return adminService.updateUserStatus(userId, status);
    }

    @PutMapping("/user/{id}/quota")
    public Result adjustQuota(@PathVariable("id") Long userId,
                              @Valid @RequestBody AdminQuotaAdjustDTO dto) {
        return adminService.adjustQuota(userId, dto);
    }

    // ---------------- 订单与运营 ----------------

    @GetMapping("/orders")
    public Result listOrders(@RequestParam(value = "current", defaultValue = "1") Integer current,
                             @RequestParam(value = "status", required = false) Integer status) {
        return adminService.listOrders(current, status);
    }

    @GetMapping("/pricing")
    public Result pricing() {
        return adminService.pricing();
    }

    @PostMapping("/ops/close-expired")
    public Result closeExpiredOrders() {
        return adminService.closeExpiredOrders();
    }

    @PostMapping("/ops/reconcile-stock")
    public Result reconcileStock() {
        return adminService.reconcileStock();
    }

    @GetMapping("/ops/channel")
    public Result channel() {
        return adminService.channel();
    }
}
