package com.agenthub.commerce.controller;

import com.agenthub.commerce.service.PackageOrderService;
import com.agenthub.common.result.Result;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * Token 套餐订单接口（对应原项目 /voucher-order 路由）
 */
@RestController
@RequestMapping("/package-order")
public class PackageOrderController {

    @Resource
    private PackageOrderService packageOrderService;

    /**
     * 普通购买，同步创建订单
     */
    @PostMapping("/{packageId}")
    public Result create(@PathVariable("packageId") Long packageId) {
        return packageOrderService.create(packageId);
    }

    /**
     * 限量抢购：Lua 原子预扣 + 异步建单，返回订单号
     */
    @PostMapping("/seckill/{packageId}")
    public Result seckill(@PathVariable("packageId") Long packageId) {
        return packageOrderService.seckill(packageId);
    }

    /**
     * 我的订单分页
     */
    @GetMapping("/of/me")
    public Result page(@RequestParam(value = "current", defaultValue = "1") Integer current,
                       @RequestParam(value = "status", required = false) Integer status) {
        return packageOrderService.page(current, status);
    }

    /**
     * 订单详情（含套餐标题）
     */
    @GetMapping("/{orderId}")
    public Result detail(@PathVariable("orderId") Long orderId) {
        return packageOrderService.detail(orderId);
    }

    /**
     * 模拟支付：订单 CAS + 额度入账 + 流水（同一事务，重复支付幂等）
     */
    @PutMapping("/pay/{orderId}")
    public Result pay(@PathVariable("orderId") Long orderId) {
        return packageOrderService.pay(orderId);
    }

    /**
     * 取消未支付订单
     */
    @PutMapping("/cancel/{orderId}")
    public Result cancel(@PathVariable("orderId") Long orderId) {
        return packageOrderService.cancel(orderId);
    }
}
