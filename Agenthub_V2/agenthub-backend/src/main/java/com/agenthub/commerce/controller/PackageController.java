package com.agenthub.commerce.controller;

import com.agenthub.commerce.service.PackageService;
import com.agenthub.common.result.Result;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * 套餐接口（对应原项目 /voucher 路由，去掉商户维度）
 */
@RestController
@RequestMapping("/package")
public class PackageController {

    @Resource
    private PackageService packageService;

    /**
     * 在售套餐列表（联表秒杀活动返回库存与时间窗口）
     */
    @GetMapping("/list")
    public Result list() {
        return packageService.list();
    }

    /**
     * 抢购活动列表（含进行状态：NOT_STARTED / RUNNING / ENDED）
     */
    @GetMapping("/seckill/list")
    public Result seckillActivities() {
        return packageService.seckillActivities();
    }
}
