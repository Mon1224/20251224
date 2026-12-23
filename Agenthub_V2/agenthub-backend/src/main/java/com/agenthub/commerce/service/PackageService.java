package com.agenthub.commerce.service;

import com.agenthub.common.result.Result;

/**
 * 套餐服务：在售套餐列表（联表秒杀活动信息）、进行中的抢购活动列表
 */
public interface PackageService {

    /** 查询在售套餐列表 */
    Result list();

    /** 查询抢购活动列表（含进行状态） */
    Result seckillActivities();
}
