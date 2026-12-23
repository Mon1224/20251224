package com.agenthub.user.service;

import com.agenthub.common.result.Result;

/**
 * 每日签到服务：签到领 Token 额度、连续签到统计、签到日历
 */
public interface SignService {

    /** 今日签到并领取额度奖励（tb_sign 唯一索引防重，额度入账与流水同事务） */
    Result sign();

    /** 当月连续签到次数（Redis BitMap，沿用原项目方案） */
    Result signCount();

    /** 查询指定月份签到日历与奖励记录 */
    Result calendar(String month);
}
