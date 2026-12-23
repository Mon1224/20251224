package com.agenthub.commerce.vo;

import lombok.Data;

import java.time.LocalDateTime;

/**
 * 订单详情视图：订单字段平铺 + 套餐标题（一次查询返回，避免前端二次请求）
 */
@Data
public class OrderVO {

    /** 订单号 */
    private Long id;

    /** 下单用户 */
    private Long userId;

    /** 套餐 id */
    private Long packageId;

    /** 套餐标题 */
    private String packageTitle;

    /** 成交售价快照，单位分 */
    private Long price;

    /** 到账额度快照，单位 Token 点数 */
    private Long quota;

    /** 支付方式 */
    private Integer payType;

    /** 1 未支付；2 已支付；3 已关闭 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime payTime;
}
