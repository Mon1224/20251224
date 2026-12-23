package com.agenthub.commerce.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * Token 套餐订单表 tb_package_order（原 tb_voucher_order 改造）：
 * id 由 RedisIdWorker 生成雪花号兼作订单号；price/quota 为成交快照
 */
@Data
@TableName("tb_package_order")
public class PackageOrder {

    /** 雪花订单号 */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 下单用户 */
    private Long userId;

    /** 购买的套餐 id */
    private Long packageId;

    /** 成交售价快照，单位分 */
    private Long price;

    /** 到账额度快照，单位 Token 点数 */
    private Long quota;

    /** 1 余额支付；2 支付宝；3 微信 */
    private Integer payType;

    /** 1 未支付；2 已支付；3 已关闭 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime payTime;

    private LocalDateTime updateTime;
}
