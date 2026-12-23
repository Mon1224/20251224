package com.agenthub.commerce.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 套餐限时抢购表 tb_seckill_package（原 tb_seckill_voucher 改造），与套餐一对一
 */
@Data
@TableName("tb_seckill_package")
public class SeckillPackage {

    /** 关联的套餐 id */
    @TableId(type = IdType.INPUT)
    private Long packageId;

    /** 活动库存 */
    private Integer stock;

    /** 每用户限购数量 */
    private Integer userLimit;

    private LocalDateTime createTime;

    /** 活动开始时间 */
    private LocalDateTime beginTime;

    /** 活动结束时间 */
    private LocalDateTime endTime;

    private LocalDateTime updateTime;
}
