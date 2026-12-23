package com.agenthub.commerce.vo;

import lombok.Data;

import java.time.LocalDateTime;

/**
 * 套餐列表视图：套餐信息 + 秒杀活动信息（LEFT JOIN tb_seckill_package，沿用原项目 VoucherMapper.xml 联表风格）
 */
@Data
public class PackageVO {

    private Long id;

    private String title;

    private String subTitle;

    private String rules;

    /** 售价，单位分 */
    private Long payValue;

    /** 到账额度，单位 Token 点数 */
    private Long actualValue;

    /** 0 普通套餐；1 秒杀套餐 */
    private Integer type;

    /** 套餐状态 */
    private Integer status;

    /** 秒杀活动库存（仅秒杀套餐有值） */
    private Integer stock;

    /** 秒杀活动开始时间 */
    private LocalDateTime beginTime;

    /** 秒杀活动结束时间 */
    private LocalDateTime endTime;
}
