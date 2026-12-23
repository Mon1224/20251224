package com.agenthub.commerce.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * Token 额度套餐表 tb_package（原 tb_voucher 改造）：
 * pay_value 为售价（分），actual_value 为到账额度（Token 点数）
 */
@Data
@TableName("tb_package")
public class Package {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 套餐标题 */
    private String title;

    /** 副标题 */
    private String subTitle;

    /** 使用规则 */
    private String rules;

    /** 售价，单位分 */
    private Long payValue;

    /** 到账额度，单位 Token 点数 */
    private Long actualValue;

    /** 0 普通套餐；1 秒杀套餐 */
    private Integer type;

    /** 1 上架；2 下架；3 过期 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
