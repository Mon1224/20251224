package com.agenthub.admin.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 管理员创建秒杀套餐（套餐 + 活动）请求
 */
@Data
public class SeckillPackageCreateDTO {

    @NotBlank(message = "套餐标题不能为空")
    private String title;

    private String subTitle;

    private String rules;

    /** 售价，单位分 */
    @NotNull(message = "售价不能为空")
    private Long payValue;

    /** 到账额度，单位 Token 点数 */
    @NotNull(message = "到账额度不能为空")
    private Long actualValue;

    @NotNull(message = "活动库存不能为空")
    private Integer stock;

    /** 每人限购数量，默认 1 */
    private Integer userLimit;

    @NotNull(message = "活动开始时间不能为空")
    private LocalDateTime beginTime;

    @NotNull(message = "活动结束时间不能为空")
    private LocalDateTime endTime;
}
