package com.agenthub.admin.dto;

import jakarta.validation.constraints.NotNull;
import lombok.Data;

/**
 * 管理员调整用户额度请求
 */
@Data
public class AdminQuotaAdjustDTO {

    /** 调整量：正数增加，负数扣减 */
    @NotNull(message = "调整额度不能为空")
    private Long delta;

    /** 调整原因（写入额度流水） */
    private String reason;
}
