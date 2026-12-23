package com.agenthub.user.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * Token 额度流水表 tb_quota_log：只追加不修改
 */
@Data
@TableName("tb_quota_log")
public class QuotaLog {

    /** 雪花 ID，由 RedisIdWorker 生成 */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 用户 id */
    private Long userId;

    /** 类型，1：签到获得；2：购买充值；3：任务消费；4：任务差额退回；5：管理员调整 */
    private Integer type;

    /** 可用额度变动量，正负数 */
    private Long delta;

    /** 变动说明，如订单 id、任务 id、签到日期 */
    private String info;

    private LocalDateTime createTime;
}
