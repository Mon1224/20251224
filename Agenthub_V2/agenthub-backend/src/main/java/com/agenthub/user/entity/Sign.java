package com.agenthub.user.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDate;

/**
 * 签到表 tb_sign（原表改造）：新增 reward 当日奖励额度，唯一索引防止同一天重复领取
 */
@Data
@TableName("tb_sign")
public class Sign {

    @TableId(type = IdType.AUTO)
    private Long id;

    /** 用户 id */
    private Long userId;

    /** 签到的年 */
    private Integer year;

    /** 签到的月 */
    private Integer month;

    /** 签到的日期 */
    private LocalDate date;

    /** 当日签到获得的额度（Token 点数） */
    private Integer reward;

    /** 是否补签 */
    private Integer isBackup;
}
