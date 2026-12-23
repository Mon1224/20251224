package com.agenthub.notification.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户消息通知 tb_notification（G. 消息通知）
 */
@Data
@TableName("tb_notification")
public class Notification {

    /** 雪花 ID */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 接收用户 */
    private Long userId;

    /** 类型：1 点赞；2 收藏；3 评论；4 关注；5 订单；6 任务 */
    private Integer type;

    /** 标题 */
    private String title;

    /** 内容摘要 */
    private String content;

    /** 业务 id（工作流/订单/任务等） */
    private Long bizId;

    /** 是否已读，0 未读 1 已读 */
    private Integer isRead;

    private LocalDateTime createTime;
}
