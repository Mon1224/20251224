package com.agenthub.notification.service;

import com.agenthub.common.result.Result;

/**
 * 消息通知服务（G. 消息通知）
 */
public interface NotificationService {

    /** 写入一条通知 */
    void notify(Long userId, int type, String title, String content, Long bizId);

    /** 事件通知：操作者与接收者相同时跳过（避免自赞自评打扰） */
    void notifyActor(Long actorId, Long targetId, int type, String title, String content, Long bizId);

    /** 我的通知分页 */
    Result list(Integer current, Boolean unreadOnly);

    /** 未读数量 */
    Result unreadCount();

    /** 标记单条已读 */
    Result markRead(Long id);

    /** 全部已读 */
    Result markAllRead();
}
