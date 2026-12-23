package com.agenthub.notification.service.impl;

import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.notification.entity.Notification;
import com.agenthub.notification.mapper.NotificationMapper;
import com.agenthub.notification.service.NotificationService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.stereotype.Service;

import java.util.Map;

/**
 * 消息通知实现：写通知失败不影响主业务（吞异常并记录日志）。
 */
@Slf4j
@Service
public class NotificationServiceImpl implements NotificationService {

    @Resource
    private NotificationMapper notificationMapper;
    @Resource
    private RedisIdWorker redisIdWorker;

    @Override
    public void notify(Long userId, int type, String title, String content, Long bizId) {
        if (userId == null) {
            return;
        }
        try {
            Notification notification = new Notification();
            notification.setId(redisIdWorker.nextId("notify"));
            notification.setUserId(userId);
            notification.setType(type);
            notification.setTitle(title);
            notification.setContent(content);
            notification.setBizId(bizId);
            notification.setIsRead(0);
            notificationMapper.insert(notification);
        } catch (Exception e) {
            log.warn("写入通知失败，userId={}，type={}", userId, type, e);
        }
    }

    @Override
    public void notifyActor(Long actorId, Long targetId, int type, String title, String content, Long bizId) {
        if (targetId == null || targetId.equals(actorId)) {
            return;
        }
        notify(targetId, type, title, content, bizId);
    }

    @Override
    public Result list(Integer current, Boolean unreadOnly) {
        Long userId = UserHolder.getUserId();
        Page<Notification> page = new Page<>(current == null ? 1 : current, 20);
        notificationMapper.selectPage(page, Wrappers.<Notification>lambdaQuery()
                .eq(Notification::getUserId, userId)
                .eq(Boolean.TRUE.equals(unreadOnly), Notification::getIsRead, 0)
                .orderByDesc(Notification::getCreateTime));
        return Result.ok(Map.of("total", page.getTotal(), "records", page.getRecords()));
    }

    @Override
    public Result unreadCount() {
        Long userId = UserHolder.getUserId();
        long count = notificationMapper.selectCount(Wrappers.<Notification>lambdaQuery()
                .eq(Notification::getUserId, userId)
                .eq(Notification::getIsRead, 0));
        return Result.ok(Map.of("unread", count));
    }

    @Override
    public Result markRead(Long id) {
        Long userId = UserHolder.getUserId();
        Notification notification = notificationMapper.selectById(id);
        if (notification == null || !notification.getUserId().equals(userId)) {
            throw new BizException("通知不存在");
        }
        notification.setIsRead(1);
        notificationMapper.updateById(notification);
        return Result.ok();
    }

    @Override
    public Result markAllRead() {
        Long userId = UserHolder.getUserId();
        notificationMapper.update(null, Wrappers.<Notification>lambdaUpdate()
                .eq(Notification::getUserId, userId)
                .eq(Notification::getIsRead, 0)
                .set(Notification::getIsRead, 1));
        return Result.ok();
    }
}
