package com.agenthub.notification.controller;

import com.agenthub.common.result.Result;
import com.agenthub.notification.service.NotificationService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 消息通知接口（G. 消息通知）
 */
@RestController
@RequestMapping("/notification")
public class NotificationController {

    @Resource
    private NotificationService notificationService;

    /** 我的通知分页 */
    @GetMapping("/of/me")
    public Result list(@RequestParam(value = "current", defaultValue = "1") Integer current,
                       @RequestParam(value = "unreadOnly", defaultValue = "false") Boolean unreadOnly) {
        return notificationService.list(current, unreadOnly);
    }

    /** 未读数量 */
    @GetMapping("/unread-count")
    public Result unreadCount() {
        return notificationService.unreadCount();
    }

    /** 标记单条已读 */
    @PutMapping("/read/{id}")
    public Result markRead(@PathVariable("id") Long id) {
        return notificationService.markRead(id);
    }

    /** 全部已读 */
    @PutMapping("/read-all")
    public Result markAllRead() {
        return notificationService.markAllRead();
    }
}
