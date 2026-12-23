package com.agenthub.workflow.service.impl;

import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.notification.NotificationTypes;
import com.agenthub.notification.service.NotificationService;
import com.agenthub.user.entity.User;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.workflow.dto.WorkflowCommentDTO;
import com.agenthub.workflow.entity.Workflow;
import com.agenthub.workflow.entity.WorkflowComment;
import com.agenthub.workflow.mapper.WorkflowCommentMapper;
import com.agenthub.workflow.mapper.WorkflowMapper;
import com.agenthub.workflow.service.WorkflowCommentService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * 工作流评论实现：支持一级评论与回复（parent_id / answer_id），评论数冗余在 tb_workflow.comments；
 * V2 增强：评论点赞（Redis ZSet）、评论/回复消息通知。
 */
@Service
public class WorkflowCommentServiceImpl implements WorkflowCommentService {

    @Resource
    private WorkflowCommentMapper commentMapper;
    @Resource
    private WorkflowMapper workflowMapper;
    @Resource
    private UserMapper userMapper;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private NotificationService notificationService;

    @Override
    public Result add(WorkflowCommentDTO dto) {
        Workflow workflow = workflowMapper.selectById(dto.getWorkflowId());
        if (workflow == null) {
            throw new BizException("工作流不存在");
        }
        Long userId = UserHolder.getUserId();
        long parentId = dto.getParentId() == null ? 0 : dto.getParentId();
        long answerId = dto.getAnswerId() == null ? 0 : dto.getAnswerId();
        WorkflowComment parent = null;
        if (parentId > 0) {
            parent = commentMapper.selectById(parentId);
            if (parent == null || !parent.getWorkflowId().equals(dto.getWorkflowId())) {
                throw new BizException("回复的评论不存在");
            }
            if (answerId == 0) {
                answerId = parentId;
            }
        }
        WorkflowComment comment = new WorkflowComment();
        comment.setUserId(userId);
        comment.setWorkflowId(dto.getWorkflowId());
        comment.setParentId(parentId);
        comment.setAnswerId(answerId);
        comment.setContent(dto.getContent());
        comment.setLiked(0);
        comment.setStatus(0);
        commentMapper.insert(comment);

        workflowMapper.update(null, Wrappers.<Workflow>lambdaUpdate()
                .eq(Workflow::getId, dto.getWorkflowId())
                .setSql("comments = comments + 1"));

        // 消息通知：评论通知作者；回复额外通知被回复者
        String summary = dto.getContent() != null && dto.getContent().length() > 80
                ? dto.getContent().substring(0, 80) : dto.getContent();
        notificationService.notifyActor(userId, workflow.getUserId(), NotificationTypes.COMMENT,
                parentId > 0 ? "收到新回复" : "收到新评论",
                "有人评论了你的工作流「" + workflow.getTitle() + "」：" + summary, workflow.getId());
        if (parent != null) {
            notificationService.notifyActor(userId, parent.getUserId(), NotificationTypes.COMMENT,
                    "收到新回复", "有人回复了你的评论：" + summary, workflow.getId());
        }
        return Result.ok(comment.getId());
    }

    @Override
    public Result list(Long workflowId, Integer current) {
        Page<WorkflowComment> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        commentMapper.selectPage(page, Wrappers.<WorkflowComment>lambdaQuery()
                .eq(WorkflowComment::getWorkflowId, workflowId)
                .eq(WorkflowComment::getStatus, 0)
                .orderByDesc(WorkflowComment::getCreateTime));
        List<WorkflowComment> comments = page.getRecords();
        List<Long> userIds = comments.stream().map(WorkflowComment::getUserId).distinct().toList();
        Map<Long, User> userMap = userIds.isEmpty() ? Map.of()
                : userMapper.selectBatchIds(userIds).stream()
                .collect(Collectors.toMap(User::getId, u -> u));

        Long currentUserId = UserHolder.getUserId();
        List<Map<String, Object>> records = new ArrayList<>();
        for (WorkflowComment c : comments) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", c.getId());
            item.put("userId", c.getUserId());
            item.put("workflowId", c.getWorkflowId());
            item.put("parentId", c.getParentId());
            item.put("answerId", c.getAnswerId());
            item.put("content", c.getContent());
            item.put("liked", c.getLiked());
            item.put("likedByMe", stringRedisTemplate.opsForZSet()
                    .score(RedisConstants.COMMENT_LIKED_KEY + c.getId(), currentUserId.toString()) != null);
            item.put("createTime", c.getCreateTime());
            User author = userMap.get(c.getUserId());
            if (author != null) {
                item.put("authorName", author.getNickName());
                item.put("authorIcon", author.getIcon());
            }
            records.add(item);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", records);
        return Result.ok(result);
    }

    @Override
    public Result like(Long commentId) {
        WorkflowComment comment = commentMapper.selectById(commentId);
        if (comment == null) {
            throw new BizException("评论不存在");
        }
        Long userId = UserHolder.getUserId();
        String key = RedisConstants.COMMENT_LIKED_KEY + commentId;
        Double score = stringRedisTemplate.opsForZSet().score(key, userId.toString());
        if (score == null) {
            stringRedisTemplate.opsForZSet().add(key, userId.toString(), System.currentTimeMillis());
            commentMapper.update(null, Wrappers.<WorkflowComment>lambdaUpdate()
                    .eq(WorkflowComment::getId, commentId)
                    .setSql("liked = liked + 1"));
        } else {
            stringRedisTemplate.opsForZSet().remove(key, userId.toString());
            commentMapper.update(null, Wrappers.<WorkflowComment>lambdaUpdate()
                    .eq(WorkflowComment::getId, commentId)
                    .gt(WorkflowComment::getLiked, 0)
                    .setSql("liked = liked - 1"));
        }
        return Result.ok();
    }
}
