package com.agenthub.workflow.service.impl;

import cn.hutool.core.bean.BeanUtil;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.dto.UserDTO;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.notification.NotificationTypes;
import com.agenthub.notification.service.NotificationService;
import com.agenthub.user.entity.User;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.workflow.dto.ScrollResult;
import com.agenthub.workflow.entity.Collect;
import com.agenthub.workflow.entity.Follow;
import com.agenthub.workflow.entity.Workflow;
import com.agenthub.workflow.mapper.CollectMapper;
import com.agenthub.workflow.mapper.FollowMapper;
import com.agenthub.workflow.mapper.WorkflowCommentMapper;
import com.agenthub.workflow.mapper.WorkflowMapper;
import com.agenthub.workflow.service.WorkflowService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.data.redis.core.ZSetOperations;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * 工作流社区实现（方案 3.x / 5.5，沿用原项目点赞与 Feed 流方案）：
 * - 点赞：Redis ZSet（value=userId，score=点赞时间戳）判重与排序，DB liked 冗余计数
 * - 收藏：tb_collect 唯一索引 + collect 冗余计数
 * - Feed 流：发布时推送 workflowId 到粉丝 ZSet 收件箱，读取用 score+offset 滚动分页
 */
@Slf4j
@Service
public class WorkflowServiceImpl implements WorkflowService {

    @Resource
    private WorkflowMapper workflowMapper;
    @Resource
    private CollectMapper collectMapper;
    @Resource
    private FollowMapper followMapper;
    @Resource
    private UserMapper userMapper;
    @Resource
    private WorkflowCommentMapper commentMapper;
    @Resource
    private NotificationService notificationService;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    @Override
    public Result save(Workflow workflow) {
        Long userId = UserHolder.getUserId();
        workflow.setId(null);
        workflow.setUserId(userId);
        // 兼容前端不传可选项：数据库列为 NOT NULL
        if (workflow.getImages() == null) {
            workflow.setImages("");
        }
        if (workflow.getContent() == null) {
            workflow.setContent("");
        }
        if (workflow.getTitle() == null) {
            workflow.setTitle("");
        }
        workflow.setLiked(0);
        workflow.setCollect(0);
        workflow.setComments(0);
        workflow.setCreateTime(null);
        workflow.setUpdateTime(null);
        workflowMapper.insert(workflow);

        // 推送到粉丝收件箱（推模式）
        List<Follow> fans = followMapper.selectList(Wrappers.<Follow>lambdaQuery()
                .eq(Follow::getFollowUserId, userId));
        if (!fans.isEmpty()) {
            long now = System.currentTimeMillis();
            for (Follow fan : fans) {
                stringRedisTemplate.opsForZSet().add(
                        RedisConstants.FEED_KEY + fan.getUserId(),
                        String.valueOf(workflow.getId()), now);
            }
        }
        return Result.ok(workflow.getId());
    }

    @Override
    public Result update(Workflow workflow) {
        if (workflow.getId() == null) {
            throw new BizException("工作流 id 不能为空");
        }
        Workflow db = workflowMapper.selectById(workflow.getId());
        if (db == null) {
            throw new BizException("工作流不存在");
        }
        if (!db.getUserId().equals(UserHolder.getUserId())) {
            throw new BizException("只能编辑自己发布的工作流");
        }
        if (workflow.getTitle() != null) {
            db.setTitle(workflow.getTitle());
        }
        if (workflow.getImages() != null) {
            db.setImages(workflow.getImages());
        }
        if (workflow.getContent() != null) {
            db.setContent(workflow.getContent());
        }
        workflowMapper.updateById(db);
        return Result.ok();
    }

    @Override
    public Result delete(Long workflowId) {
        Workflow db = workflowMapper.selectById(workflowId);
        if (db == null) {
            throw new BizException("工作流不存在");
        }
        if (!db.getUserId().equals(UserHolder.getUserId())) {
            throw new BizException("只能删除自己发布的工作流");
        }
        // 级联清理：评论、收藏、点赞缓存、粉丝收件箱
        commentMapper.delete(Wrappers.<com.agenthub.workflow.entity.WorkflowComment>lambdaQuery()
                .eq(com.agenthub.workflow.entity.WorkflowComment::getWorkflowId, workflowId));
        collectMapper.delete(Wrappers.<Collect>lambdaQuery().eq(Collect::getWorkflowId, workflowId));
        workflowMapper.deleteById(workflowId);
        stringRedisTemplate.delete(RedisConstants.WORKFLOW_LIKED_KEY + workflowId);
        List<Follow> fans = followMapper.selectList(Wrappers.<Follow>lambdaQuery()
                .eq(Follow::getFollowUserId, db.getUserId()));
        for (Follow fan : fans) {
            stringRedisTemplate.opsForZSet().remove(
                    RedisConstants.FEED_KEY + fan.getUserId(), String.valueOf(workflowId));
        }
        return Result.ok();
    }

    @Override
    public Result detail(Long workflowId) {
        Workflow wf = workflowMapper.selectById(workflowId);
        if (wf == null) {
            throw new BizException("工作流不存在");
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("id", wf.getId());
        result.put("userId", wf.getUserId());
        result.put("title", wf.getTitle());
        result.put("images", wf.getImages());
        result.put("content", wf.getContent());
        result.put("liked", wf.getLiked());
        result.put("collect", wf.getCollect());
        result.put("comments", wf.getComments());
        result.put("createTime", wf.getCreateTime());

        User author = userMapper.selectById(wf.getUserId());
        if (author != null) {
            result.put("authorName", author.getNickName());
            result.put("authorIcon", author.getIcon());
        }
        Long userId = UserHolder.getUserId();
        boolean liked = false;
        boolean collected = false;
        if (userId != null) {
            liked = stringRedisTemplate.opsForZSet()
                    .score(RedisConstants.WORKFLOW_LIKED_KEY + workflowId, userId.toString()) != null;
            collected = collectMapper.selectCount(Wrappers.<Collect>lambdaQuery()
                    .eq(Collect::getUserId, userId)
                    .eq(Collect::getWorkflowId, workflowId)) > 0;
        }
        result.put("likedByMe", liked);
        result.put("collectedByMe", collected);
        return Result.ok(result);
    }

    @Override
    public Result hot() {
        List<Workflow> list = workflowMapper.selectList(Wrappers.<Workflow>lambdaQuery()
                .orderByDesc(Workflow::getLiked)
                .last("LIMIT " + SystemConstants.MAX_PAGE_SIZE));
        return Result.ok(withAuthors(list));
    }

    @Override
    public Result ofMe(Integer current) {
        Long userId = UserHolder.getUserId();
        Page<Workflow> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        workflowMapper.selectPage(page, Wrappers.<Workflow>lambdaQuery()
                .eq(Workflow::getUserId, userId)
                .orderByDesc(Workflow::getCreateTime));
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", withAuthors(page.getRecords()));
        return Result.ok(result);
    }

    @Override
    public Result ofUser(Long userId, Integer current) {
        Page<Workflow> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        workflowMapper.selectPage(page, Wrappers.<Workflow>lambdaQuery()
                .eq(Workflow::getUserId, userId)
                .orderByDesc(Workflow::getCreateTime));
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", withAuthors(page.getRecords()));
        return Result.ok(result);
    }

    @Override
    public Result ofFollow(Long maxTime, Integer offset) {
        Long userId = UserHolder.getUserId();
        String key = RedisConstants.FEED_KEY + userId;
        long max = maxTime == null ? System.currentTimeMillis() : maxTime;
        int offsetVal = offset == null ? 0 : offset;

        Set<ZSetOperations.TypedTuple<String>> tuples = stringRedisTemplate.opsForZSet()
                .reverseRangeByScoreWithScores(key, 0, max, offsetVal, 2);
        ScrollResult<Map<String, Object>> result = new ScrollResult<>();
        if (tuples == null || tuples.isEmpty()) {
            result.setList(List.of());
            result.setMinTime(max);
            result.setOffset(0);
            return Result.ok(result);
        }
        List<Long> ids = tuples.stream()
                .map(t -> Long.valueOf(Objects.requireNonNull(t.getValue())))
                .collect(Collectors.toList());
        Map<Long, Workflow> workflowMap = workflowMapper.selectBatchIds(ids).stream()
                .collect(Collectors.toMap(Workflow::getId, w -> w));
        List<Workflow> ordered = ids.stream()
                .map(workflowMap::get)
                .filter(Objects::nonNull)
                .collect(Collectors.toList());

        // 计算下一页的 maxTime 与同分偏移
        long minTime = 0;
        int os = 1;
        for (ZSetOperations.TypedTuple<String> tuple : tuples) {
            long time = Objects.requireNonNull(tuple.getScore()).longValue();
            if (time == minTime) {
                os++;
            } else {
                minTime = time;
                os = 1;
            }
        }
        result.setList(withAuthors(ordered));
        result.setMinTime(minTime);
        result.setOffset(os);
        return Result.ok(result);
    }

    @Override
    public Result like(Long workflowId) {
        Workflow wf = workflowMapper.selectById(workflowId);
        if (wf == null) {
            throw new BizException("工作流不存在");
        }
        Long userId = UserHolder.getUserId();
        String key = RedisConstants.WORKFLOW_LIKED_KEY + workflowId;
        Double score = stringRedisTemplate.opsForZSet().score(key, userId.toString());
        if (score == null) {
            stringRedisTemplate.opsForZSet().add(key, userId.toString(), System.currentTimeMillis());
            workflowMapper.update(null, Wrappers.<Workflow>lambdaUpdate()
                    .eq(Workflow::getId, workflowId)
                    .setSql("liked = liked + 1"));
            notificationService.notifyActor(userId, wf.getUserId(), NotificationTypes.LIKE,
                    "收到新的点赞", "有人赞了你的工作流「" + wf.getTitle() + "」", workflowId);
        } else {
            stringRedisTemplate.opsForZSet().remove(key, userId.toString());
            workflowMapper.update(null, Wrappers.<Workflow>lambdaUpdate()
                    .eq(Workflow::getId, workflowId)
                    .gt(Workflow::getLiked, 0)
                    .setSql("liked = liked - 1"));
        }
        return Result.ok();
    }

    @Override
    public Result likes(Long workflowId) {
        Set<String> ids = stringRedisTemplate.opsForZSet()
                .reverseRange(RedisConstants.WORKFLOW_LIKED_KEY + workflowId, 0, 4);
        if (ids == null || ids.isEmpty()) {
            return Result.ok(List.of());
        }
        List<Long> userIds = ids.stream().map(Long::valueOf).collect(Collectors.toList());
        Map<Long, User> userMap = userMapper.selectBatchIds(userIds).stream()
                .collect(Collectors.toMap(User::getId, u -> u));
        List<UserDTO> result = new ArrayList<>();
        for (Long id : userIds) {
            User user = userMap.get(id);
            if (user != null) {
                result.add(BeanUtil.copyProperties(user, UserDTO.class));
            }
        }
        return Result.ok(result);
    }

    @Override
    public Result collect(Long workflowId) {
        Workflow wf = workflowMapper.selectById(workflowId);
        if (wf == null) {
            throw new BizException("工作流不存在");
        }
        Long userId = UserHolder.getUserId();
        long count = collectMapper.selectCount(Wrappers.<Collect>lambdaQuery()
                .eq(Collect::getUserId, userId)
                .eq(Collect::getWorkflowId, workflowId));
        if (count == 0) {
            try {
                Collect collect = new Collect();
                collect.setUserId(userId);
                collect.setWorkflowId(workflowId);
                collectMapper.insert(collect);
                workflowMapper.update(null, Wrappers.<Workflow>lambdaUpdate()
                        .eq(Workflow::getId, workflowId)
                        .setSql("collect = collect + 1"));
                notificationService.notifyActor(userId, wf.getUserId(), NotificationTypes.COLLECT,
                        "收到新的收藏", "有人收藏了你的工作流「" + wf.getTitle() + "」", workflowId);
            } catch (DuplicateKeyException e) {
                // 并发重复收藏：唯一索引兜底
            }
        } else {
            collectMapper.delete(Wrappers.<Collect>lambdaQuery()
                    .eq(Collect::getUserId, userId)
                    .eq(Collect::getWorkflowId, workflowId));
            workflowMapper.update(null, Wrappers.<Workflow>lambdaUpdate()
                    .eq(Workflow::getId, workflowId)
                    .gt(Workflow::getCollect, 0)
                    .setSql("collect = collect - 1"));
        }
        return Result.ok();
    }

    @Override
    public Result collectOfMe(Integer current) {
        Long userId = UserHolder.getUserId();
        Page<Collect> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        collectMapper.selectPage(page, Wrappers.<Collect>lambdaQuery()
                .eq(Collect::getUserId, userId)
                .orderByDesc(Collect::getCreateTime));
        List<Long> ids = page.getRecords().stream().map(Collect::getWorkflowId).toList();
        List<Workflow> workflows = ids.isEmpty() ? List.of() : workflowMapper.selectBatchIds(ids);
        Map<Long, Workflow> workflowMap = workflows.stream()
                .collect(Collectors.toMap(Workflow::getId, w -> w));
        List<Workflow> ordered = ids.stream()
                .map(workflowMap::get)
                .filter(Objects::nonNull)
                .collect(Collectors.toList());
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", withAuthors(ordered));
        return Result.ok(result);
    }

    /** 批量补充作者昵称与头像 */
    private List<Map<String, Object>> withAuthors(List<Workflow> workflows) {
        if (workflows == null || workflows.isEmpty()) {
            return List.of();
        }
        List<Long> authorIds = workflows.stream().map(Workflow::getUserId).distinct().toList();
        Map<Long, User> userMap = userMapper.selectBatchIds(authorIds).stream()
                .collect(Collectors.toMap(User::getId, u -> u));
        List<Map<String, Object>> result = new ArrayList<>();
        for (Workflow wf : workflows) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", wf.getId());
            item.put("userId", wf.getUserId());
            item.put("title", wf.getTitle());
            item.put("images", wf.getImages());
            item.put("content", wf.getContent());
            item.put("liked", wf.getLiked());
            item.put("collect", wf.getCollect());
            item.put("comments", wf.getComments());
            item.put("createTime", wf.getCreateTime());
            User author = userMap.get(wf.getUserId());
            if (author != null) {
                item.put("authorName", author.getNickName());
                item.put("authorIcon", author.getIcon());
            }
            result.add(item);
        }
        return result;
    }
}
