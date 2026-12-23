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
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.UserInfoMapper;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.workflow.entity.Follow;
import com.agenthub.workflow.mapper.FollowMapper;
import com.agenthub.workflow.service.FollowService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * 关注实现（沿用原项目方案）：
 * Redis Set 保存关注关系（共同关注用交集），MySQL 为权威数据，fans/followee 冗余计数。
 */
@Service
public class FollowServiceImpl implements FollowService {

    @Resource
    private FollowMapper followMapper;
    @Resource
    private UserMapper userMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private NotificationService notificationService;

    @Override
    public Result follow(Long followUserId, Boolean isFollow) {
        Long userId = UserHolder.getUserId();
        if (followUserId.equals(userId)) {
            throw new BizException("不能关注自己");
        }
        if (userMapper.selectById(followUserId) == null) {
            throw new BizException("用户不存在");
        }
        long exists = followMapper.selectCount(Wrappers.<Follow>lambdaQuery()
                .eq(Follow::getUserId, userId)
                .eq(Follow::getFollowUserId, followUserId));
        if (Boolean.TRUE.equals(isFollow)) {
            if (exists == 0) {
                Follow follow = new Follow();
                follow.setUserId(userId);
                follow.setFollowUserId(followUserId);
                followMapper.insert(follow);
                stringRedisTemplate.opsForSet().add(
                        RedisConstants.FOLLOW_KEY + userId, followUserId.toString());
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .setSql("followee = followee + 1"));
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, followUserId)
                        .setSql("fans = fans + 1"));
                notificationService.notifyActor(userId, followUserId, NotificationTypes.FOLLOW,
                        "收到新的关注", "有人关注了你", userId);
            }
        } else {
            int deleted = followMapper.delete(Wrappers.<Follow>lambdaQuery()
                    .eq(Follow::getUserId, userId)
                    .eq(Follow::getFollowUserId, followUserId));
            if (deleted > 0) {
                stringRedisTemplate.opsForSet().remove(
                        RedisConstants.FOLLOW_KEY + userId, followUserId.toString());
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .setSql("followee = IF(followee > 0, followee - 1, 0)"));
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, followUserId)
                        .setSql("fans = IF(fans > 0, fans - 1, 0)"));
            }
        }
        return Result.ok();
    }

    @Override
    public Result isFollow(Long followUserId) {
        Long userId = UserHolder.getUserId();
        long count = followMapper.selectCount(Wrappers.<Follow>lambdaQuery()
                .eq(Follow::getUserId, userId)
                .eq(Follow::getFollowUserId, followUserId));
        return Result.ok(count > 0);
    }

    @Override
    public Result followCommon(Long followUserId) {
        Long userId = UserHolder.getUserId();
        Set<String> intersect = stringRedisTemplate.opsForSet().intersect(
                RedisConstants.FOLLOW_KEY + userId,
                RedisConstants.FOLLOW_KEY + followUserId);
        if (intersect == null || intersect.isEmpty()) {
            return Result.ok(List.of());
        }
        List<Long> ids = intersect.stream().map(Long::valueOf).collect(Collectors.toList());
        List<User> users = userMapper.selectBatchIds(ids);
        List<UserDTO> result = users.stream()
                .map(u -> BeanUtil.copyProperties(u, UserDTO.class))
                .collect(Collectors.toList());
        return Result.ok(result);
    }

    @Override
    public Result followOfMe(String type, Integer current) {
        Long userId = UserHolder.getUserId();
        Page<Follow> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        boolean fans = "fans".equalsIgnoreCase(type);
        if (fans) {
            followMapper.selectPage(page, Wrappers.<Follow>lambdaQuery()
                    .eq(Follow::getFollowUserId, userId)
                    .orderByDesc(Follow::getCreateTime));
        } else {
            followMapper.selectPage(page, Wrappers.<Follow>lambdaQuery()
                    .eq(Follow::getUserId, userId)
                    .orderByDesc(Follow::getCreateTime));
        }
        List<Long> userIds = page.getRecords().stream()
                .map(f -> fans ? f.getUserId() : f.getFollowUserId())
                .collect(Collectors.toList());
        Map<Long, User> userMap = userIds.isEmpty() ? Map.of()
                : userMapper.selectBatchIds(userIds).stream()
                .collect(Collectors.toMap(User::getId, u -> u));
        List<Map<String, Object>> records = new ArrayList<>();
        for (Long id : userIds) {
            User user = userMap.get(id);
            if (user == null) {
                continue;
            }
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", user.getId());
            item.put("nickName", user.getNickName());
            item.put("icon", user.getIcon());
            records.add(item);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", records);
        return Result.ok(result);
    }
}
