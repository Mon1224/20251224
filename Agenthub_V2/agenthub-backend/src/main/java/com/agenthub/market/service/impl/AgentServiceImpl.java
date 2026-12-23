package com.agenthub.market.service.impl;

import cn.hutool.core.bean.BeanUtil;
import cn.hutool.core.util.StrUtil;
import com.agenthub.common.cache.LocalCache;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.CacheClient;
import com.agenthub.market.entity.Agent;
import com.agenthub.market.entity.UserAgent;
import com.agenthub.market.mapper.AgentMapper;
import com.agenthub.market.mapper.UserAgentMapper;
import com.agenthub.market.service.AgentService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.Function;
import java.util.stream.Collectors;

/**
 * Agent 市场与工作台实现：
 * 列表使用 MyBatis-Plus 分页，详情使用逻辑过期缓存 + 互斥锁防击穿、空值缓存防穿透；
 * 安装/移除写 tb_user_agent（唯一索引幂等）并同步 tb_agent.sold。
 */
@Service
public class AgentServiceImpl implements AgentService {

    @Resource
    private AgentMapper agentMapper;
    @Resource
    private UserAgentMapper userAgentMapper;
    @Resource
    private CacheClient cacheClient;
    @Resource
    private LocalCache localCache;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    @Override
    public Result queryByType(Long typeId, Integer current, String keyword) {
        Page<Agent> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        agentMapper.selectPage(page, Wrappers.<Agent>lambdaQuery()
                .eq(Agent::getStatus, 1)
                .eq(typeId != null, Agent::getTypeId, typeId)
                .like(StrUtil.isNotBlank(keyword), Agent::getName, keyword)
                .orderByDesc(Agent::getSold));
        return Result.ok(page);
    }

    @Override
    public Result queryByName(String name, Integer current) {
        Page<Agent> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        agentMapper.selectPage(page, Wrappers.<Agent>lambdaQuery()
                .eq(Agent::getStatus, 1)
                .like(StrUtil.isNotBlank(name), Agent::getName, name)
                .orderByDesc(Agent::getSold));
        return Result.ok(page);
    }

    @Override
    public Result queryById(Long id) {
        String cacheKey = RedisConstants.CACHE_AGENT_KEY + id;
        // 一级缓存：本地 Caffeine（命中直接返回副本，避免污染缓存对象）
        Object local = localCache.get(cacheKey);
        if (local instanceof Agent cached) {
            return Result.ok(mask(cached));
        }
        Agent agent = cacheClient.queryWithLogicalExpire(
                RedisConstants.CACHE_AGENT_KEY, id, Agent.class,
                this::getAgentFromDb, RedisConstants.CACHE_AGENT_TTL, TimeUnit.MINUTES);
        if (agent == null) {
            // 空值缓存防穿透：存在空标记说明 Agent 确实不存在，直接拒绝（2 分钟）
            if (Boolean.TRUE.equals(stringRedisTemplate.hasKey(cacheKey))) {
                throw new BizException("Agent 不存在");
            }
            // 缓存未命中（冷启动/被删除）：回源数据库并预热缓存
            agent = getAgentFromDb(id);
            if (agent == null) {
                stringRedisTemplate.opsForValue().set(cacheKey, "", 2, TimeUnit.MINUTES);
                throw new BizException("Agent 不存在");
            }
            cacheClient.setWithLogicalExpire(cacheKey, agent,
                    RedisConstants.CACHE_AGENT_TTL, TimeUnit.MINUTES);
        }
        if (agent.getStatus() != null && agent.getStatus() == 0) {
            throw new BizException("Agent 已下架");
        }
        localCache.put(cacheKey, agent);
        return Result.ok(mask(agent));
    }

    /** 返回副本并隐藏系统提示词（内部配置不下发） */
    private Agent mask(Agent source) {
        Agent copy = new Agent();
        BeanUtil.copyProperties(source, copy);
        copy.setSystemPrompt(null);
        return copy;
    }

    @Override
    public Result install(Long agentId, Boolean isInstall) {
        Long userId = UserHolder.getUserId();
        Agent agent = agentMapper.selectById(agentId);
        if (agent == null) {
            throw new BizException("Agent 不存在");
        }
        if (agent.getStatus() != null && agent.getStatus() == 0) {
            throw new BizException("Agent 已下架，无法添加");
        }
        if (Boolean.TRUE.equals(isInstall)) {
            try {
                UserAgent ua = new UserAgent();
                ua.setUserId(userId);
                ua.setAgentId(agentId);
                userAgentMapper.insert(ua);
                // 安装量 +1
                agentMapper.update(null, Wrappers.<Agent>lambdaUpdate()
                        .eq(Agent::getId, agentId)
                        .setSql("sold = sold + 1"));
            } catch (DuplicateKeyException e) {
                // 已添加：幂等返回
            }
        } else {
            int deleted = userAgentMapper.delete(Wrappers.<UserAgent>lambdaQuery()
                    .eq(UserAgent::getUserId, userId)
                    .eq(UserAgent::getAgentId, agentId));
            if (deleted > 0) {
                agentMapper.update(null, Wrappers.<Agent>lambdaUpdate()
                        .eq(Agent::getId, agentId)
                        .setSql("sold = IF(sold > 0, sold - 1, 0)"));
            }
        }
        // 安装量变化，删除详情缓存
        stringRedisTemplate.delete(RedisConstants.CACHE_AGENT_KEY + agentId);
        return Result.ok();
    }

    @Override
    public Result isInstalled(Long agentId) {
        Long userId = UserHolder.getUserId();
        long count = userAgentMapper.selectCount(Wrappers.<UserAgent>lambdaQuery()
                .eq(UserAgent::getUserId, userId)
                .eq(UserAgent::getAgentId, agentId));
        return Result.ok(count > 0);
    }

    @Override
    public Result myAgents() {
        Long userId = UserHolder.getUserId();
        List<UserAgent> installs = userAgentMapper.selectList(Wrappers.<UserAgent>lambdaQuery()
                .eq(UserAgent::getUserId, userId)
                .orderByDesc(UserAgent::getCreateTime));
        if (installs.isEmpty()) {
            return Result.ok(new ArrayList<>());
        }
        List<Long> ids = installs.stream().map(UserAgent::getAgentId).collect(Collectors.toList());
        Map<Long, Agent> agentMap = agentMapper.selectBatchIds(ids).stream()
                .collect(Collectors.toMap(Agent::getId, Function.identity()));
        // 按安装时间倒序组装
        List<Agent> result = new ArrayList<>();
        for (UserAgent ua : installs) {
            Agent agent = agentMap.get(ua.getAgentId());
            if (agent != null) {
                agent.setSystemPrompt(null);
                result.add(agent);
            }
        }
        return Result.ok(result);
    }

    private Agent getAgentFromDb(Long id) {
        return agentMapper.selectById(id);
    }
}
