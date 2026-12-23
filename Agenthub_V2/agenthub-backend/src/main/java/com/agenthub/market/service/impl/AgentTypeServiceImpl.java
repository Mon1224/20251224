package com.agenthub.market.service.impl;

import cn.hutool.json.JSONUtil;
import com.agenthub.common.cache.LocalCache;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.result.Result;
import com.agenthub.market.entity.AgentType;
import com.agenthub.market.mapper.AgentTypeMapper;
import com.agenthub.market.service.AgentTypeService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;

import java.util.List;
import java.util.concurrent.TimeUnit;

/**
 * Agent 分类实现：沿用原项目 shop-type 的 Redis 缓存方案
 */
@Service
public class AgentTypeServiceImpl implements AgentTypeService {

    @Resource
    private AgentTypeMapper agentTypeMapper;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private LocalCache localCache;

    @Override
    public Result list() {
        String key = RedisConstants.CACHE_AGENT_TYPE_LIST_KEY;
        Object local = localCache.get(key);
        if (local instanceof List<?> cached) {
            return Result.ok(cached);
        }
        String json = stringRedisTemplate.opsForValue().get(key);
        if (json != null && !json.isBlank()) {
            List<AgentType> list = JSONUtil.toList(json, AgentType.class);
            localCache.put(key, list);
            return Result.ok(list);
        }
        List<AgentType> list = agentTypeMapper.selectList(
                Wrappers.<AgentType>lambdaQuery().orderByAsc(AgentType::getSort));
        stringRedisTemplate.opsForValue().set(key, JSONUtil.toJsonStr(list),
                RedisConstants.CACHE_AGENT_TYPE_LIST_TTL, TimeUnit.MINUTES);
        localCache.put(key, list);
        return Result.ok(list);
    }
}
