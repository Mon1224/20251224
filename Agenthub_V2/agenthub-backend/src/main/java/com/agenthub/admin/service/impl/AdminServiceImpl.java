package com.agenthub.admin.service.impl;

import cn.hutool.core.util.StrUtil;
import com.agenthub.admin.dto.AdminQuotaAdjustDTO;
import com.agenthub.admin.dto.SeckillPackageCreateDTO;
import com.agenthub.admin.service.AdminService;
import com.agenthub.ai.entity.PlatformCost;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.mapper.PlatformCostMapper;
import com.agenthub.commerce.entity.Package;
import com.agenthub.commerce.entity.PackageOrder;
import com.agenthub.commerce.entity.SeckillPackage;
import com.agenthub.commerce.mapper.PackageMapper;
import com.agenthub.commerce.mapper.PackageOrderMapper;
import com.agenthub.commerce.mapper.SeckillPackageMapper;
import com.agenthub.commerce.seckill.SeckillOrderDispatcher;
import com.agenthub.commerce.service.PackageOrderService;
import com.agenthub.common.cache.LocalCache;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.config.PlatformProperties;
import com.agenthub.config.PricingProperties;
import com.agenthub.market.entity.Agent;
import com.agenthub.market.mapper.AgentMapper;
import com.agenthub.user.entity.QuotaLog;
import com.agenthub.user.entity.User;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.QuotaLogMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.workflow.mapper.WorkflowMapper;
import com.baomidou.mybatisplus.core.conditions.query.QueryWrapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.time.LocalDate;
import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * 管理后台实现：Agent/套餐/用户/订单管理、运营看板、计费配置、运维触发器。
 */
@Slf4j
@Service
public class AdminServiceImpl implements AdminService {

    @Resource
    private UserMapper userMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private AgentMapper agentMapper;
    @Resource
    private PackageMapper packageMapper;
    @Resource
    private SeckillPackageMapper seckillPackageMapper;
    @Resource
    private PackageOrderMapper orderMapper;
    @Resource
    private QuotaLogMapper quotaLogMapper;
    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private PlatformCostMapper platformCostMapper;
    @Resource
    private WorkflowMapper workflowMapper;
    @Resource
    private PackageOrderService packageOrderService;
    @Resource
    private SeckillOrderDispatcher seckillOrderDispatcher;
    @Resource
    private RedisIdWorker redisIdWorker;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private PricingProperties pricingProperties;
    @Resource
    private PlatformProperties platformProperties;
    @Resource
    private PlatformTransactionManager transactionManager;
    @Resource
    private LocalCache localCache;

    @Value("${agenthub.mq.enabled:false}")
    private boolean mqEnabled;

    @Override
    public Result dashboard() {
        Map<String, Object> data = new LinkedHashMap<>();
        data.put("users", userMapper.selectCount(null));
        data.put("agents", agentMapper.selectCount(Wrappers.<Agent>lambdaQuery().eq(Agent::getStatus, 1)));
        data.put("workflows", workflowMapper.selectCount(null));
        data.put("tasks", taskMapper.selectCount(null));

        // 销售：已支付订单数、GMV（元）、售出积分
        List<Map<String, Object>> salesRows = orderMapper.selectMaps(new QueryWrapper<PackageOrder>()
                .select("COUNT(*) AS paid_orders", "IFNULL(SUM(price),0) AS gmv_fen",
                        "IFNULL(SUM(quota),0) AS sold_quota")
                .eq("status", SystemConstants.ORDER_STATUS_PAID));
        Map<String, Object> salesRow = salesRows.isEmpty() ? Map.of() : salesRows.get(0);
        long paidOrders = number(salesRow.get("paid_orders"));
        long gmvFen = number(salesRow.get("gmv_fen"));
        long soldQuota = number(salesRow.get("sold_quota"));
        Map<String, Object> sales = new LinkedHashMap<>();
        sales.put("paidOrders", paidOrders);
        sales.put("gmvYuan", Math.round(gmvFen / 100.0 * 100) / 100.0);
        sales.put("soldQuota", soldQuota);
        data.put("sales", sales);

        // 平台模型成本与预算
        List<Map<String, Object>> costRows = platformCostMapper.selectMaps(new QueryWrapper<PlatformCost>()
                .select("IFNULL(SUM(cost_credits),0) AS cost_total",
                        "IFNULL(SUM(input_tokens),0) AS input_tokens",
                        "IFNULL(SUM(output_tokens),0) AS output_tokens"));
        Map<String, Object> costRow = costRows.isEmpty() ? Map.of() : costRows.get(0);
        long costTotal = number(costRow.get("cost_total"));
        long inputTokens = number(costRow.get("input_tokens"));
        long outputTokens = number(costRow.get("output_tokens"));

        LocalDateTime monthStart = LocalDate.now().withDayOfMonth(1).atStartOfDay();
        List<Map<String, Object>> monthCostRows = platformCostMapper.selectMaps(new QueryWrapper<PlatformCost>()
                .select("IFNULL(SUM(cost_credits),0) AS month_cost")
                .ge("create_time", monthStart));
        long monthCost = monthCostRows.isEmpty() ? 0L : number(monthCostRows.get(0).get("month_cost"));
        long budget = platformProperties.getMonthlyBudgetCredits();
        Map<String, Object> platform = new LinkedHashMap<>();
        platform.put("costTotal", costTotal);
        platform.put("costThisMonth", monthCost);
        platform.put("monthlyBudget", budget);
        platform.put("budgetUsagePercent", budget > 0
                ? Math.round(monthCost * 10000.0 / budget) / 100.0 : 0);
        platform.put("costRatePercent", soldQuota > 0
                ? Math.round(costTotal * 10000.0 / soldQuota) / 100.0 : 0);
        data.put("platform", platform);

        Map<String, Object> usage = new LinkedHashMap<>();
        usage.put("inputTokens", inputTokens);
        usage.put("outputTokens", outputTokens);
        data.put("usage", usage);
        data.put("channel", seckillOrderDispatcher.channel());
        data.put("mqEnabled", mqEnabled);
        return Result.ok(data);
    }

    @Override
    public Result listAgents(Integer current, String keyword) {
        Page<Agent> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        agentMapper.selectPage(page, Wrappers.<Agent>lambdaQuery()
                .like(StrUtil.isNotBlank(keyword), Agent::getName, keyword)
                .orderByDesc(Agent::getCreateTime));
        return Result.ok(page);
    }

    @Override
    public Result createAgent(Agent agent) {
        if (StrUtil.isBlank(agent.getName()) || agent.getTypeId() == null) {
            throw new BizException("Agent 名称与分类不能为空");
        }
        agent.setId(null);
        agent.setIsSystem(agent.getIsSystem() == null ? 0 : agent.getIsSystem());
        agent.setStatus(agent.getStatus() == null ? 1 : agent.getStatus());
        agent.setSold(0);
        agent.setScore(0);
        agent.setCreateTime(null);
        agent.setUpdateTime(null);
        agentMapper.insert(agent);
        return Result.ok(agent.getId());
    }

    @Override
    public Result updateAgent(Agent agent) {
        if (agent.getId() == null || agentMapper.selectById(agent.getId()) == null) {
            throw new BizException("Agent 不存在");
        }
        agent.setCreateTime(null);
        agent.setUpdateTime(null);
        agentMapper.updateById(agent);
        stringRedisTemplate.delete(RedisConstants.CACHE_AGENT_KEY + agent.getId());
        localCache.invalidate(RedisConstants.CACHE_AGENT_KEY + agent.getId());
        return Result.ok();
    }

    @Override
    public Result updateAgentStatus(Long agentId, Integer status) {
        if (status == null || (status != 0 && status != 1)) {
            throw new BizException("状态值非法");
        }
        int rows = agentMapper.update(null, Wrappers.<Agent>lambdaUpdate()
                .eq(Agent::getId, agentId)
                .set(Agent::getStatus, status));
        if (rows == 0) {
            throw new BizException("Agent 不存在");
        }
        stringRedisTemplate.delete(RedisConstants.CACHE_AGENT_KEY + agentId);
        localCache.invalidate(RedisConstants.CACHE_AGENT_KEY + agentId);
        return Result.ok();
    }

    @Override
    public Result listPackages(Integer current) {
        List<Package> packages = packageMapper.selectList(Wrappers.<Package>lambdaQuery()
                .orderByDesc(Package::getCreateTime));
        Map<Long, SeckillPackage> seckillMap = packages.isEmpty() ? Map.of()
                : seckillPackageMapper.selectBatchIds(packages.stream().map(Package::getId).toList())
                .stream().collect(Collectors.toMap(SeckillPackage::getPackageId, s -> s));
        List<Map<String, Object>> records = new ArrayList<>();
        for (Package pkg : packages) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", pkg.getId());
            item.put("title", pkg.getTitle());
            item.put("subTitle", pkg.getSubTitle());
            item.put("rules", pkg.getRules());
            item.put("payValue", pkg.getPayValue());
            item.put("actualValue", pkg.getActualValue());
            item.put("type", pkg.getType());
            item.put("status", pkg.getStatus());
            item.put("createTime", pkg.getCreateTime());
            SeckillPackage seckill = seckillMap.get(pkg.getId());
            if (seckill != null) {
                item.put("stock", seckill.getStock());
                item.put("userLimit", seckill.getUserLimit());
                item.put("beginTime", seckill.getBeginTime());
                item.put("endTime", seckill.getEndTime());
            }
            records.add(item);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", records.size());
        result.put("records", records);
        return Result.ok(result);
    }

    @Override
    public Result createPackage(Package pkg) {
        if (StrUtil.isBlank(pkg.getTitle()) || pkg.getPayValue() == null || pkg.getActualValue() == null) {
            throw new BizException("套餐标题、售价与到账额度不能为空");
        }
        pkg.setId(null);
        pkg.setType(0);
        pkg.setStatus(1);
        pkg.setCreateTime(null);
        pkg.setUpdateTime(null);
        packageMapper.insert(pkg);
        return Result.ok(pkg.getId());
    }

    @Override
    public Result createSeckillPackage(SeckillPackageCreateDTO dto) {
        if (dto.getBeginTime().isAfter(dto.getEndTime())) {
            throw new BizException("活动开始时间不能晚于结束时间");
        }
        if (dto.getStock() == null || dto.getStock() <= 0) {
            throw new BizException("活动库存必须大于 0");
        }
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        Long packageId = template.execute(status -> {
            Package pkg = new Package();
            pkg.setTitle(dto.getTitle());
            pkg.setSubTitle(dto.getSubTitle());
            pkg.setRules(dto.getRules());
            pkg.setPayValue(dto.getPayValue());
            pkg.setActualValue(dto.getActualValue());
            pkg.setType(SystemConstants.PACKAGE_TYPE_SECKILL);
            pkg.setStatus(SystemConstants.PACKAGE_STATUS_ON);
            packageMapper.insert(pkg);

            SeckillPackage seckill = new SeckillPackage();
            seckill.setPackageId(pkg.getId());
            seckill.setStock(dto.getStock());
            seckill.setUserLimit(dto.getUserLimit() == null ? 1 : dto.getUserLimit());
            seckill.setBeginTime(dto.getBeginTime());
            seckill.setEndTime(dto.getEndTime());
            seckillPackageMapper.insert(seckill);
            return pkg.getId();
        });
        stringRedisTemplate.delete(RedisConstants.SECKILL_STOCK_KEY + packageId);
        return Result.ok(packageId);
    }

    @Override
    public Result updatePackageStatus(Long packageId, Integer status) {
        Package pkg = packageMapper.selectById(packageId);
        if (pkg == null) {
            throw new BizException("套餐不存在");
        }
        packageMapper.update(null, Wrappers.<Package>lambdaUpdate()
                .eq(Package::getId, packageId)
                .set(Package::getStatus, status));
        if (pkg.getType() != null && pkg.getType() == SystemConstants.PACKAGE_TYPE_SECKILL) {
            stringRedisTemplate.delete(RedisConstants.SECKILL_STOCK_KEY + packageId);
        }
        return Result.ok();
    }

    @Override
    public Result listUsers(Integer current, String keyword) {
        Page<User> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        userMapper.selectPage(page, Wrappers.<User>lambdaQuery()
                .like(StrUtil.isNotBlank(keyword), User::getPhone, keyword)
                .orderByDesc(User::getCreateTime));
        List<Long> userIds = page.getRecords().stream().map(User::getId).toList();
        Map<Long, UserInfo> infoMap = userIds.isEmpty() ? Map.of()
                : userInfoMapper.selectBatchIds(userIds).stream()
                .collect(Collectors.toMap(UserInfo::getUserId, i -> i));
        List<Map<String, Object>> records = new ArrayList<>();
        for (User user : page.getRecords()) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", user.getId());
            item.put("phone", user.getPhone());
            item.put("nickName", user.getNickName());
            item.put("icon", user.getIcon());
            item.put("role", user.getRole());
            item.put("status", user.getStatus());
            item.put("createTime", user.getCreateTime());
            UserInfo info = infoMap.get(user.getId());
            item.put("credits", info == null ? 0 : info.getCredits());
            item.put("frozenQuota", info == null ? 0 : info.getFrozenQuota());
            records.add(item);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", records);
        return Result.ok(result);
    }

    @Override
    public Result updateUserStatus(Long userId, Integer status) {
        User user = userMapper.selectById(userId);
        if (user == null) {
            throw new BizException("用户不存在");
        }
        if (status == null || (status != 0 && status != 1)) {
            throw new BizException("状态值非法");
        }
        userMapper.update(null, Wrappers.<User>lambdaUpdate()
                .eq(User::getId, userId)
                .set(User::getStatus, status));
        if (status == 0) {
            // 禁用：会话立即失效（RefreshTokenInterceptor 校验）
            stringRedisTemplate.opsForValue().set(RedisConstants.USER_DISABLED_KEY + userId, "1");
        } else {
            stringRedisTemplate.delete(RedisConstants.USER_DISABLED_KEY + userId);
        }
        return Result.ok();
    }

    @Override
    public Result adjustQuota(Long userId, AdminQuotaAdjustDTO dto) {
        if (userInfoMapper.selectById(userId) == null) {
            throw new BizException("用户不存在");
        }
        long delta = dto.getDelta();
        if (delta == 0) {
            throw new BizException("调整额度不能为 0");
        }
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.executeWithoutResult(s -> {
            if (delta > 0) {
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .setSql("credits = credits + " + delta));
            } else {
                long deduct = -delta;
                int rows = userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .ge(UserInfo::getCredits, deduct)
                        .setSql("credits = credits - " + deduct));
                if (rows == 0) {
                    throw new BizException("用户可用额度不足，无法扣减");
                }
            }
            QuotaLog quotaLog = new QuotaLog();
            quotaLog.setId(redisIdWorker.nextId("quota"));
            quotaLog.setUserId(userId);
            quotaLog.setType(5);
            quotaLog.setDelta(delta);
            quotaLog.setInfo("管理员调整：" + (StrUtil.isBlank(dto.getReason()) ? "无" : dto.getReason()));
            quotaLogMapper.insert(quotaLog);
        });
        return Result.ok();
    }

    @Override
    public Result listOrders(Integer current, Integer status) {
        Page<PackageOrder> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        orderMapper.selectPage(page, Wrappers.<PackageOrder>lambdaQuery()
                .eq(status != null, PackageOrder::getStatus, status)
                .orderByDesc(PackageOrder::getCreateTime));
        List<Long> packageIds = page.getRecords().stream()
                .map(PackageOrder::getPackageId).distinct().toList();
        Map<Long, String> titleMap = packageIds.isEmpty() ? Map.of()
                : packageMapper.selectBatchIds(packageIds).stream()
                .collect(Collectors.toMap(Package::getId, Package::getTitle));
        List<Map<String, Object>> records = new ArrayList<>();
        for (PackageOrder order : page.getRecords()) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("id", order.getId());
            item.put("userId", order.getUserId());
            item.put("packageId", order.getPackageId());
            item.put("packageTitle", titleMap.get(order.getPackageId()));
            item.put("price", order.getPrice());
            item.put("quota", order.getQuota());
            item.put("payType", order.getPayType());
            item.put("status", order.getStatus());
            item.put("createTime", order.getCreateTime());
            item.put("payTime", order.getPayTime());
            records.add(item);
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("total", page.getTotal());
        result.put("records", records);
        return Result.ok(result);
    }

    @Override
    public Result pricing() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("models", pricingProperties.getModels());
        result.put("defaultPrice", pricingProperties.getDefaultPrice());
        return Result.ok(result);
    }

    @Override
    public Result closeExpiredOrders() {
        int closed = packageOrderService.closeExpiredOrders();
        return Result.ok(Map.of("closed", closed));
    }

    @Override
    public Result reconcileStock() {
        int fixed = packageOrderService.reconcileSeckillStock();
        return Result.ok(Map.of("fixed", fixed));
    }

    @Override
    public Result channel() {
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("channel", seckillOrderDispatcher.channel());
        result.put("mqEnabled", mqEnabled);
        return Result.ok(result);
    }

    private long number(Object value) {
        return value == null ? 0L : ((Number) value).longValue();
    }
}
