package com.agenthub.commerce.service.impl;

import cn.hutool.core.bean.BeanUtil;
import com.agenthub.commerce.entity.Package;
import com.agenthub.commerce.entity.PackageOrder;
import com.agenthub.commerce.entity.SeckillPackage;
import com.agenthub.commerce.mapper.PackageMapper;
import com.agenthub.commerce.mapper.PackageOrderMapper;
import com.agenthub.commerce.mapper.SeckillPackageMapper;
import com.agenthub.commerce.seckill.SeckillOrderDispatcher;
import com.agenthub.commerce.seckill.SeckillOrderTask;
import com.agenthub.commerce.service.PackageOrderService;
import com.agenthub.commerce.vo.OrderVO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.config.OrderProperties;
import com.agenthub.user.entity.QuotaLog;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.QuotaLogMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import com.agenthub.notification.NotificationTypes;
import com.agenthub.notification.service.NotificationService;
import org.springframework.data.redis.core.script.DefaultRedisScript;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.time.LocalDateTime;
import java.util.List;

/**
 * 订单服务实现：
 * - 普通购买同步建单（方案 6.4 支付与关单）
 * - 限量抢购：Redis Lua 原子校验活动时间/库存/限购并预扣，阻塞队列异步建单（方案 6.3）
 * - 模拟支付：订单状态 CAS + 额度入账 + 流水同一事务；重复支付幂等
 * - 取消/超时关单：条件更新关闭，秒杀订单恢复 MySQL 库存与 Redis 限购资格
 * - 库存对账：以 MySQL 为准修复 Redis 缓存
 */
@Slf4j
@Service
public class PackageOrderServiceImpl implements PackageOrderService {

    @Resource
    private PackageMapper packageMapper;
    @Resource
    private PackageOrderMapper orderMapper;
    @Resource
    private SeckillPackageMapper seckillPackageMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private QuotaLogMapper quotaLogMapper;
    @Resource
    private RedisIdWorker redisIdWorker;
    @Resource
    private SeckillOrderDispatcher seckillOrderDispatcher;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private DefaultRedisScript<Long> seckillScript;
    @Resource
    private OrderProperties orderProperties;
    @Resource
    private NotificationService notificationService;
    @Resource
    private PlatformTransactionManager transactionManager;

    @Override
    public Result create(Long packageId) {
        Long userId = UserHolder.getUserId();
        Package pkg = packageMapper.selectById(packageId);
        if (pkg == null || pkg.getStatus() != SystemConstants.PACKAGE_STATUS_ON) {
            throw new BizException("套餐不存在或已下架");
        }
        if (pkg.getType() != null && pkg.getType() == SystemConstants.PACKAGE_TYPE_SECKILL) {
            throw new BizException("秒杀套餐请通过抢购通道购买");
        }
        PackageOrder order = new PackageOrder();
        order.setId(redisIdWorker.nextId("order"));
        order.setUserId(userId);
        order.setPackageId(packageId);
        order.setPrice(pkg.getPayValue());
        order.setQuota(pkg.getActualValue());
        order.setPayType(SystemConstants.PAY_TYPE_MOCK);
        order.setStatus(SystemConstants.ORDER_STATUS_UNPAID);
        orderMapper.insert(order);
        return Result.ok(order.getId());
    }

    @Override
    public Result seckill(Long packageId) {
        Long userId = UserHolder.getUserId();
        Package pkg = packageMapper.selectById(packageId);
        if (pkg == null
                || pkg.getType() == null
                || pkg.getType() != SystemConstants.PACKAGE_TYPE_SECKILL
                || pkg.getStatus() != SystemConstants.PACKAGE_STATUS_ON) {
            throw new BizException("该套餐不支持抢购");
        }
        SeckillPackage activity = seckillPackageMapper.selectById(packageId);
        if (activity == null) {
            throw new BizException("抢购活动不存在");
        }
        LocalDateTime now = LocalDateTime.now();
        if (now.isBefore(activity.getBeginTime())) {
            throw new BizException("抢购尚未开始");
        }
        if (now.isAfter(activity.getEndTime())) {
            throw new BizException("抢购已结束");
        }
        int limit = activity.getUserLimit() == null ? 1 : activity.getUserLimit();

        String stockKey = RedisConstants.SECKILL_STOCK_KEY + packageId;
        String userKey = RedisConstants.SECKILL_USER_KEY + packageId;
        // 懒加载：活动首次抢购时把 MySQL 库存写入 Redis（活动结束/取消/关单后会删除，下次重新加载）
        stringRedisTemplate.opsForValue().setIfAbsent(stockKey, String.valueOf(activity.getStock()));

        Long result = stringRedisTemplate.execute(seckillScript, List.of(stockKey, userKey),
                String.valueOf(userId), String.valueOf(limit));
        if (result == null) {
            throw new BizException("系统繁忙，请稍后重试");
        }
        if (result == 1L) {
            throw new BizException("库存不足");
        }
        if (result == 2L) {
            throw new BizException("每人限购 " + limit + " 份");
        }

        Long orderId = redisIdWorker.nextId("order");
        seckillOrderDispatcher.submit(new SeckillOrderTask(orderId, userId, packageId));
        return Result.ok(orderId);
    }

    @Override
    public Result pay(Long orderId) {
        Long userId = UserHolder.getUserId();
        PackageOrder order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            throw new BizException("订单不存在");
        }
        if (order.getStatus() == SystemConstants.ORDER_STATUS_PAID) {
            // 重复支付请求：幂等成功
            return Result.ok();
        }
        if (order.getStatus() != SystemConstants.ORDER_STATUS_UNPAID) {
            throw new BizException("订单已关闭，无法支付");
        }

        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.executeWithoutResult(status -> {
            // 订单状态 CAS：1 未支付 → 2 已支付
            int rows = orderMapper.update(null, Wrappers.<PackageOrder>lambdaUpdate()
                    .eq(PackageOrder::getId, orderId)
                    .eq(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_UNPAID)
                    .set(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_PAID)
                    .set(PackageOrder::getPayTime, LocalDateTime.now()));
            if (rows == 0) {
                throw new BizException("订单状态已变化，请刷新后重试");
            }
            userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                    .eq(UserInfo::getUserId, userId)
                    .setSql("credits = credits + " + order.getQuota()));
            QuotaLog quotaLog = new QuotaLog();
            quotaLog.setId(redisIdWorker.nextId("quota"));
            quotaLog.setUserId(userId);
            quotaLog.setType(2);
            quotaLog.setDelta(order.getQuota());
            quotaLog.setInfo("套餐订单 " + orderId);
            quotaLogMapper.insert(quotaLog);
        });
        notificationService.notify(userId, NotificationTypes.ORDER, "支付成功",
                "订单 " + orderId + " 已支付，" + order.getQuota() + " 额度已到账", orderId);
        return Result.ok();
    }

    @Override
    public Result cancel(Long orderId) {
        Long userId = UserHolder.getUserId();
        PackageOrder order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            throw new BizException("订单不存在");
        }
        int rows = orderMapper.update(null, Wrappers.<PackageOrder>lambdaUpdate()
                .eq(PackageOrder::getId, orderId)
                .eq(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_UNPAID)
                .set(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_CLOSED));
        if (rows == 0) {
            throw new BizException("订单状态不允许取消");
        }
        restoreSeckillStock(order);
        return Result.ok();
    }

    @Override
    public Result page(Integer current, Integer status) {
        Long userId = UserHolder.getUserId();
        Page<PackageOrder> page = new Page<>(current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        orderMapper.selectPage(page, Wrappers.<PackageOrder>lambdaQuery()
                .eq(PackageOrder::getUserId, userId)
                .eq(status != null, PackageOrder::getStatus, status)
                .orderByDesc(PackageOrder::getCreateTime));
        return Result.ok(page);
    }

    @Override
    public Result detail(Long orderId) {
        Long userId = UserHolder.getUserId();
        PackageOrder order = orderMapper.selectById(orderId);
        if (order == null || !order.getUserId().equals(userId)) {
            throw new BizException("订单不存在");
        }
        OrderVO vo = BeanUtil.copyProperties(order, OrderVO.class);
        Package pkg = packageMapper.selectById(order.getPackageId());
        if (pkg != null) {
            vo.setPackageTitle(pkg.getTitle());
        }
        return Result.ok(vo);
    }

    @Override
    public int closeExpiredOrders() {
        LocalDateTime deadline = LocalDateTime.now()
                .minusMinutes(orderProperties.getPayTimeoutMinutes());
        List<PackageOrder> expired = orderMapper.selectList(Wrappers.<PackageOrder>lambdaQuery()
                .eq(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_UNPAID)
                .lt(PackageOrder::getCreateTime, deadline)
                .last("LIMIT 200"));
        int closed = 0;
        for (PackageOrder order : expired) {
            int rows = orderMapper.update(null, Wrappers.<PackageOrder>lambdaUpdate()
                    .eq(PackageOrder::getId, order.getId())
                    .eq(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_UNPAID)
                    .set(PackageOrder::getStatus, SystemConstants.ORDER_STATUS_CLOSED));
            if (rows == 0) {
                continue;
            }
            closed++;
            restoreSeckillStock(order);
        }
        return closed;
    }

    @Override
    public int reconcileSeckillStock() {
        int fixed = 0;
        List<SeckillPackage> activities = seckillPackageMapper.selectList(null);
        for (SeckillPackage activity : activities) {
            String key = RedisConstants.SECKILL_STOCK_KEY + activity.getPackageId();
            String cached = stringRedisTemplate.opsForValue().get(key);
            if (cached == null) {
                continue;
            }
            try {
                if (Integer.parseInt(cached) != activity.getStock()) {
                    log.warn("秒杀库存不一致，packageId={} redis={} mysql={}，以 MySQL 为准修复",
                            activity.getPackageId(), cached, activity.getStock());
                    stringRedisTemplate.opsForValue().set(key, String.valueOf(activity.getStock()));
                    fixed++;
                }
            } catch (NumberFormatException e) {
                stringRedisTemplate.delete(key);
                fixed++;
            }
        }
        return fixed;
    }

    /**
     * 秒杀订单关闭/取消后恢复：MySQL 库存 +1、删除 Redis 库存缓存（下次从 MySQL 重新加载）、释放用户限购计数
     */
    private void restoreSeckillStock(PackageOrder order) {
        Package pkg = packageMapper.selectById(order.getPackageId());
        if (pkg == null || pkg.getType() == null
                || pkg.getType() != SystemConstants.PACKAGE_TYPE_SECKILL) {
            return;
        }
        seckillPackageMapper.update(null, Wrappers.<SeckillPackage>lambdaUpdate()
                .eq(SeckillPackage::getPackageId, order.getPackageId())
                .setSql("stock = stock + 1"));
        stringRedisTemplate.delete(RedisConstants.SECKILL_STOCK_KEY + order.getPackageId());
        String userKey = RedisConstants.SECKILL_USER_KEY + order.getPackageId();
        String field = String.valueOf(order.getUserId());
        Long bought = stringRedisTemplate.opsForHash().increment(userKey, field, -1);
        if (bought != null && bought <= 0) {
            stringRedisTemplate.opsForHash().delete(userKey, field);
        }
    }
}
