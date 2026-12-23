package com.agenthub.user.service.impl;

import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.config.SignProperties;
import com.agenthub.user.entity.QuotaLog;
import com.agenthub.user.entity.Sign;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.QuotaLogMapper;
import com.agenthub.user.mapper.SignMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import com.agenthub.user.service.SignService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import lombok.extern.slf4j.Slf4j;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.time.LocalDate;
import java.time.YearMonth;
import java.time.ZoneId;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * 签到领额度实现（方案 6.2）：
 * 签到记录、额度入账、额度流水同一 MySQL 事务；tb_sign 唯一索引防止同一天重复领取；
 * 连续签到统计沿用原项目 Redis BitMap 方案。
 */
@Slf4j
@Service
public class SignServiceImpl implements SignService {

    private static final ZoneId ZONE = ZoneId.of("Asia/Shanghai");
    private static final DateTimeFormatter MONTH_FORMAT = DateTimeFormatter.ofPattern("yyyyMM");

    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private SignMapper signMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private QuotaLogMapper quotaLogMapper;
    @Resource
    private RedisIdWorker redisIdWorker;
    @Resource
    private SignProperties signProperties;
    @Resource
    private PlatformTransactionManager transactionManager;

    @Override
    public Result sign() {
        Long userId = UserHolder.getUserId();
        LocalDate today = LocalDate.now(ZONE);
        int reward = signProperties.getRewardQuota();

        TransactionTemplate template = new TransactionTemplate(transactionManager);
        try {
            template.executeWithoutResult(status -> {
                Sign sign = new Sign();
                sign.setUserId(userId);
                sign.setYear(today.getYear());
                sign.setMonth(today.getMonthValue());
                sign.setDate(today);
                sign.setReward(reward);
                signMapper.insert(sign);

                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .setSql("credits = credits + " + reward));

                QuotaLog quotaLog = new QuotaLog();
                quotaLog.setId(redisIdWorker.nextId("quota"));
                quotaLog.setUserId(userId);
                quotaLog.setType(1);
                quotaLog.setDelta((long) reward);
                quotaLog.setInfo("每日签到 " + today);
                quotaLogMapper.insert(quotaLog);
            });
        } catch (DuplicateKeyException e) {
            // 唯一索引冲突：今日已签到
            throw new BizException("今日已签到");
        }

        // BitMap 标记（用于连续签到统计；数据库签到记录为权威数据）
        String key = RedisConstants.SIGN_BITMAP_KEY + userId + ":" + today.format(MONTH_FORMAT);
        stringRedisTemplate.opsForValue().setBit(key, today.getDayOfMonth() - 1, true);

        UserInfo info = userInfoMapper.selectById(userId);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("reward", reward);
        result.put("credits", info == null ? null : info.getCredits());
        result.put("signedDate", today.toString());
        return Result.ok(result);
    }

    @Override
    public Result signCount() {
        Long userId = UserHolder.getUserId();
        LocalDate today = LocalDate.now(ZONE);
        String key = RedisConstants.SIGN_BITMAP_KEY + userId + ":" + today.format(MONTH_FORMAT);
        int count = 0;
        for (int i = today.getDayOfMonth(); i > 0; i--) {
            Boolean bit = stringRedisTemplate.opsForValue().getBit(key, i - 1);
            if (!Boolean.TRUE.equals(bit)) {
                break;
            }
            count++;
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("continuousDays", count);
        result.put("month", today.format(MONTH_FORMAT));
        return Result.ok(result);
    }

    @Override
    public Result calendar(String month) {
        Long userId = UserHolder.getUserId();
        YearMonth ym;
        try {
            ym = (month == null || month.isBlank())
                    ? YearMonth.now(ZONE)
                    : YearMonth.parse(month, DateTimeFormatter.ofPattern("yyyy-MM"));
        } catch (Exception e) {
            throw new BizException("月份格式错误，应为 yyyy-MM");
        }
        LocalDate firstDay = ym.atDay(1);
        LocalDate lastDay = ym.atEndOfMonth();

        List<Sign> signs = signMapper.selectList(Wrappers.<Sign>lambdaQuery()
                .eq(Sign::getUserId, userId)
                .ge(Sign::getDate, firstDay)
                .le(Sign::getDate, lastDay)
                .orderByAsc(Sign::getDate));

        List<Map<String, Object>> days = new ArrayList<>();
        long totalReward = 0;
        for (Sign s : signs) {
            Map<String, Object> day = new LinkedHashMap<>();
            day.put("date", s.getDate().toString());
            day.put("reward", s.getReward());
            days.add(day);
            totalReward += s.getReward() == null ? 0 : s.getReward();
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("month", ym.format(DateTimeFormatter.ofPattern("yyyy-MM")));
        result.put("days", days);
        result.put("totalDays", signs.size());
        result.put("totalReward", totalReward);
        return Result.ok(result);
    }
}
