package com.agenthub.user.service.impl;

import cn.hutool.core.bean.BeanUtil;
import cn.hutool.core.util.StrUtil;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.dto.UserDTO;
import com.agenthub.common.result.Result;
import com.agenthub.market.entity.UserAgent;
import com.agenthub.market.mapper.UserAgentMapper;
import com.agenthub.user.dto.UserProfileDTO;
import com.agenthub.user.entity.QuotaLog;
import com.agenthub.user.entity.Sign;
import com.agenthub.user.entity.User;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.QuotaLogMapper;
import com.agenthub.user.mapper.SignMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.user.service.UserInfoService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import jakarta.annotation.Resource;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

import java.time.LocalDate;
import java.time.YearMonth;
import java.time.ZoneId;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * 用户信息与额度钱包实现（阶段 1：签到奖励、钱包、额度流水、用户中心汇总）
 */
@Service
public class UserInfoServiceImpl implements UserInfoService {

    private static final ZoneId ZONE = ZoneId.of("Asia/Shanghai");

    @Resource
    private UserMapper userMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private QuotaLogMapper quotaLogMapper;
    @Resource
    private SignMapper signMapper;
    @Resource
    private UserAgentMapper userAgentMapper;
    @Resource
    private PlatformTransactionManager transactionManager;

    @Override
    public Result queryById(Long userId) {
        UserInfo info = userInfoMapper.selectById(userId);
        if (info == null) {
            return Result.ok();
        }
        // 对外不暴露时间字段
        info.setCreateTime(null);
        info.setUpdateTime(null);
        return Result.ok(info);
    }

    @Override
    public Result updateProfile(UserProfileDTO dto) {
        Long userId = UserHolder.getUserId();
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        template.executeWithoutResult(status -> {
            boolean updateUser = StrUtil.isNotBlank(dto.getNickName()) || StrUtil.isNotBlank(dto.getIcon());
            if (updateUser) {
                userMapper.update(null, Wrappers.<User>lambdaUpdate()
                        .eq(User::getId, userId)
                        .set(StrUtil.isNotBlank(dto.getNickName()), User::getNickName, dto.getNickName())
                        .set(StrUtil.isNotBlank(dto.getIcon()), User::getIcon, dto.getIcon()));
            }
            if (StrUtil.isNotBlank(dto.getIntroduce())) {
                userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                        .eq(UserInfo::getUserId, userId)
                        .set(UserInfo::getIntroduce, dto.getIntroduce()));
            }
        });
        return Result.ok();
    }

    @Override
    public Result queryBrief(Long userId) {
        User user = userMapper.selectById(userId);
        if (user == null) {
            return Result.ok();
        }
        return Result.ok(BeanUtil.copyProperties(user, UserDTO.class));
    }

    @Override
    public Result wallet() {
        Long userId = UserHolder.getUserId();
        UserInfo info = userInfoMapper.selectById(userId);
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("credits", info == null ? 0 : info.getCredits());
        result.put("frozenQuota", info == null ? 0 : info.getFrozenQuota());
        return Result.ok(result);
    }

    @Override
    public Result ledger(Integer current, Integer type) {
        Long userId = UserHolder.getUserId();
        Page<QuotaLog> page = new Page<>(
                current == null ? 1 : current, SystemConstants.MAX_PAGE_SIZE);
        quotaLogMapper.selectPage(page, Wrappers.<QuotaLog>lambdaQuery()
                .eq(QuotaLog::getUserId, userId)
                .eq(type != null, QuotaLog::getType, type)
                .orderByDesc(QuotaLog::getCreateTime));
        return Result.ok(page);
    }

    @Override
    public Result overview() {
        Long userId = UserHolder.getUserId();
        User user = userMapper.selectById(userId);
        UserInfo info = userInfoMapper.selectById(userId);
        LocalDate today = LocalDate.now(ZONE);
        YearMonth ym = YearMonth.now(ZONE);

        long signedToday = signMapper.selectCount(Wrappers.<Sign>lambdaQuery()
                .eq(Sign::getUserId, userId)
                .eq(Sign::getDate, today));
        long signDaysThisMonth = signMapper.selectCount(Wrappers.<Sign>lambdaQuery()
                .eq(Sign::getUserId, userId)
                .ge(Sign::getDate, ym.atDay(1))
                .le(Sign::getDate, today));
        long installedAgentCount = userAgentMapper.selectCount(Wrappers.<UserAgent>lambdaQuery()
                .eq(UserAgent::getUserId, userId));

        Map<String, Object> result = new LinkedHashMap<>();
        if (user != null) {
            Map<String, Object> u = new LinkedHashMap<>();
            u.put("id", user.getId());
            u.put("nickName", user.getNickName());
            u.put("icon", user.getIcon());
            u.put("role", user.getRole());
            result.put("user", u);
        }
        Map<String, Object> wallet = new LinkedHashMap<>();
        wallet.put("credits", info == null ? 0 : info.getCredits());
        wallet.put("frozenQuota", info == null ? 0 : info.getFrozenQuota());
        result.put("wallet", wallet);
        result.put("signedToday", signedToday > 0);
        result.put("signDaysThisMonth", signDaysThisMonth);
        result.put("installedAgentCount", installedAgentCount);
        return Result.ok(result);
    }
}
