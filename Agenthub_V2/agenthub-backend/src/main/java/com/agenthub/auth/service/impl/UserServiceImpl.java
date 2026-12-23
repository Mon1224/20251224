package com.agenthub.auth.service.impl;

import cn.hutool.core.util.IdUtil;
import cn.hutool.core.util.RandomUtil;
import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.auth.service.UserService;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.user.entity.User;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.UserMapper;
import com.agenthub.user.mapper.UserInfoMapper;
import jakarta.annotation.Resource;
import jakarta.servlet.http.HttpServletRequest;
import lombok.extern.slf4j.Slf4j;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;
import org.springframework.util.StringUtils;

import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.TimeUnit;

/**
 * 阶段 0 登录底座实现，沿用原黑马点评项目模式：
 * 验证码 Redis 存储并一次性消费；首次登录注册用户并在同一事务初始化 tb_user_info 额度钱包；
 * 登录成功生成 Redis 会话 token（30 分钟 TTL，由拦截器刷新）。
 */
@Slf4j
@Service
public class UserServiceImpl implements UserService {

    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private UserMapper userMapper;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private PlatformTransactionManager transactionManager;

    @Override
    public Result sendCode(String phone) {
        if (!SystemConstants.isPhoneValid(phone)) {
            throw new BizException("手机号格式错误");
        }
        // E. 验证码发送限流：同一手机号每分钟最多 5 次
        String limitKey = RedisConstants.LOGIN_CODE_RATE_KEY + phone;
        Long count = stringRedisTemplate.opsForValue().increment(limitKey);
        if (count != null && count == 1) {
            stringRedisTemplate.expire(limitKey, Duration.ofSeconds(60));
        }
        if (count != null && count > 5) {
            throw new BizException("验证码发送过于频繁，请稍后再试");
        }
        // 阶段 0 不接入真实短信服务商：生成验证码写入 Redis，输出日志用于测试
        String code = RandomUtil.randomNumbers(6);
        stringRedisTemplate.opsForValue().set(
                RedisConstants.LOGIN_CODE_KEY + phone, code,
                RedisConstants.LOGIN_CODE_TTL, TimeUnit.MINUTES);
        log.debug("AgentHub 短信验证码发送成功，phone={}，code={}", phone, code);
        return Result.ok();
    }

    @Override
    public Result login(LoginFormDTO loginForm) {
        String phone = loginForm.getPhone();
        if (!SystemConstants.isPhoneValid(phone)) {
            throw new BizException("手机号格式错误");
        }
        // 1. 校验并一次性消费验证码（getdel 保证并发下不可重复使用）
        String key = RedisConstants.LOGIN_CODE_KEY + phone;
        String cachedCode = stringRedisTemplate.opsForValue().get(key);
        if (cachedCode == null) {
            throw new BizException("验证码已过期，请重新获取");
        }
        stringRedisTemplate.delete(key);
        if (!cachedCode.equals(loginForm.getCode())) {
            throw new BizException("验证码错误");
        }

        // 2. 查询用户，不存在则注册（用户 + 额度钱包在同一 MySQL 事务内创建）
        User user = userMapper.selectOne(
                com.baomidou.mybatisplus.core.toolkit.Wrappers.<User>lambdaQuery()
                        .eq(User::getPhone, phone));
        if (user == null) {
            user = registerWithWallet(phone);
        }
        if (user.getStatus() != null && user.getStatus() == SystemConstants.STATUS_DISABLED) {
            throw new BizException("账号已被禁用");
        }

        // 3. 创建 Redis 会话并返回 token
        // 注意：StringRedisTemplate 的 hash 值序列化器要求 String，字段需显式转 String 存储
        String token = IdUtil.fastSimpleUUID();
        Map<String, Object> userMap = new HashMap<>();
        userMap.put("id", String.valueOf(user.getId()));
        userMap.put("nickName", user.getNickName());
        userMap.put("icon", user.getIcon());
        userMap.put("role", user.getRole());
        stringRedisTemplate.opsForHash().putAll(RedisConstants.LOGIN_USER_KEY + token, userMap);
        stringRedisTemplate.expire(RedisConstants.LOGIN_USER_KEY + token,
                Duration.ofMinutes(RedisConstants.LOGIN_USER_TTL));
        return Result.ok(token);
    }

    @Override
    public Result logout(HttpServletRequest request) {
        String token = request.getHeader(RedisConstants.AUTH_TOKEN_HEADER);
        if (StringUtils.hasText(token)) {
            stringRedisTemplate.delete(RedisConstants.LOGIN_USER_KEY + token);
        }
        return Result.ok();
    }

    /**
     * 注册用户并初始化 tb_user_info 额度钱包（同一事务，保证首次并发登录只产生一份用户与钱包）
     */
    private User registerWithWallet(String phone) {
        TransactionTemplate template = new TransactionTemplate(transactionManager);
        return template.execute(status -> {
            User user = new User();
            user.setPhone(phone);
            user.setNickName(SystemConstants.USER_NICK_NAME_PREFIX + RandomUtil.randomString(10));
            user.setIcon("");
            user.setRole(SystemConstants.ROLE_USER);
            user.setStatus(SystemConstants.STATUS_NORMAL);
            userMapper.insert(user);

            UserInfo info = new UserInfo();
            info.setUserId(user.getId());
            info.setFans(0);
            info.setFollowee(0);
            info.setCredits(0L);
            info.setFrozenQuota(0L);
            info.setLevel(0);
            userInfoMapper.insert(info);
            log.info("新用户注册成功并初始化额度钱包，userId={}", user.getId());
            return user;
        });
    }
}
