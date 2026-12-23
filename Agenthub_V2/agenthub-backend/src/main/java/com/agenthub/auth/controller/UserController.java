package com.agenthub.auth.controller;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.auth.service.UserService;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.result.Result;
import com.agenthub.user.dto.UserProfileDTO;
import com.agenthub.user.service.SignService;
import com.agenthub.user.service.UserInfoService;
import jakarta.annotation.Resource;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.validation.Valid;
import lombok.extern.slf4j.Slf4j;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 用户接口（沿用原黑马点评项目 /user/** 路由）：
 * 认证、资料、额度钱包、每日签到与签到日历
 */
@Slf4j
@RestController
@RequestMapping("/user")
public class UserController {

    @Resource
    private UserService userService;
    @Resource
    private UserInfoService userInfoService;
    @Resource
    private SignService signService;

    /**
     * 发送短信验证码（阶段 0 Mock：验证码写入 Redis 并输出日志）
     */
    @PostMapping("code")
    public Result sendCode(@RequestParam("phone") String phone) {
        return userService.sendCode(phone);
    }

    /**
     * 登录：手机号 + 验证码；新手机号自动注册并初始化额度钱包
     */
    @PostMapping("/login")
    public Result login(@Valid @RequestBody LoginFormDTO loginForm) {
        return userService.login(loginForm);
    }

    /**
     * 退出登录：删除 Redis 会话
     */
    @PostMapping("/logout")
    public Result logout(HttpServletRequest request) {
        return userService.logout(request);
    }

    /**
     * 当前登录用户
     */
    @GetMapping("/me")
    public Result me() {
        return Result.ok(UserHolder.getUser());
    }

    /**
     * 修改昵称、头像、个人介绍
     */
    @PutMapping("/info")
    public Result updateProfile(@RequestBody UserProfileDTO dto) {
        return userInfoService.updateProfile(dto);
    }

    /**
     * 用户信息与额度钱包视图（原 /user/info/{id}）
     */
    @GetMapping("/info/{id}")
    public Result info(@PathVariable("id") Long userId) {
        return userInfoService.queryById(userId);
    }

    /**
     * 用户简要信息（原 /user/{id}）
     */
    @GetMapping("/{id}")
    public Result queryUserById(@PathVariable("id") Long userId) {
        return userInfoService.queryBrief(userId);
    }

    /**
     * 每日签到领取额定额度
     */
    @PostMapping("/sign")
    public Result sign() {
        return signService.sign();
    }

    /**
     * 当月连续签到次数（Redis BitMap）
     */
    @GetMapping("/sign/count")
    public Result signCount() {
        return signService.signCount();
    }

    /**
     * 指定月份签到日历与奖励记录
     */
    @GetMapping("/sign/calendar")
    public Result signCalendar(@RequestParam(value = "month", required = false) String month) {
        return signService.calendar(month);
    }

    /**
     * 查询可用额度与冻结额度
     */
    @GetMapping("/wallet")
    public Result wallet() {
        return userInfoService.wallet();
    }

    /**
     * 分页查询额度流水
     */
    @GetMapping("/wallet/log")
    public Result walletLog(@RequestParam(value = "current", defaultValue = "1") Integer current,
                            @RequestParam(value = "type", required = false) Integer type) {
        return userInfoService.ledger(current, type);
    }

    /**
     * 用户中心汇总
     */
    @GetMapping("/overview")
    public Result overview() {
        return userInfoService.overview();
    }
}
