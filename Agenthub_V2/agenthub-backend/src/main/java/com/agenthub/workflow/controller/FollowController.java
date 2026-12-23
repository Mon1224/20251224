package com.agenthub.workflow.controller;

import com.agenthub.common.result.Result;
import com.agenthub.workflow.service.FollowService;
import jakarta.annotation.Resource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

/**
 * 关注接口（对应原项目 /follow 路由）
 */
@RestController
@RequestMapping("/follow")
public class FollowController {

    @Resource
    private FollowService followService;

    /**
     * 关注 / 取关（true 关注，false 取关）
     */
    @PutMapping("/{id}/{isFollow}")
    public Result follow(@PathVariable("id") Long followUserId,
                         @PathVariable("isFollow") Boolean isFollow) {
        return followService.follow(followUserId, isFollow);
    }

    /**
     * 是否已关注
     */
    @GetMapping("/or/not/{id}")
    public Result isFollow(@PathVariable("id") Long followUserId) {
        return followService.isFollow(followUserId);
    }

    /**
     * 共同关注（Redis Set 交集）
     */
    @GetMapping("/common/{id}")
    public Result followCommon(@PathVariable("id") Long followUserId) {
        return followService.followCommon(followUserId);
    }

    /**
     * 我的关注 / 粉丝列表（type=following 或 fans）
     */
    @GetMapping("/of/me")
    public Result followOfMe(@RequestParam(value = "type", defaultValue = "following") String type,
                             @RequestParam(value = "current", defaultValue = "1") Integer current) {
        return followService.followOfMe(type, current);
    }
}
