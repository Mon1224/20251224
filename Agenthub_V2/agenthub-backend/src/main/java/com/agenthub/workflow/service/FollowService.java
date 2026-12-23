package com.agenthub.workflow.service;

import com.agenthub.common.result.Result;

/**
 * 关注服务：关注/取关、共同关注、关注与粉丝列表
 */
public interface FollowService {

    /** 关注 / 取关（维护 Redis 关注集合与 fans/followee 冗余计数） */
    Result follow(Long followUserId, Boolean isFollow);

    /** 是否已关注 */
    Result isFollow(Long followUserId);

    /** 共同关注（Redis Set 交集） */
    Result followCommon(Long followUserId);

    /** 我的关注或粉丝列表（type=following/fans） */
    Result followOfMe(String type, Integer current);
}
