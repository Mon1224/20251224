package com.agenthub.user.service;

import com.agenthub.common.result.Result;
import com.agenthub.user.dto.UserProfileDTO;

/**
 * 用户信息、额度钱包与用户中心服务
 */
public interface UserInfoService {

    /** 用户信息与额度钱包视图（对应原 /user/info/{id}） */
    Result queryById(Long userId);

    /** 修改昵称、头像、个人介绍 */
    Result updateProfile(UserProfileDTO dto);

    /** 用户简要信息（对应原 /user/{id}） */
    Result queryBrief(Long userId);

    /** 查询可用额度与冻结额度 */
    Result wallet();

    /** 分页查询额度流水，支持 type 筛选 */
    Result ledger(Integer current, Integer type);

    /** 用户中心汇总：用户、钱包、今日签到、安装 Agent 数、本月签到天数 */
    Result overview();
}
