package com.agenthub.workflow.service;

import com.agenthub.common.result.Result;
import com.agenthub.workflow.entity.Workflow;

/**
 * 工作流社区服务：发布、浏览、点赞、收藏、关注 Feed 流
 */
public interface WorkflowService {

    /** 发布工作流并推送到粉丝 Feed 收件箱 */
    Result save(Workflow workflow);

    /** 编辑工作流（仅作者） */
    Result update(Workflow workflow);

    /** 删除工作流（仅作者，级联清理评论/收藏/点赞缓存） */
    Result delete(Long workflowId);

    /** 工作流详情（作者信息 + 当前用户点赞/收藏状态） */
    Result detail(Long workflowId);

    /** 热门工作流（按点赞数排序） */
    Result hot();

    /** 我发布的工作流 */
    Result ofMe(Integer current);

    /** 某用户主页的工作流 */
    Result ofUser(Long userId, Integer current);

    /** 关注作者的工作流 Feed 流（滚动分页） */
    Result ofFollow(Long maxTime, Integer offset);

    /** 点赞 / 取消点赞（Redis ZSet 判重 + liked 冗余计数） */
    Result like(Long workflowId);

    /** 最早点赞的用户列表（最多 5 个） */
    Result likes(Long workflowId);

    /** 收藏 / 取消收藏（tb_collect + collect 冗余计数） */
    Result collect(Long workflowId);

    /** 我的收藏列表 */
    Result collectOfMe(Integer current);
}
