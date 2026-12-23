package com.agenthub.ai.tool;

import com.agenthub.commerce.entity.PackageOrder;
import com.agenthub.commerce.mapper.PackageOrderMapper;
import com.agenthub.market.entity.Agent;
import com.agenthub.market.mapper.AgentMapper;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.UserInfoMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import org.springframework.ai.chat.model.ToolContext;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.stream.Collectors;

/**
 * 平台受控 Java Tools（方案 3.6）：
 * 模型只能通过本类白名单工具访问业务数据，不允许直接访问数据库；
 * 当前登录用户通过 ToolContext 显式传入，避免异步线程内 ThreadLocal 丢失。
 */
@Component
public class PlatformTools {

    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private PackageOrderMapper packageOrderMapper;
    @Resource
    private AgentMapper agentMapper;

    @Tool(description = "查询当前登录用户的 Token 额度余额（可用额度与冻结额度，单位为点）")
    public String queryQuota(ToolContext context) {
        Long userId = getUserId(context);
        if (userId == null) {
            return "无法获取当前用户信息";
        }
        UserInfo info = userInfoMapper.selectById(userId);
        long credits = info == null || info.getCredits() == null ? 0 : info.getCredits();
        long frozen = info == null || info.getFrozenQuota() == null ? 0 : info.getFrozenQuota();
        return String.format("当前用户可用额度 %d 点，冻结额度 %d 点。", credits, frozen);
    }

    @Tool(description = "查询当前登录用户最近的 Token 套餐订单（最多 5 条），包含订单号、到账额度、状态和下单时间")
    public String queryOrder(ToolContext context) {
        Long userId = getUserId(context);
        if (userId == null) {
            return "无法获取当前用户信息";
        }
        List<PackageOrder> orders = packageOrderMapper.selectList(Wrappers.<PackageOrder>lambdaQuery()
                .eq(PackageOrder::getUserId, userId)
                .orderByDesc(PackageOrder::getCreateTime)
                .last("LIMIT 5"));
        if (orders.isEmpty()) {
            return "当前用户没有订单记录。";
        }
        return orders.stream()
                .map(o -> String.format("订单号 %d，到账额度 %d 点，状态 %s，下单时间 %s",
                        o.getId(), o.getQuota(), statusText(o.getStatus()), o.getCreateTime()))
                .collect(Collectors.joining("；"));
    }

    @Tool(description = "按关键词搜索平台上的 Agent 应用，返回名称、简介与安装数量（最多 5 个）")
    public String searchAgent(@ToolParam(description = "搜索关键词，例如 周报、办公") String keyword) {
        List<Agent> agents = agentMapper.selectList(Wrappers.<Agent>lambdaQuery()
                .like(keyword != null && !keyword.isBlank(), Agent::getName, keyword)
                .orderByDesc(Agent::getSold)
                .last("LIMIT 5"));
        if (agents.isEmpty()) {
            return "没有找到匹配的 Agent。";
        }
        return agents.stream()
                .map(a -> String.format("%s（安装 %d 人）：%s", a.getName(),
                        a.getSold() == null ? 0 : a.getSold(), a.getIntroduce()))
                .collect(Collectors.joining("；"));
    }

    private Long getUserId(ToolContext context) {
        Object userId = context.getContext().get("userId");
        return userId instanceof Number n ? n.longValue() : null;
    }

    private String statusText(Integer status) {
        if (status == null) {
            return "未知";
        }
        return switch (status) {
            case 1 -> "未支付";
            case 2 -> "已支付";
            case 3 -> "已关闭";
            default -> "未知";
        };
    }
}
