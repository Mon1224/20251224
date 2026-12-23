package com.agenthub.admin.service;

import com.agenthub.admin.dto.AdminQuotaAdjustDTO;
import com.agenthub.admin.dto.SeckillPackageCreateDTO;
import com.agenthub.common.result.Result;
import com.agenthub.market.entity.Agent;
import com.agenthub.commerce.entity.Package;

/**
 * 管理后台服务（A. 管理后台 / B. 计费与运营）
 */
public interface AdminService {

    /** 运营看板：用户、销售、平台成本与预算 */
    Result dashboard();

    /** Agent 列表（含下架） */
    Result listAgents(Integer current, String keyword);

    /** 新增 Agent */
    Result createAgent(Agent agent);

    /** 更新 Agent 配置 */
    Result updateAgent(Agent agent);

    /** 上下架 Agent（1 上架 / 0 下架） */
    Result updateAgentStatus(Long agentId, Integer status);

    /** 套餐列表（含秒杀活动信息） */
    Result listPackages(Integer current);

    /** 新增普通套餐 */
    Result createPackage(Package pkg);

    /** 新增秒杀套餐（套餐 + 限时活动） */
    Result createSeckillPackage(SeckillPackageCreateDTO dto);

    /** 上下架套餐（1 上架 / 2 下架） */
    Result updatePackageStatus(Long packageId, Integer status);

    /** 用户列表（含钱包额度） */
    Result listUsers(Integer current, String keyword);

    /** 禁用 / 启用用户（禁用后会话立即失效） */
    Result updateUserStatus(Long userId, Integer status);

    /** 管理员调整用户额度（写额度流水 type=5） */
    Result adjustQuota(Long userId, AdminQuotaAdjustDTO dto);

    /** 订单列表 */
    Result listOrders(Integer current, Integer status);

    /** 当前模型计费配置 */
    Result pricing();

    /** 手动触发关闭超时订单 */
    Result closeExpiredOrders();

    /** 手动触发秒杀库存对账 */
    Result reconcileStock();

    /** 当前异步消息通道 */
    Result channel();
}
