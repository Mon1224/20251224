package com.agenthub.common.constant;

import cn.hutool.core.util.StrUtil;

/**
 * 系统常量：正则与通用默认值（沿用原黑马点评项目的风格）
 */
public class SystemConstants {

    /** 手机号正则 */
    public static final String PHONE_REGEX = "^1([38][0-9]|5[56789]|7[235678]|8[0-9])[0-9]{8}$";

    /** 默认分页大小 */
    public static final int DEFAULT_PAGE_SIZE = 10;
    /** 最大分页大小 */
    public static final int MAX_PAGE_SIZE = 10;

    /** 用户默认昵称前缀 */
    public static final String USER_NICK_NAME_PREFIX = "user_";

    /** 用户角色 */
    public static final String ROLE_USER = "USER";
    public static final String ROLE_ADMIN = "ADMIN";

    /** 用户状态 */
    public static final int STATUS_NORMAL = 1;
    public static final int STATUS_DISABLED = 0;

    /** 套餐状态：1 上架，2 下架，3 过期 */
    public static final int PACKAGE_STATUS_ON = 1;
    /** 套餐类型：0 普通套餐，1 秒杀套餐 */
    public static final int PACKAGE_TYPE_NORMAL = 0;
    public static final int PACKAGE_TYPE_SECKILL = 1;

    /** 订单状态：1 未支付，2 已支付，3 已关闭 */
    public static final int ORDER_STATUS_UNPAID = 1;
    public static final int ORDER_STATUS_PAID = 2;
    public static final int ORDER_STATUS_CLOSED = 3;
    /** 支付方式：1 余额支付，2 支付宝，3 微信（V1 模拟支付使用支付宝通道） */
    public static final int PAY_TYPE_MOCK = 2;

    /** AI 任务状态：1 排队中，2 执行中，3 成功，4 失败，5 已取消 */
    public static final int AGENT_TASK_QUEUED = 1;
    public static final int AGENT_TASK_RUNNING = 2;
    public static final int AGENT_TASK_SUCCEEDED = 3;
    public static final int AGENT_TASK_FAILED = 4;
    public static final int AGENT_TASK_CANCELLED = 5;

    /** 文档状态：1 已上传，2 解析中，3 可用，4 失败 */
    public static final int DOCUMENT_UPLOADED = 1;
    public static final int DOCUMENT_PROCESSING = 2;
    public static final int DOCUMENT_READY = 3;
    public static final int DOCUMENT_FAILED = 4;

    private SystemConstants() {
    }

    public static boolean isPhoneValid(String phone) {
        return StrUtil.isNotBlank(phone) && phone.matches(PHONE_REGEX);
    }
}
