package com.agenthub.common.constant;

/**
 * Redis Key 前缀与有效期常量（对应方案 7.1 的 Key 规范）
 */
public class RedisConstants {

    /** 短信验证码 key 前缀，完整 key: login:code:{phone} */
    public static final String LOGIN_CODE_KEY = "login:code:";
    /** 短信验证码有效期：2 分钟 */
    public static final Long LOGIN_CODE_TTL = 2L;
    /** 登录会话 token key 前缀，完整 key: login:token:{token} */
    public static final String LOGIN_USER_KEY = "login:token:";
    /** 登录会话有效期：30 分钟（每次请求刷新） */
    public static final Long LOGIN_USER_TTL = 30L;
    /** 登录 token 响应给前端使用的请求头名称 */
    public static final String AUTH_TOKEN_HEADER = "authorization";

    /** 签到 BitMap key 前缀，完整 key: sign:uid:{userId}:{yyyyMM} */
    public static final String SIGN_BITMAP_KEY = "sign:uid:";

    /** Agent 分类列表缓存 key */
    public static final String CACHE_AGENT_TYPE_LIST_KEY = "cache:agent-type:list";
    /** Agent 分类列表缓存有效期：30 分钟 */
    public static final Long CACHE_AGENT_TYPE_LIST_TTL = 30L;

    /** Agent 详情缓存 key 前缀，完整 key: cache:agent:{id} */
    public static final String CACHE_AGENT_KEY = "cache:agent:";
    /** Agent 详情缓存有效期：30 分钟（逻辑过期） */
    public static final Long CACHE_AGENT_TTL = 30L;
    /** Agent 详情互斥锁 key 前缀，完整 key: lock:agent:{id} */
    public static final String LOCK_AGENT_KEY = "lock:agent:";

    /** 秒杀活动库存 key 前缀，完整 key: seckill:stock:{packageId} */
    public static final String SECKILL_STOCK_KEY = "seckill:stock:";
    /** 秒杀用户限购计数 key 前缀（Hash），完整 key: seckill:user:{packageId}，field: userId */
    public static final String SECKILL_USER_KEY = "seckill:user:";

    /** 工作流点赞 ZSet key 前缀，完整 key: workflow:liked:{workflowId}，value=用户id，score=点赞时间戳 */
    public static final String WORKFLOW_LIKED_KEY = "workflow:liked:";
    /** 评论点赞 ZSet key 前缀，完整 key: comment:liked:{commentId}，value=用户id，score=点赞时间戳 */
    public static final String COMMENT_LIKED_KEY = "comment:liked:";
    /** 关注集合 Set key 前缀，完整 key: follow:user:{userId}，value=被关注者id */
    public static final String FOLLOW_KEY = "follow:user:";
    /** 关注 Feed 收件箱 ZSet key 前缀，完整 key: feed:{userId}，value=workflowId，score=发布时间戳 */
    public static final String FEED_KEY = "feed:";

    /** 用户禁用标记 key 前缀，完整 key: user:disabled:{userId}，管理后台禁用后会话立即失效 */
    public static final String USER_DISABLED_KEY = "user:disabled:";

    /** 验证码发送限流 key 前缀，完整 key: rate:login-code:{phone} */
    public static final String LOGIN_CODE_RATE_KEY = "rate:login-code:";

    private RedisConstants() {
    }
}
