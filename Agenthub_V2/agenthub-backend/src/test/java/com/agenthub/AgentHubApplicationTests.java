package com.agenthub;

import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;

/**
 * 上下文加载测试：验证 MySQL、Redis、MyBatis-Plus、拦截器装配完整可启动。
 * 运行前提：本地 MySQL（agenthub 库已初始化）与 Redis 已就绪。
 */
@SpringBootTest
class AgentHubApplicationTests {

    @Test
    void contextLoads() {
    }
}
