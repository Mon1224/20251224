package com.agenthub;

import com.agenthub.ai.entity.AgentTask;
import com.agenthub.ai.mapper.AgentTaskMapper;
import com.agenthub.ai.task.AgentTaskSupervisor;
import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.constant.SystemConstants;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.user.entity.UserInfo;
import com.agenthub.user.mapper.UserInfoMapper;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;

import java.time.LocalDateTime;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 消息与可靠性集成测试（C）：
 * 超时任务自动失败并释放冻结额度、重复监督幂等、冻结额度对账、消息通道观测。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class ReliabilityFlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private UserInfoMapper userInfoMapper;
    @Resource
    private AgentTaskMapper taskMapper;
    @Resource
    private AgentTaskSupervisor supervisor;
    @Resource
    private RedisIdWorker redisIdWorker;

    private String login() {
        return login("137" + String.format("%08d",
                java.util.concurrent.ThreadLocalRandom.current().nextInt(100000000)));
    }

    private String login(String phone) {
        restTemplate.postForObject("/user/code?phone=" + phone, null, Map.class);
        String code = stringRedisTemplate.opsForValue().get(RedisConstants.LOGIN_CODE_KEY + phone);
        assertNotNull(code);
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<?, ?> resp = restTemplate.postForObject("/user/login", new HttpEntity<>(form, headers), Map.class);
        assertEquals(Boolean.TRUE, resp.get("success"));
        return String.valueOf(resp.get("data"));
    }

    private HttpHeaders auth(String token) {
        HttpHeaders h = new HttpHeaders();
        h.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        return h;
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    @Test
    @Timeout(value = 120, unit = TimeUnit.SECONDS)
    void stuckTaskReleasedAndFrozenReconciled() {
        String token = login();
        Map<?, ?> me = (Map<?, ?>) get("/user/me", token).get("data");
        long userId = ((Number) me.get("id")).longValue();

        // 构造：用户原 1000 额度已冻结（credits=0, frozen=1000），存在一个执行中超时任务
        userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                .eq(UserInfo::getUserId, userId)
                .setSql("credits = 0, frozen_quota = 1000"));
        AgentTask task = new AgentTask();
        task.setId(redisIdWorker.nextId("task"));
        task.setSessionId(0L);
        task.setUserId(userId);
        task.setAgentId(1L);
        task.setModel("deepseek-v4.1-flash");
        task.setPrompt("卡住的任务");
        task.setStatus(SystemConstants.AGENT_TASK_RUNNING);
        task.setReservedQuota(1000L);
        task.setInputTokens(0);
        task.setOutputTokens(0);
        task.setQuotaCost(0L);
        task.setUpdateTime(LocalDateTime.now().minusMinutes(30));
        taskMapper.insert(task);

        // 监督任务：自动失败并释放冻结
        supervisor.superviseStuckTasks();
        AgentTask reloaded = taskMapper.selectById(task.getId());
        assertEquals(SystemConstants.AGENT_TASK_FAILED, reloaded.getStatus());
        assertTrue(reloaded.getErrorMessage().contains("超时"));
        UserInfo info = userInfoMapper.selectById(userId);
        assertEquals(0L, info.getFrozenQuota(), "冻结额度应释放");
        assertEquals(1000L, info.getCredits(), "已冻结额度应退回可用额度");

        // 幂等：再次监督不重复结算
        supervisor.superviseStuckTasks();
        assertEquals(SystemConstants.AGENT_TASK_FAILED, taskMapper.selectById(task.getId()).getStatus());
        assertEquals(1000L, userInfoMapper.selectById(userId).getCredits());

        // 冻结额度对账：人为制造不一致，应被识别
        userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                .eq(UserInfo::getUserId, userId)
                .setSql("frozen_quota = 500"));
        assertTrue(supervisor.reconcileFrozenQuota() >= 1, "应识别冻结额度不一致");
        userInfoMapper.update(null, Wrappers.<UserInfo>lambdaUpdate()
                .eq(UserInfo::getUserId, userId)
                .setSql("frozen_quota = 0"));

        // 消息通道观测：MQ 开启时为 rocketmq，否则为阻塞队列
        String admin = login("13800000000");
        Map<?, ?> channel = (Map<?, ?>) get("/admin/ops/channel", admin).get("data");
        boolean mqEnabled = Boolean.TRUE.equals(channel.get("mqEnabled"));
        assertEquals(mqEnabled ? "rocketmq" : "blocking-queue", channel.get("channel"));
    }
}
