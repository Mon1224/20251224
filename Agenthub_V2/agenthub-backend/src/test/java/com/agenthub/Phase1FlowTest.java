package com.agenthub;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;

import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 阶段 1 集成测试：每日签到领额度、钱包与流水、Agent 分类/市场/详情缓存/工作台安装。
 * 运行前提：MySQL（agenthub 库）与 Redis 就绪。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase1FlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    private String randomPhone() {
        return "137" + String.format("%08d", ThreadLocalRandom.current().nextInt(100000000));
    }

    private String login() {
        String phone = randomPhone();
        restTemplate.postForObject("/user/code?phone=" + phone, null, Map.class);
        String code = stringRedisTemplate.opsForValue().get(RedisConstants.LOGIN_CODE_KEY + phone);
        assertNotNull(code, "验证码应已写入 Redis");
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<?, ?> resp = restTemplate.postForObject("/user/login", new HttpEntity<>(form, headers), Map.class);
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "登录应成功");
        return String.valueOf(resp.get("data"));
    }

    private Map<String, Object> get(String url, String token) {
        HttpHeaders headers = new HttpHeaders();
        if (token != null) {
            headers.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        }
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(headers), Map.class).getBody();
    }

    private Map<String, Object> put(String url, String token) {
        HttpHeaders headers = new HttpHeaders();
        if (token != null) {
            headers.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        }
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(headers), Map.class).getBody();
    }

    private Map<String, Object> post(String url, String token) {
        return restTemplate.postForObject(url, new HttpEntity<>(null, authHeaders(token)), Map.class);
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> dataMap(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
        return (Map<String, Object>) resp.get("data");
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    private HttpHeaders authHeaders(String token) {
        HttpHeaders headers = new HttpHeaders();
        headers.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        return headers;
    }

    @Test
    void signRewardWalletAndCalendar() {
        String token = login();

        // 新用户钱包为 0
        Map<String, Object> wallet0 = dataMap(get("/user/wallet", token));
        assertEquals(0L, ((Number) wallet0.get("credits")).longValue());

        // 签到成功，奖励 500
        Map<String, Object> sign = dataMap(post("/user/sign", token));
        assertEquals(500L, ((Number) sign.get("reward")).longValue());
        assertEquals(500L, ((Number) sign.get("credits")).longValue());

        // 重复签到失败
        Map<String, Object> repeat = post("/user/sign", token);
        assertEquals(Boolean.FALSE, repeat.get("success"));
        assertTrue(String.valueOf(repeat.get("error")).contains("已签到"));

        // 钱包余额 500
        Map<String, Object> wallet = dataMap(get("/user/wallet", token));
        assertEquals(500L, ((Number) wallet.get("credits")).longValue());

        // 流水包含签到记录
        Map<String, Object> ledger = dataMap(get("/user/wallet/log?current=1&type=1", token));
        List<?> records = (List<?>) ledger.get("records");
        assertFalse(records.isEmpty(), "应有签到流水");
        Map<?, ?> first = (Map<?, ?>) records.get(0);
        assertEquals(1, ((Number) first.get("type")).intValue());
        assertEquals(500L, ((Number) first.get("delta")).longValue());

        // 签到日历包含今天
        Map<String, Object> calendar = dataMap(get("/user/sign/calendar", token));
        assertEquals(1L, ((Number) calendar.get("totalDays")).longValue());
        assertEquals(500L, ((Number) calendar.get("totalReward")).longValue());

        // 连续签到统计
        Map<String, Object> count = dataMap(get("/user/sign/count", token));
        assertTrue(((Number) count.get("continuousDays")).intValue() >= 1);
    }

    @Test
    void agentMarketAndWorkbench() {
        String token = login();

        // 分类列表（公开接口）
        Map<?, ?> types = restTemplate.exchange("/agent-type/list", HttpMethod.GET,
                new HttpEntity<>(new HttpHeaders()), Map.class).getBody();
        assertNotNull(types);
        assertEquals(Boolean.TRUE, types.get("success"));
        assertFalse(((List<?>) types.get("data")).isEmpty(), "分类列表不应为空");

        // 分类分页查询
        Map<String, Object> page = dataMap(get("/agent/of/type?typeId=1&current=1", token));
        List<?> records = (List<?>) page.get("records");
        assertFalse(records.isEmpty(), "分类下应有 Agent");
        Long agentId = ((Number) ((Map<?, ?>) records.get(0)).get("id")).longValue();

        // 详情缓存：连续两次调用结果一致
        Map<String, Object> detail1 = dataMap(get("/agent/" + agentId, token));
        Map<String, Object> detail2 = dataMap(get("/agent/" + agentId, token));
        assertEquals(detail1.get("id"), detail2.get("id"));

        // 名称搜索
        Map<String, Object> search = dataMap(get("/agent/of/name?name=" + detail1.get("name"), token));
        assertFalse(((List<?>) search.get("records")).isEmpty());

        // 未安装 → 安装 → 已安装 → 工作台包含 → 移除 → 未安装
        assertEquals(Boolean.FALSE, get("/agent/install/or/not/" + agentId, token).get("data"));
        assertOk(put("/agent/install/" + agentId + "/true", token));
        assertEquals(Boolean.TRUE, get("/agent/install/or/not/" + agentId, token).get("data"));

        Map<String, Object> meResp = get("/agent/of/me", token);
        assertOk(meResp);
        List<?> myAgents = (List<?>) meResp.get("data");
        assertTrue(myAgents.stream().anyMatch(a ->
                        ((Number) ((Map<?, ?>) a).get("id")).longValue() == agentId),
                "工作台应包含已安装 Agent");

        assertOk(put("/agent/install/" + agentId + "/false", token));
        assertEquals(Boolean.FALSE, get("/agent/install/or/not/" + agentId, token).get("data"));
    }

    @Test
    void userOverview() {
        String token = login();
        assertOk(post("/user/sign", token));
        Map<String, Object> overview = dataMap(get("/user/overview", token));
        assertEquals(Boolean.TRUE, overview.get("signedToday"));
        assertEquals(500L, ((Number) ((Map<?, ?>) overview.get("wallet")).get("credits")).longValue());
        assertEquals(0L, ((Number) overview.get("installedAgentCount")).longValue());
    }
}
