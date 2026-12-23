package com.agenthub;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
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
import org.springframework.http.ResponseEntity;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 管理后台集成测试（A）：
 * ADMIN 角色校验、Agent 创建/上下架、套餐/秒杀活动创建、用户禁用即时生效、额度调整与流水、订单与运维接口。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class AdminFlowTest {

    private static final String ADMIN_PHONE = "13800000000";

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    private String randomPhone() {
        return "137" + String.format("%08d", ThreadLocalRandom.current().nextInt(100000000));
    }

    private String login(String phone) {
        restTemplate.postForObject("/user/code?phone=" + phone, null, Map.class);
        String code = stringRedisTemplate.opsForValue().get(RedisConstants.LOGIN_CODE_KEY + phone);
        assertNotNull(code, "验证码应写入 Redis");
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<?, ?> resp = restTemplate.postForObject("/user/login", new HttpEntity<>(form, headers), Map.class);
        assertEquals(Boolean.TRUE, resp.get("success"), "登录应成功: " + phone);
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

    private Map<String, Object> post(String url, String token, Object body) {
        HttpHeaders h = auth(token);
        h.setContentType(MediaType.APPLICATION_JSON);
        return restTemplate.postForObject(url, new HttpEntity<>(body, h), Map.class);
    }

    private Map<String, Object> put(String url, String token, Object body) {
        HttpHeaders h = auth(token);
        h.setContentType(MediaType.APPLICATION_JSON);
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(body, h), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    private long dataLong(Map<String, Object> resp) {
        assertOk(resp);
        return ((Number) resp.get("data")).longValue();
    }

    private int statusOf(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class)
                .getStatusCode().value();
    }

    @Test
    @Timeout(value = 120, unit = TimeUnit.SECONDS)
    @SuppressWarnings("unchecked")
    void adminFullFlow() {
        String admin = login(ADMIN_PHONE);

        // 1. 运营看板与计费配置
        Map<String, Object> dashboard = get("/admin/dashboard", admin);
        assertOk(dashboard);
        Map<String, Object> dash = (Map<String, Object>) dashboard.get("data");
        assertTrue(dash.containsKey("sales"));
        assertTrue(dash.containsKey("platform"));
        boolean mqEnabled = Boolean.TRUE.equals(dash.get("mqEnabled"));
        assertEquals(mqEnabled ? "rocketmq" : "blocking-queue", dash.get("channel"));
        Map<String, Object> pricing = get("/admin/pricing", admin);
        assertOk(pricing);
        assertTrue(((Map<?, ?>) pricing.get("data")).containsKey("models"));

        // 2. 非管理员访问 403
        String userToken = login(randomPhone());
        assertEquals(403, statusOf("/admin/dashboard", userToken), "普通用户应返回 403");

        // 3. Agent 创建与上下架
        String agentName = "管理端Agent-" + System.currentTimeMillis();
        Map<String, Object> agent = new HashMap<>();
        agent.put("name", agentName);
        agent.put("typeId", 1);
        agent.put("images", "");
        agent.put("introduce", "管理端创建");
        agent.put("systemPrompt", "你是测试助手");
        agent.put("model", "deepseek-v4.1-flash");
        agent.put("temperature", 0.5);
        agent.put("tools", "");
        agent.put("isSystem", 0);
        long agentId = dataLong(post("/admin/agent", admin, agent));
        assertTrue(agentId > 0);
        // 上架时市场可按名称搜到
        Map<String, Object> onShelf = get("/agent/of/name?name=" + agentName, userToken);
        assertFalse(((List<?>) ((Map<?, ?>) onShelf.get("data")).get("records")).isEmpty());
        // 下架：市场搜不到、详情被拦截
        assertOk(put("/admin/agent/" + agentId + "/status/0", admin, null));
        Map<String, Object> offShelf = get("/agent/of/name?name=" + agentName, userToken);
        assertTrue(((List<?>) ((Map<?, ?>) offShelf.get("data")).get("records")).isEmpty(), "下架后不应出现在市场");
        Map<String, Object> detail = get("/agent/" + agentId, userToken);
        assertEquals(Boolean.FALSE, detail.get("success"));
        assertTrue(String.valueOf(detail.get("error")).contains("下架"));
        // 重新上架
        assertOk(put("/admin/agent/" + agentId + "/status/1", admin, null));

        // 4. 套餐创建与下架
        String packageTitle = "管理端套餐-" + System.currentTimeMillis();
        Map<String, Object> pkg = new HashMap<>();
        pkg.put("title", packageTitle);
        pkg.put("subTitle", "测试");
        pkg.put("rules", "规则");
        pkg.put("payValue", 1000);
        pkg.put("actualValue", 50000);
        long packageId = dataLong(post("/admin/package", admin, pkg));
        Map<String, Object> packages = get("/admin/packages", admin);
        assertOk(packages);
        List<?> packageRecords = (List<?>) ((Map<?, ?>) packages.get("data")).get("records");
        assertTrue(packageRecords.stream().anyMatch(p -> ((Number) ((Map<?, ?>) p).get("id")).longValue() == packageId));
        assertOk(put("/admin/package/" + packageId + "/status/2", admin, null));
        Map<String, Object> marketPackages = get("/package/list", userToken);
        List<?> marketRecords = (List<?>) marketPackages.get("data");
        assertTrue(marketRecords.stream().noneMatch(p -> packageTitle.equals(((Map<?, ?>) p).get("title"))),
                "下架套餐不应出现在在售列表");

        // 5. 秒杀套餐创建（库存联表可见）
        String seckillTitle = "管理端秒杀-" + System.currentTimeMillis();
        String begin = LocalDateTime.now().minusHours(1).withNano(0)
                .format(DateTimeFormatter.ISO_LOCAL_DATE_TIME);
        String end = LocalDateTime.now().plusHours(1).withNano(0)
                .format(DateTimeFormatter.ISO_LOCAL_DATE_TIME);
        Map<String, Object> seckill = new HashMap<>();
        seckill.put("title", seckillTitle);
        seckill.put("subTitle", "限时");
        seckill.put("rules", "限购");
        seckill.put("payValue", 100);
        seckill.put("actualValue", 1000);
        seckill.put("stock", 7);
        seckill.put("userLimit", 1);
        seckill.put("beginTime", begin);
        seckill.put("endTime", end);
        long seckillId = dataLong(post("/admin/package/seckill", admin, seckill));
        Map<String, Object> market2 = get("/package/list", userToken);
        Map<?, ?> created = ((List<?>) market2.get("data")).stream()
                .map(p -> (Map<?, ?>) p)
                .filter(p -> seckillTitle.equals(p.get("title")))
                .findFirst().orElse(null);
        assertNotNull(created, "秒杀套餐应出现在在售列表");
        assertEquals(7, ((Number) created.get("stock")).intValue(), "应联表带出活动库存");

        // 6. 用户禁用即时生效 + 额度调整
        String user = login(randomPhone());
        Map<String, Object> me = get("/user/me", user);
        assertOk(me);
        long userId = ((Number) ((Map<?, ?>) me.get("data")).get("id")).longValue();
        assertOk(put("/admin/user/" + userId + "/status/0", admin, null));
        assertEquals(401, statusOf("/user/me", user), "禁用后会话应立即失效");
        assertOk(put("/admin/user/" + userId + "/status/1", admin, null));

        assertOk(put("/admin/user/" + userId + "/quota", admin,
                Map.of("delta", 1000, "reason", "测试发放")));
        Map<String, Object> wallet = get("/user/wallet", user);
        assertEquals(1000L, ((Number) ((Map<?, ?>) wallet.get("data")).get("credits")).longValue());
        Map<String, Object> ledger = get("/user/wallet/log?current=1&type=5", user);
        List<?> logs = (List<?>) ((Map<?, ?>) ledger.get("data")).get("records");
        assertFalse(logs.isEmpty());
        assertEquals(1000L, ((Number) ((Map<?, ?>) logs.get(0)).get("delta")).longValue());
        assertOk(put("/admin/user/" + userId + "/quota", admin,
                Map.of("delta", -400, "reason", "测试扣减")));
        Map<String, Object> wallet2 = get("/user/wallet", user);
        assertEquals(600L, ((Number) ((Map<?, ?>) wallet2.get("data")).get("credits")).longValue());

        // 7. 订单列表与运维接口
        assertOk(get("/admin/orders", admin));
        Map<String, Object> close = post("/admin/ops/close-expired", admin, null);
        assertOk(close);
        Map<String, Object> reconcile = post("/admin/ops/reconcile-stock", admin, null);
        assertOk(reconcile);
        Map<String, Object> channel = get("/admin/ops/channel", admin);
        Map<?, ?> channelData = (Map<?, ?>) channel.get("data");
        boolean mqOn = Boolean.TRUE.equals(channelData.get("mqEnabled"));
        assertEquals(mqOn ? "rocketmq" : "blocking-queue", channelData.get("channel"));
    }
}
