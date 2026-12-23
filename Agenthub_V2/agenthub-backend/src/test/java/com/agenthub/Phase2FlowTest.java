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
 * 阶段 2 集成测试：套餐列表联表、普通购买建单、模拟支付（CAS+入账+流水、重复支付幂等）、
 * 取消订单、支付后不可取消、秒杀套餐拦截、订单归属校验。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase2FlowTest {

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
        assertNotNull(code);
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<?, ?> resp = restTemplate.postForObject("/user/login", new HttpEntity<>(form, headers), Map.class);
        assertEquals(Boolean.TRUE, resp.get("success"), "登录应成功");
        return String.valueOf(resp.get("data"));
    }

    private HttpHeaders auth(String token) {
        HttpHeaders h = new HttpHeaders();
        h.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        return h;
    }

    private Map<String, Object> call(HttpMethod method, String url, String token) {
        return restTemplate.exchange(url, method, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private Map<String, Object> get(String url, String token) {
        return call(HttpMethod.GET, url, token);
    }

    private Map<String, Object> post(String url, String token) {
        return call(HttpMethod.POST, url, token);
    }

    private Map<String, Object> put(String url, String token) {
        return call(HttpMethod.PUT, url, token);
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    private long credits(String token) {
        Map<?, ?> wallet = (Map<?, ?>) get("/user/wallet", token).get("data");
        return ((Number) wallet.get("credits")).longValue();
    }

    @Test
    void purchasePayCancelAndGuards() {
        String token = login();

        // 1. 套餐列表：普通套餐 + 秒杀套餐（含库存联表信息）
        Map<String, Object> listResp = get("/package/list", token);
        assertOk(listResp);
        List<Map<?, ?>> packages = (List<Map<?, ?>>) listResp.get("data");
        assertFalse(packages.isEmpty());
        // 使用种子普通套餐（管理端冒烟可能新增其他普通套餐，按标题精确匹配）
        Map<?, ?> normal = packages.stream()
                .filter(p -> "100万Token尝鲜包".equals(p.get("title"))).findFirst().orElseThrow();
        Map<?, ?> seckill = packages.stream()
                .filter(p -> ((Number) p.get("type")).intValue() == 1).findFirst().orElseThrow();
        long normalId = ((Number) normal.get("id")).longValue();
        long seckillId = ((Number) seckill.get("id")).longValue();
        long normalQuota = ((Number) normal.get("actualValue")).longValue();
        // 秒杀活动库存由业务流转（抢购/关单恢复）决定，此处只校验联表字段已带出
        assertNotNull(seckill.get("stock"), "秒杀套餐应联表带出活动库存");

        // 2. 普通购买建单
        Map<String, Object> created = post("/package-order/" + normalId, token);
        assertOk(created);
        long orderId = ((Number) created.get("data")).longValue();

        // 3. 订单详情：含套餐标题、状态未支付、快照额度
        Map<?, ?> detail = (Map<?, ?>) get("/package-order/" + orderId, token).get("data");
        assertEquals("100万Token尝鲜包", detail.get("packageTitle"));
        assertEquals(1, ((Number) detail.get("status")).intValue());
        assertEquals(normalQuota, ((Number) detail.get("quota")).longValue());

        // 4. 我的订单包含该订单
        Map<?, ?> page = (Map<?, ?>) get("/package-order/of/me?current=1", token).get("data");
        List<?> records = (List<?>) page.get("records");
        assertTrue(records.stream().anyMatch(r -> ((Number) ((Map<?, ?>) r).get("id")).longValue() == orderId));

        // 5. 模拟支付：额度入账
        long before = credits(token);
        assertOk(put("/package-order/pay/" + orderId, token));
        assertEquals(before + normalQuota, credits(token), "支付后额度应增加套餐额度");
        Map<?, ?> paidDetail = (Map<?, ?>) get("/package-order/" + orderId, token).get("data");
        assertEquals(2, ((Number) paidDetail.get("status")).intValue());
        assertNotNull(paidDetail.get("payTime"));

        // 6. 流水包含购买充值记录
        Map<?, ?> ledger = (Map<?, ?>) get("/user/wallet/log?current=1&type=2", token).get("data");
        List<?> logs = (List<?>) ledger.get("records");
        assertFalse(logs.isEmpty());
        assertEquals(normalQuota, ((Number) ((Map<?, ?>) logs.get(0)).get("delta")).longValue());

        // 7. 重复支付幂等：额度不重复增加
        long after = credits(token);
        assertOk(put("/package-order/pay/" + orderId, token));
        assertEquals(after, credits(token), "重复支付不应重复入账");

        // 8. 已支付订单不可取消
        Map<String, Object> cancelPaid = put("/package-order/cancel/" + orderId, token);
        assertEquals(Boolean.FALSE, cancelPaid.get("success"));

        // 9. 新订单取消后不可支付
        long cancelId = ((Number) post("/package-order/" + normalId, token).get("data")).longValue();
        assertOk(put("/package-order/cancel/" + cancelId, token));
        Map<String, Object> payClosed = put("/package-order/pay/" + cancelId, token);
        assertEquals(Boolean.FALSE, payClosed.get("success"));

        // 10. 秒杀套餐普通购买被拦截
        Map<String, Object> seckillBuy = post("/package-order/" + seckillId, token);
        assertEquals(Boolean.FALSE, seckillBuy.get("success"));
        assertTrue(String.valueOf(seckillBuy.get("error")).contains("抢购"));

        // 11. 订单归属校验：他人不可查看/支付
        String otherToken = login();
        Map<String, Object> foreign = get("/package-order/" + orderId, otherToken);
        assertEquals(Boolean.FALSE, foreign.get("success"), "他人不应能查看订单");
        Map<String, Object> foreignPay = put("/package-order/pay/" + orderId, otherToken);
        assertEquals(Boolean.FALSE, foreignPay.get("success"), "他人不应能支付订单");
    }
}
