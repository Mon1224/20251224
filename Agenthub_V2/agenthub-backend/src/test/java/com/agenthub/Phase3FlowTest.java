package com.agenthub;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.commerce.entity.PackageOrder;
import com.agenthub.commerce.entity.SeckillPackage;
import com.agenthub.commerce.mapper.PackageOrderMapper;
import com.agenthub.commerce.mapper.SeckillPackageMapper;
import com.agenthub.commerce.service.PackageOrderService;
import com.agenthub.common.constant.RedisConstants;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;

import java.time.LocalDateTime;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 阶段 3 集成测试：Lua 原子预扣 + 异步建单、一人一单限购、并发防超卖、
 * 取消/超时关单恢复库存与限购资格、Redis 库存对账。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase3FlowTest {

    private static final long SECKILL_PACKAGE_ID = 2L;

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;
    @Resource
    private SeckillPackageMapper seckillPackageMapper;
    @Resource
    private PackageOrderMapper orderMapper;
    @Resource
    private PackageOrderService packageOrderService;

    /** 每个测试前重置活动：库存、时间窗、Redis 预扣状态 */
    private void resetActivity(int stock) {
        SeckillPackage sp = new SeckillPackage();
        sp.setPackageId(SECKILL_PACKAGE_ID);
        sp.setStock(stock);
        sp.setUserLimit(1);
        sp.setBeginTime(LocalDateTime.now().minusHours(1));
        sp.setEndTime(LocalDateTime.now().plusHours(1));
        seckillPackageMapper.updateById(sp);
        stringRedisTemplate.delete(RedisConstants.SECKILL_STOCK_KEY + SECKILL_PACKAGE_ID);
        stringRedisTemplate.delete(RedisConstants.SECKILL_USER_KEY + SECKILL_PACKAGE_ID);
    }

    /**
     * 测试隔离：先统一关闭历史遗留的超时未支付订单并恢复其库存，
     * 避免它们在本轮关单时一并恢复库存导致断言漂移
     */
    @BeforeEach
    void flushLeftoverExpiredOrders() {
        packageOrderService.closeExpiredOrders();
    }

    @AfterEach
    void tearDown() {
        resetActivity(500);
    }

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

    private Map<String, Object> seckill(String token) {
        return restTemplate.postForObject("/package-order/seckill/" + SECKILL_PACKAGE_ID,
                new HttpEntity<>(null, auth(token)), Map.class);
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private Map<String, Object> put(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    /** 轮询异步落库的订单详情 */
    @SuppressWarnings("unchecked")
    private Map<String, Object> waitOrder(long orderId, String token, long timeoutMs) throws InterruptedException {
        long deadline = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < deadline) {
            Map<String, Object> resp = get("/package-order/" + orderId, token);
            if (resp != null && Boolean.TRUE.equals(resp.get("success"))) {
                return (Map<String, Object>) resp.get("data");
            }
            Thread.sleep(100);
        }
        return null;
    }

    private int dbStock() {
        return seckillPackageMapper.selectById(SECKILL_PACKAGE_ID).getStock();
    }

    @Test
    void seckillAsyncOrderLimitAndCancelRestore() throws Exception {
        resetActivity(500);
        String token = login();

        // 1. 秒杀成功，返回订单号，异步落库
        Map<String, Object> first = seckill(token);
        assertEquals(Boolean.TRUE, first.get("success"), "秒杀应成功: " + first.get("error"));
        long orderId = ((Number) first.get("data")).longValue();
        Map<String, Object> order = waitOrder(orderId, token, 3000);
        assertNotNull(order, "订单应异步落库");
        assertEquals(1, ((Number) order.get("status")).intValue(), "新订单应为未支付");
        assertEquals(499, dbStock(), "MySQL 库存应扣减 1");

        // 2. 一人一单：重复秒杀被限购拦截
        Map<String, Object> second = seckill(token);
        assertEquals(Boolean.FALSE, second.get("success"));
        assertTrue(String.valueOf(second.get("error")).contains("限购"), "应提示限购");

        // 3. 取消订单：恢复库存与限购资格
        assertEquals(Boolean.TRUE, put("/package-order/cancel/" + orderId, token).get("success"));
        assertEquals(500, dbStock(), "取消后库存应恢复");

        // 4. 取消后可以再次秒杀（限购计数已释放）
        Map<String, Object> third = seckill(token);
        assertEquals(Boolean.TRUE, third.get("success"), "取消后应可再次抢购: " + third.get("error"));
        assertNotNull(waitOrder(((Number) third.get("data")).longValue(), token, 3000));
    }

    @Test
    void concurrentSeckillNoOversell() throws Exception {
        resetActivity(3);
        int users = 10;
        List<String> tokens = new ArrayList<>();
        for (int i = 0; i < users; i++) {
            tokens.add(login());
        }

        ExecutorService pool = Executors.newFixedThreadPool(users);
        CountDownLatch ready = new CountDownLatch(users);
        CountDownLatch start = new CountDownLatch(1);
        CountDownLatch done = new CountDownLatch(users);
        List<Map<String, Object>> results = new ArrayList<>();
        List<Long> successOrderIds = new ArrayList<>();

        for (String token : tokens) {
            pool.submit(() -> {
                try {
                    ready.countDown();
                    start.await();
                    Map<String, Object> r = seckill(token);
                    synchronized (results) {
                        results.add(r);
                        if (Boolean.TRUE.equals(r.get("success"))) {
                            synchronized (successOrderIds) {
                                successOrderIds.add(((Number) r.get("data")).longValue());
                            }
                        }
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } finally {
                    done.countDown();
                }
            });
        }
        assertTrue(ready.await(10, TimeUnit.SECONDS));
        start.countDown();
        assertTrue(done.await(30, TimeUnit.SECONDS), "并发请求应在超时内完成");
        pool.shutdownNow();

        // Lua 原子预扣：库存 3 时应恰好成功 3 单，其余库存不足
        assertEquals(3, successOrderIds.size(), "成功数应等于库存");
        AtomicInteger stockShortage = new AtomicInteger();
        for (Map<String, Object> r : results) {
            if (Boolean.FALSE.equals(r.get("success")) && String.valueOf(r.get("error")).contains("库存不足")) {
                stockShortage.incrementAndGet();
            }
        }
        assertEquals(7, stockShortage.get(), "其余请求应返回库存不足");

        // 等待异步落库，MySQL 库存最终为 0，无超卖
        for (Long orderId : successOrderIds) {
            waitOrder(orderId, tokens.get(0), 5000);
        }
        long persisted = orderMapper.selectCount(Wrappers.<PackageOrder>lambdaQuery()
                .eq(PackageOrder::getPackageId, SECKILL_PACKAGE_ID)
                .in(PackageOrder::getId, successOrderIds));
        assertEquals(3, persisted, "落库订单数应等于成功数");
        assertEquals(0, dbStock(), "MySQL 库存应被扣减到 0，不允许超卖");
    }

    @Test
    void expiredOrderClosedAndStockRestored() throws Exception {
        resetActivity(500);
        String token = login();
        long orderId = ((Number) seckill(token).get("data")).longValue();
        assertNotNull(waitOrder(orderId, token, 3000));
        assertEquals(499, dbStock());

        // 模拟订单创建于 20 分钟前（超过 15 分钟支付超时）
        orderMapper.update(null, Wrappers.<PackageOrder>lambdaUpdate()
                .eq(PackageOrder::getId, orderId)
                .set(PackageOrder::getCreateTime, LocalDateTime.now().minusMinutes(20)));

        assertTrue(packageOrderService.closeExpiredOrders() >= 1, "应关闭至少一笔超时订单");
        PackageOrder closed = orderMapper.selectById(orderId);
        assertEquals(3, closed.getStatus(), "超时订单应被关闭");
        assertEquals(500, dbStock(), "关单后秒杀库存应恢复");
    }

    @Test
    void redisStockReconciledFromMysql() throws Exception {
        resetActivity(500);
        String token = login();
        long orderId = ((Number) seckill(token).get("data")).longValue();
        assertNotNull(waitOrder(orderId, token, 3000));
        int mysqlStock = dbStock();
        assertEquals(499, mysqlStock);

        // 篡改 Redis 库存，模拟缓存漂移
        String key = RedisConstants.SECKILL_STOCK_KEY + SECKILL_PACKAGE_ID;
        stringRedisTemplate.opsForValue().set(key, "1");

        assertTrue(packageOrderService.reconcileSeckillStock() >= 1, "应发现并修复库存差异");
        assertEquals(String.valueOf(mysqlStock), stringRedisTemplate.opsForValue().get(key),
                "对账后 Redis 库存应以 MySQL 为准");
    }
}

