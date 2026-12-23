package com.agenthub.auth;

import com.agenthub.auth.dto.LoginFormDTO;
import com.agenthub.common.constant.RedisConstants;
import com.agenthub.common.result.Result;
import jakarta.annotation.Resource;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.web.client.TestRestTemplate;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 登录鉴权链路集成测试：发码 → 登录（新手机号自动注册） → 携带 token 访问 /user/me → 匿名 401 → 验证码一次性消费。
 * 运行前提：MySQL（agenthub 库）与 Redis 就绪。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class LoginFlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    @Test
    void sendCodeLoginAndMe() {
        String phone = "13700000001";

        // 1. 发送验证码
        Result codeResult = restTemplate.postForObject("/user/code?phone=" + phone, null, Result.class);
        assertNotNull(codeResult);
        assertTrue(codeResult.getSuccess(), "发送验证码应成功");

        // 2. 从 Redis 取出验证码（Mock 短信）
        String code = stringRedisTemplate.opsForValue().get(RedisConstants.LOGIN_CODE_KEY + phone);
        assertNotNull(code, "验证码应已写入 Redis");

        // 3. 登录
        LoginFormDTO form = new LoginFormDTO();
        form.setPhone(phone);
        form.setCode(code);
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Result loginResult = restTemplate.postForObject(
                "/user/login", new HttpEntity<>(form, headers), Result.class);
        assertNotNull(loginResult);
        assertTrue(loginResult.getSuccess(), "登录应成功: " + loginResult.getError());
        String token = String.valueOf(loginResult.getData());
        assertNotNull(token);

        // 4. 携带 token 访问 /user/me，应返回当前用户
        HttpHeaders authHeaders = new HttpHeaders();
        authHeaders.set(RedisConstants.AUTH_TOKEN_HEADER, token);
        ResponseEntity<Result> meResp = restTemplate.exchange(
                "/user/me", HttpMethod.GET, new HttpEntity<>(authHeaders), Result.class);
        assertTrue(meResp.getStatusCode().is2xxSuccessful());
        Result meResult = meResp.getBody();
        assertNotNull(meResult);
        assertTrue(meResult.getSuccess(), "登录态访问 /user/me 应成功");
        assertNotNull(meResult.getData(), "应返回当前用户信息");

        // 5. 匿名访问受保护接口应被拦截
        ResponseEntity<Result> anonResp = restTemplate.exchange(
                "/user/me", HttpMethod.GET, null, Result.class);
        assertEquals(401, anonResp.getStatusCode().value(), "匿名访问 /user/me 应返回 401");

        // 6. 验证码一次性消费：重复登录应失败
        Result secondLogin = restTemplate.postForObject(
                "/user/login", new HttpEntity<>(form, headers), Result.class);
        assertNotNull(secondLogin);
        assertFalse(Boolean.TRUE.equals(secondLogin.getSuccess()), "同一验证码不可重复使用");
    }
}
