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

import java.util.List;
import java.util.Map;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 阶段 7 集成测试：工作流发布、详情、点赞（Redis ZSet 判重）、收藏（唯一索引）、
 * 评论与回复、关注/取关计数、共同关注（Set 交集）、关注 Feed 流（推模式+滚动分页）。
 */
@SpringBootTest(webEnvironment = SpringBootTest.WebEnvironment.RANDOM_PORT)
class Phase7FlowTest {

    @Resource
    private TestRestTemplate restTemplate;
    @Resource
    private StringRedisTemplate stringRedisTemplate;

    private String login() {
        String phone = "137" + String.format("%08d", ThreadLocalRandom.current().nextInt(100000000));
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

    private Map<String, Object> post(String url, String token, Object body) {
        HttpHeaders h = auth(token);
        h.setContentType(MediaType.APPLICATION_JSON);
        return restTemplate.postForObject(url, new HttpEntity<>(body, h), Map.class);
    }

    private Map<String, Object> put(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.PUT, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private Map<String, Object> get(String url, String token) {
        return restTemplate.exchange(url, HttpMethod.GET, new HttpEntity<>(null, auth(token)), Map.class).getBody();
    }

    private void assertOk(Map<String, Object> resp) {
        assertNotNull(resp);
        assertEquals(Boolean.TRUE, resp.get("success"), "接口应成功: " + resp.get("error"));
    }

    @SuppressWarnings("unchecked")
    private Map<String, Object> data(Map<String, Object> resp) {
        assertOk(resp);
        return (Map<String, Object>) resp.get("data");
    }

    private long userId(String token) {
        Map<String, Object> me = data(get("/user/me", token));
        return ((Number) me.get("id")).longValue();
    }

    private long publish(String token, String title, String content) {
        Map<String, Object> resp = post("/workflow", token,
                Map.of("title", title, "content", content, "images", ""));
        assertOk(resp);
        return ((Number) resp.get("data")).longValue();
    }

    @Test
    @Timeout(value = 120, unit = TimeUnit.SECONDS)
    void workflowCommunityFullFlow() {
        String tokenA = login();
        String tokenB = login();
        String tokenC = login();
        long idA = userId(tokenA);
        long idB = userId(tokenB);
        long idC = userId(tokenC);

        // 1. A 发布 W1
        long w1 = publish(tokenA, "周报自动化工作流", "第一步：收集本周工作要点；第二步：调用周报助手生成结构化周报。");
        Map<String, Object> detail = data(get("/workflow/" + w1, tokenB));
        assertEquals("周报自动化工作流", detail.get("title"));
        assertEquals(idA, ((Number) detail.get("userId")).longValue());
        assertNotNull(detail.get("authorName"));
        assertEquals(0L, ((Number) detail.get("liked")).longValue());
        assertFalse((Boolean) detail.get("likedByMe"));

        // 2. B 点赞 → 计数 1；详情 likedByMe=true；点赞列表含 B
        assertOk(put("/workflow/like/" + w1, tokenB));
        assertEquals(1L, ((Number) data(get("/workflow/" + w1, tokenB)).get("liked")).longValue());
        assertTrue((Boolean) data(get("/workflow/" + w1, tokenB)).get("likedByMe"));
        List<?> likeUsers = (List<?>) get("/workflow/likes/" + w1, tokenA).get("data");
        assertTrue(likeUsers.stream().anyMatch(u -> ((Number) ((Map<?, ?>) u).get("id")).longValue() == idB),
                "点赞列表应包含 B");

        // 3. B 再点取消 → 0；C 点赞 → 1
        assertOk(put("/workflow/like/" + w1, tokenB));
        assertEquals(0L, ((Number) data(get("/workflow/" + w1, tokenB)).get("liked")).longValue());
        assertOk(put("/workflow/like/" + w1, tokenC));
        assertEquals(1L, ((Number) data(get("/workflow/" + w1, tokenB)).get("liked")).longValue());

        // 4. 热门列表按点赞数倒序（历史数据积累后同分排序不稳定，校验排序性质而非固定包含）
        List<?> hot = (List<?>) get("/workflow/hot", tokenA).get("data");
        assertFalse(hot.isEmpty());
        long previousLiked = Long.MAX_VALUE;
        for (Object o : hot) {
            long liked = ((Number) ((Map<?, ?>) o).get("liked")).longValue();
            assertTrue(liked <= previousLiked, "热门列表应按点赞数倒序");
            previousLiked = liked;
        }

        // 5. B 收藏 W1 → 1；我的收藏含 W1；取消 → 0
        assertOk(put("/workflow/collect/" + w1, tokenB));
        Map<String, Object> d5 = data(get("/workflow/" + w1, tokenB));
        assertEquals(1L, ((Number) d5.get("collect")).longValue());
        assertTrue((Boolean) d5.get("collectedByMe"));
        Map<String, Object> myCollect = data(get("/workflow/collect/of/me", tokenB));
        List<?> collectRecords = (List<?>) myCollect.get("records");
        assertTrue(collectRecords.stream().anyMatch(w -> ((Number) ((Map<?, ?>) w).get("id")).longValue() == w1));
        assertOk(put("/workflow/collect/" + w1, tokenB));
        assertEquals(0L, ((Number) data(get("/workflow/" + w1, tokenB)).get("collect")).longValue());

        // 6. B 评论 W1；A 回复 B 的评论 → 评论数 2，列表含作者名
        Map<String, Object> commentResp = post("/workflow-comments", tokenB,
                Map.of("workflowId", w1, "content", "这个工作流很实用！"));
        assertOk(commentResp);
        long commentId = ((Number) commentResp.get("data")).longValue();
        assertOk(post("/workflow-comments", tokenA,
                Map.of("workflowId", w1, "content", "谢谢支持～", "parentId", commentId)));
        Map<String, Object> detail6 = data(get("/workflow/" + w1, tokenA));
        assertEquals(2L, ((Number) detail6.get("comments")).longValue());
        Map<String, Object> commentPage = data(get("/workflow-comments/of/" + w1 + "?current=1", tokenA));
        List<?> comments = (List<?>) commentPage.get("records");
        assertEquals(2, ((Number) commentPage.get("total")).intValue());
        assertTrue(comments.stream().anyMatch(c -> ((Map<?, ?>) c).get("parentId") != null
                && ((Number) ((Map<?, ?>) c).get("parentId")).longValue() == commentId), "应包含对评论的回复");

        // 7. B、C 关注 A → 关注状态与粉丝/关注计数
        assertOk(put("/follow/" + idA + "/true", tokenB));
        assertOk(put("/follow/" + idA + "/true", tokenC));
        assertTrue((Boolean) get("/follow/or/not/" + idA, tokenB).get("data"));
        Map<String, Object> infoA = data(get("/user/info/" + idA, tokenB));
        assertEquals(2L, ((Number) infoA.get("fans")).longValue(), "A 应有 2 个粉丝");
        Map<String, Object> infoB = data(get("/user/info/" + idB, tokenB));
        assertEquals(1L, ((Number) infoB.get("followee")).longValue(), "B 应关注 1 人");

        // 8. 共同关注：B 与 C 共同关注 A
        List<?> common = (List<?>) get("/follow/common/" + idC, tokenB).get("data");
        assertTrue(common.stream().anyMatch(u -> ((Number) ((Map<?, ?>) u).get("id")).longValue() == idA),
                "B 与 C 的共同关注应包含 A");

        // 9. B 关注 A 后，A 发布 W2 → B 的 Feed 流可见（推模式）
        long w2 = publish(tokenA, "数据分析工作流", "上传 CSV → 数据清洗 → 生成分析报告。");
        Map<String, Object> feed = data(get("/workflow/of/follow?max=" + System.currentTimeMillis() + "&offset=0", tokenB));
        List<?> feedList = (List<?>) feed.get("list");
        assertTrue(feedList.stream().anyMatch(w -> ((Number) ((Map<?, ?>) w).get("id")).longValue() == w2),
                "B 的 Feed 流应包含 A 新发布的 W2");
        assertNotNull(feed.get("minTime"));

        // 10. 我的发布 / 用户主页
        Map<String, Object> mine = data(get("/workflow/of/me?current=1", tokenA));
        assertEquals(2L, ((Number) mine.get("total")).longValue());
        Map<String, Object> userPage = data(get("/workflow/of/user?id=" + idA + "&current=1", tokenB));
        assertEquals(2L, ((Number) userPage.get("total")).longValue());

        // 11. B 取关 A → 粉丝数恢复
        assertOk(put("/follow/" + idA + "/false", tokenB));
        assertFalse((Boolean) get("/follow/or/not/" + idA, tokenB).get("data"));
        assertEquals(1L, ((Number) data(get("/user/info/" + idA, tokenB)).get("fans")).longValue());
    }
}
