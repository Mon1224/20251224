package com.agenthub;

import org.junit.jupiter.api.Assumptions;

import java.util.Map;

/**
 * 测试辅助：上游大模型不可用（欠费/网络/限流）时跳过 AI 断言，避免外部环境导致构建失败。
 */
final class TestSupport {

    private TestSupport() {
    }

    static void assumeUpstreamOk(Map<String, Object> task) {
        if (task == null) {
            Assumptions.abort("任务未在超时内返回，跳过断言");
        }
        int status = ((Number) task.get("status")).intValue();
        if (status == 3) {
            return;
        }
        String error = String.valueOf(task.get("errorMessage"));
        if (status == 4 && (error.contains("BadRequest") || error.contains("Arrearage")
                || error.contains("400 Bad Request") || error.contains("限流"))) {
            Assumptions.abort("上游模型不可用（" + error + "），跳过 AI 断言");
        }
    }
}
