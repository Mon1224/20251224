package com.agenthub.common.result;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * 统一响应结构纯单元测试（不依赖外部环境，验证基础 CI 可运行）
 */
class ResultTest {

    @Test
    void okShouldCarrySuccessAndData() {
        Result r = Result.ok("payload");
        assertTrue(r.getSuccess());
        assertEquals("payload", r.getData());
        assertNull(r.getError());
    }

    @Test
    void okWithoutDataShouldLeaveDataNull() {
        Result r = Result.ok();
        assertTrue(r.getSuccess());
        assertNull(r.getData());
    }

    @Test
    void failShouldCarryErrorMessage() {
        Result r = Result.fail("业务失败原因");
        assertFalse(r.getSuccess());
        assertEquals("业务失败原因", r.getError());
    }
}
