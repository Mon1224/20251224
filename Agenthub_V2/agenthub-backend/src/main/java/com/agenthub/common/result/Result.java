package com.agenthub.common.result;

import lombok.Data;

/**
 * 统一响应结构，沿用原黑马点评项目的 Result 风格
 */
@Data
public class Result {

    private Boolean success;
    private Object error;
    private Object data;

    public static Result ok() {
        Result r = new Result();
        r.success = true;
        return r;
    }

    public static Result ok(Object data) {
        Result r = new Result();
        r.success = true;
        r.data = data;
        return r;
    }

    public static Result fail(String msg) {
        Result r = new Result();
        r.success = false;
        r.error = msg;
        return r;
    }
}
