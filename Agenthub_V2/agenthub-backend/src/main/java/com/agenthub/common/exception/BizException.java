package com.agenthub.common.exception;

/**
 * 业务异常，携带用户可读的错误信息，由 GlobalExceptionHandler 统一转为 Result.fail
 */
public class BizException extends RuntimeException {

    public BizException(String message) {
        super(message);
    }
}
