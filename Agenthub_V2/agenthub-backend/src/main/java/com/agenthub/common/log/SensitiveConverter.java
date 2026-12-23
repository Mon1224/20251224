package com.agenthub.common.log;

import ch.qos.logback.classic.pattern.ClassicConverter;
import ch.qos.logback.classic.spi.ILoggingEvent;

import java.util.regex.Pattern;

/**
 * 日志脱敏转换器（F. 日志脱敏）：
 * - 手机号：138****0000
 * - Authorization / token / api-key 明文：保留前 6 位
 * - DashScope 等 sk- 密钥：sk-***
 */
public class SensitiveConverter extends ClassicConverter {

    private static final Pattern PHONE = Pattern.compile("(1[3-9]\\d)\\d{4}(\\d{4})");
    private static final Pattern SECRET = Pattern.compile(
            "(?i)(authorization|token|api[-_]?key|secret)\\s*[:=]\\s*([A-Za-z0-9\\-_]{6,})");
    private static final Pattern SK_KEY = Pattern.compile("(sk-)[A-Za-z0-9]{6,}");

    @Override
    public String convert(ILoggingEvent event) {
        String message = event.getFormattedMessage();
        if (message == null) {
            return null;
        }
        String masked = PHONE.matcher(message).replaceAll("$1****$2");
        masked = SK_KEY.matcher(masked).replaceAll("$1***");
        masked = SECRET.matcher(masked).replaceAll("$1: ***");
        return masked;
    }
}
