package com.agenthub.workflow.dto;

import lombok.Data;

import java.util.List;

/**
 * 关注 Feed 流滚动分页结果：上一页最小时间戳 + 同分偏移
 */
@Data
public class ScrollResult<T> {

    private List<T> list;
    private Long minTime;
    private Integer offset;
}
