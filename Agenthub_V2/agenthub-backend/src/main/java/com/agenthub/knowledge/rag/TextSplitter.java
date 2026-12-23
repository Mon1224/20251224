package com.agenthub.knowledge.rag;

import jakarta.annotation.Resource;
import org.springframework.stereotype.Component;

import java.util.ArrayList;
import java.util.List;

/**
 * 文本切分：按块大小滑动窗口，优先在句号/换行/分号处切分，块间保留重叠
 */
@Component
public class TextSplitter {

    @Resource
    private RagProperties properties;

    public List<String> split(String text) {
        String normalized = text.replace("\r\n", "\n").replaceAll("[ \t]+", " ").trim();
        int size = Math.max(properties.getChunkSize(), 100);
        int overlap = Math.max(0, Math.min(properties.getChunkOverlap(), size / 2));
        List<String> chunks = new ArrayList<>();
        if (normalized.isEmpty()) {
            return chunks;
        }
        int start = 0;
        while (start < normalized.length()) {
            int end = Math.min(start + size, normalized.length());
            if (end < normalized.length()) {
                // 在窗口后 1/3 范围内寻找自然断点
                int minBreak = start + size / 2;
                int breakPos = -1;
                for (int i = end; i > minBreak; i--) {
                    char c = normalized.charAt(i - 1);
                    if (c == '。' || c == '\n' || c == '；' || c == '.' || c == '!' || c == '?') {
                        breakPos = i;
                        break;
                    }
                }
                if (breakPos > 0) {
                    end = breakPos;
                }
            }
            String chunk = normalized.substring(start, end).trim();
            if (!chunk.isEmpty()) {
                chunks.add(chunk);
            }
            if (end >= normalized.length()) {
                break;
            }
            start = Math.max(end - overlap, start + 1);
        }
        return chunks;
    }
}
