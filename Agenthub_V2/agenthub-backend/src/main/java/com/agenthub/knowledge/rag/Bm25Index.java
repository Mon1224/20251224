package com.agenthub.knowledge.rag;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * 轻量 BM25 实现（D. 混合检索）：
 * 中文按「单字 + 相邻双字」切分，英文/数字按词切分，支持停用词过滤；
 * 用于在用户文档 chunk 上做关键词召回，与向量召回通过 RRF 融合。
 */
public class Bm25Index {

    private static final double K1 = 1.5;
    private static final double B = 0.75;

    private final List<List<String>> docTerms = new ArrayList<>();
    private final Map<String, Integer> docFreq = new HashMap<>();
    private final double avgDocLength;
    private final int docCount;

    public Bm25Index(List<String> documents, Set<String> stopwords) {
        int totalLength = 0;
        for (String doc : documents) {
            List<String> terms = tokenize(doc, stopwords);
            docTerms.add(terms);
            totalLength += terms.size();
            for (String term : new HashSet<>(terms)) {
                docFreq.merge(term, 1, Integer::sum);
            }
        }
        this.docCount = documents.size();
        this.avgDocLength = docCount == 0 ? 0 : (double) totalLength / docCount;
    }

    /** 返回按 BM25 分数倒序的文档下标（最多 topK） */
    public List<Integer> search(String query, Set<String> stopwords, int topK) {
        List<String> queryTerms = new ArrayList<>(new LinkedHashSet<>(tokenize(query, stopwords)));
        if (queryTerms.isEmpty() || docCount == 0) {
            return List.of();
        }
        List<Map.Entry<Integer, Double>> scored = new ArrayList<>();
        for (int i = 0; i < docTerms.size(); i++) {
            List<String> terms = docTerms.get(i);
            Map<String, Integer> tf = new HashMap<>();
            for (String t : terms) {
                tf.merge(t, 1, Integer::sum);
            }
            double score = 0;
            double docLength = terms.size();
            for (String term : queryTerms) {
                Integer df = docFreq.get(term);
                if (df == null) {
                    continue;
                }
                Integer f = tf.get(term);
                if (f == null) {
                    continue;
                }
                double idf = Math.log(1 + (docCount - df + 0.5) / (df + 0.5));
                double denom = f + K1 * (1 - B + B * docLength / Math.max(avgDocLength, 1e-6));
                score += idf * f * (K1 + 1) / denom;
            }
            if (score > 0) {
                scored.add(Map.entry(i, score));
            }
        }
        scored.sort(Comparator.comparingDouble((Map.Entry<Integer, Double> e) -> e.getValue()).reversed());
        List<Integer> result = new ArrayList<>();
        for (int i = 0; i < Math.min(topK, scored.size()); i++) {
            result.add(scored.get(i).getKey());
        }
        return result;
    }

    /** 读取停止词文件（每行一个词，兼容 Qdrantbm25 的 chinese.txt 格式） */
    public static Set<String> loadStopwords(String path) {
        Set<String> stopwords = new HashSet<>();
        if (path == null || path.isBlank()) {
            return stopwords;
        }
        Path file = Paths.get(path);
        if (!Files.exists(file)) {
            return stopwords;
        }
        try {
            for (String line : Files.readAllLines(file, StandardCharsets.UTF_8)) {
                String word = line.trim().toLowerCase();
                if (!word.isEmpty() && !word.startsWith("#")) {
                    stopwords.add(word);
                }
            }
        } catch (IOException ignored) {
            // 停用词缺失时退化为不过滤
        }
        return stopwords;
    }

    static List<String> tokenize(String text, Set<String> stopwords) {
        List<String> tokens = new ArrayList<>();
        if (text == null || text.isEmpty()) {
            return tokens;
        }
        String normalized = text.toLowerCase();
        StringBuilder ascii = new StringBuilder();
        String prevCjk = null;
        for (char c : normalized.toCharArray()) {
            if (isCjk(c)) {
                if (ascii.length() > 0) {
                    addToken(tokens, ascii.toString(), stopwords);
                    ascii.setLength(0);
                }
                String current = String.valueOf(c);
                if (prevCjk != null) {
                    addToken(tokens, prevCjk + current, stopwords);
                }
                addToken(tokens, current, stopwords);
                prevCjk = current;
            } else if (Character.isLetterOrDigit(c)) {
                ascii.append(c);
                prevCjk = null;
            } else {
                if (ascii.length() > 0) {
                    addToken(tokens, ascii.toString(), stopwords);
                    ascii.setLength(0);
                }
                prevCjk = null;
            }
        }
        if (ascii.length() > 0) {
            addToken(tokens, ascii.toString(), stopwords);
        }
        return tokens;
    }

    private static void addToken(List<String> tokens, String token, Set<String> stopwords) {
        if (token == null || token.isEmpty()) {
            return;
        }
        if (stopwords != null && stopwords.contains(token)) {
            return;
        }
        tokens.add(token);
    }

    private static boolean isCjk(char c) {
        Character.UnicodeScript script = Character.UnicodeScript.of(c);
        return script == Character.UnicodeScript.HAN
                || script == Character.UnicodeScript.HIRAGANA
                || script == Character.UnicodeScript.KATAKANA
                || script == Character.UnicodeScript.HANGUL;
    }
}
