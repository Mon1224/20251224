package com.agenthub.knowledge.service.impl;

import cn.hutool.core.util.StrUtil;
import com.agenthub.common.context.UserHolder;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import com.agenthub.common.util.RedisIdWorker;
import com.agenthub.knowledge.entity.Document;
import com.agenthub.knowledge.entity.KnowledgeBase;
import com.agenthub.knowledge.mapper.DocumentMapper;
import com.agenthub.knowledge.mapper.KnowledgeBaseMapper;
import com.agenthub.knowledge.service.KnowledgeBaseService;
import com.baomidou.mybatisplus.core.toolkit.Wrappers;
import jakarta.annotation.Resource;
import org.springframework.dao.DuplicateKeyException;
import org.springframework.stereotype.Service;

/**
 * 知识库管理实现：名称在用户内唯一；删除知识库时文档移入默认库（kb_id = NULL）。
 */
@Service
public class KnowledgeBaseServiceImpl implements KnowledgeBaseService {

    @Resource
    private KnowledgeBaseMapper knowledgeBaseMapper;
    @Resource
    private DocumentMapper documentMapper;
    @Resource
    private RedisIdWorker redisIdWorker;

    @Override
    public Result create(String name, String description) {
        if (StrUtil.isBlank(name)) {
            throw new BizException("知识库名称不能为空");
        }
        Long userId = UserHolder.getUserId();
        KnowledgeBase kb = new KnowledgeBase();
        kb.setId(redisIdWorker.nextId("kb"));
        kb.setUserId(userId);
        kb.setName(name.trim());
        kb.setDescription(description);
        try {
            knowledgeBaseMapper.insert(kb);
        } catch (DuplicateKeyException e) {
            throw new BizException("知识库名称已存在");
        }
        return Result.ok(kb.getId());
    }

    @Override
    public Result list() {
        Long userId = UserHolder.getUserId();
        return Result.ok(knowledgeBaseMapper.selectList(Wrappers.<KnowledgeBase>lambdaQuery()
                .eq(KnowledgeBase::getUserId, userId)
                .orderByDesc(KnowledgeBase::getCreateTime)));
    }

    @Override
    public Result update(Long id, String name, String description) {
        KnowledgeBase kb = knowledgeBaseMapper.selectById(id);
        if (kb == null || !kb.getUserId().equals(UserHolder.getUserId())) {
            throw new BizException("知识库不存在");
        }
        if (StrUtil.isNotBlank(name)) {
            kb.setName(name.trim());
        }
        if (description != null) {
            kb.setDescription(description);
        }
        try {
            knowledgeBaseMapper.updateById(kb);
        } catch (DuplicateKeyException e) {
            throw new BizException("知识库名称已存在");
        }
        return Result.ok();
    }

    @Override
    public Result delete(Long id) {
        KnowledgeBase kb = knowledgeBaseMapper.selectById(id);
        if (kb == null || !kb.getUserId().equals(UserHolder.getUserId())) {
            throw new BizException("知识库不存在");
        }
        // 文档移入默认库
        documentMapper.update(null, Wrappers.<Document>lambdaUpdate()
                .eq(Document::getKnowledgeBaseId, id)
                .eq(Document::getUserId, UserHolder.getUserId())
                .set(Document::getKnowledgeBaseId, null));
        knowledgeBaseMapper.deleteById(id);
        return Result.ok();
    }
}
