package com.agenthub.knowledge.entity;

import com.baomidou.mybatisplus.annotation.IdType;
import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import lombok.Data;

import java.time.LocalDateTime;

/**
 * 用户文档表 tb_document：文件本体存磁盘，元数据与解析状态存 MySQL，向量存 Qdrant
 */
@Data
@TableName("tb_document")
public class Document {

    /** 雪花 ID */
    @TableId(type = IdType.INPUT)
    private Long id;

    /** 所属用户，权限按 user_id 隔离 */
    private Long userId;

    /** 所属知识库id，NULL 表示默认库 */
    private Long knowledgeBaseId;

    /** 原始文件名 */
    private String name;

    /** 存储路径 */
    private String path;

    /** 文件类型 */
    private String type;

    /** 文件大小（字节） */
    private Long size;

    /** 状态：1 已上传；2 解析中；3 可用；4 失败 */
    private Integer status;

    private LocalDateTime createTime;

    private LocalDateTime updateTime;
}
