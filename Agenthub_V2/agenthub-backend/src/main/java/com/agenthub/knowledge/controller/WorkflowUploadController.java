package com.agenthub.knowledge.controller;

import cn.hutool.core.util.IdUtil;
import com.agenthub.common.exception.BizException;
import com.agenthub.common.result.Result;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * 工作流图片上传（G. /upload/workflow）：
 * 保存到 {user.dir}/uploads/workflows，返回可直接访问的 /uploads 路径（WebMvcConfig 静态映射）。
 */
@RestController
@RequestMapping("/upload/workflow")
public class WorkflowUploadController {

    private static final List<String> IMAGE_TYPES = List.of("jpg", "jpeg", "png", "gif", "webp");
    private static final long MAX_SIZE = 5 * 1024 * 1024L;

    /** 与静态资源映射保持一致：{user.dir}/uploads/workflows */
    private Path workflowDir() {
        return Paths.get(System.getProperty("user.dir"), "uploads", "workflows");
    }

    @PostMapping
    public Result upload(@RequestParam("file") MultipartFile file) {
        if (file == null || file.isEmpty()) {
            throw new BizException("请选择要上传的图片");
        }
        if (file.getSize() > MAX_SIZE) {
            throw new BizException("图片大小不能超过 5MB");
        }
        String original = file.getOriginalFilename();
        if (original == null || !original.contains(".")) {
            throw new BizException("图片格式不支持");
        }
        String type = original.substring(original.lastIndexOf('.') + 1).toLowerCase(Locale.ROOT);
        if (!IMAGE_TYPES.contains(type)) {
            throw new BizException("仅支持 jpg/jpeg/png/gif/webp 格式");
        }
        try {
            Path dir = workflowDir();
            Files.createDirectories(dir);
            String filename = IdUtil.fastSimpleUUID() + "." + type;
            Files.copy(file.getInputStream(), dir.resolve(filename));
            return Result.ok(Map.of("url", "/uploads/workflows/" + filename, "name", filename));
        } catch (Exception e) {
            throw new BizException("图片上传失败：" + e.getMessage());
        }
    }

    /**
     * 删除工作流图片（仅允许 workflows 目录下的文件名，防止路径穿越）
     */
    @GetMapping("/delete")
    public Result delete(@RequestParam("name") String name) {
        if (name == null || name.contains("/") || name.contains("\\") || name.contains("..")) {
            throw new BizException("文件名非法");
        }
        try {
            Files.deleteIfExists(workflowDir().resolve(name));
            return Result.ok();
        } catch (Exception e) {
            throw new BizException("图片删除失败：" + e.getMessage());
        }
    }
}
