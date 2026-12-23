package com.agenthub.config;

import com.agenthub.auth.interceptor.AdminInterceptor;
import com.agenthub.auth.interceptor.LoginInterceptor;
import com.agenthub.auth.interceptor.RefreshTokenInterceptor;
import jakarta.annotation.Resource;
import org.springframework.context.annotation.Configuration;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.web.servlet.config.annotation.InterceptorRegistry;
import org.springframework.web.servlet.config.annotation.ResourceHandlerRegistry;
import org.springframework.web.servlet.config.annotation.WebMvcConfigurer;

import java.nio.file.Paths;

/**
 * MVC 配置：注册三层拦截器。
 * RefreshTokenInterceptor（order=0）：恢复会话、刷新 TTL；
 * LoginInterceptor（order=1）：拦截受保护接口；
 * AdminInterceptor（order=2）：/admin/** 角色校验。
 */
@Configuration
public class WebMvcConfig implements WebMvcConfigurer {

    @Resource
    private StringRedisTemplate stringRedisTemplate;

    @Resource
    private AdminInterceptor adminInterceptor;

    @Override
    public void addInterceptors(InterceptorRegistry registry) {
        registry.addInterceptor(new RefreshTokenInterceptor(stringRedisTemplate))
                .addPathPatterns("/**")
                .order(0);
        registry.addInterceptor(new LoginInterceptor())
                .excludePathPatterns(
                        "/user/code",
                        "/user/login",
                        "/agent-type/**",
                        "/uploads/**",
                        "/actuator/**",
                        "/error"
                )
                .order(1);
        registry.addInterceptor(adminInterceptor)
                .addPathPatterns("/admin/**")
                .order(2);
    }

    /** 本地开发直接提供 /uploads/** 静态资源（生产可由 Nginx 托管） */
    @Override
    public void addResourceHandlers(ResourceHandlerRegistry registry) {
        String uploadRoot = Paths.get(System.getProperty("user.dir"), "uploads")
                .toAbsolutePath().toUri().toString();
        registry.addResourceHandler("/uploads/**")
                .addResourceLocations(uploadRoot);
    }
}
