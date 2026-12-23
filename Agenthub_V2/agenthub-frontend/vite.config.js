import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发环境通过 /api 代理到后端 8081，避免跨域；生产环境由 Nginx 反向代理
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8081',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, '')
      }
    }
  }
})
