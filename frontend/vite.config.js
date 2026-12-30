import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发服务器仅对本机开放，上传和演示请求均由 Java 处理。
export default defineConfig({
  plugins: [vue()],
  server: {
    host: '127.0.0.1', port: Number(process.env.MRI_WEB_PORT || 5173), strictPort: true,
    proxy: {
      '/api/': 'http://127.0.0.1:' + (process.env.MRI_BACK_PORT || 8080),
      '^/model/health$': {
        target: 'http://127.0.0.1:' + (process.env.MRI_MODEL_PORT || 8000),
        rewrite: () => '/health',
      },
    },
  },
})
