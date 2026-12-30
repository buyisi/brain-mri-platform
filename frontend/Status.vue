<script setup>
import { computed, onMounted, ref } from 'vue'

// 前端能挂载即说明 Vue 已运行。后两项必须分别收到预期的 JSON。
const modules = ref([
  { id: 'frontend', name: '阅片前端', tech: 'Vue 3 · Vite', port: 5173,
    path: '/', icon: 'M3 4h18v13H3z M8 21h8 M12 17v4 M6 8h12', state: 'up' },
  { id: 'backend', name: '业务后端', tech: 'Java · Spring Boot', port: 8080,
    path: '/api/health', icon: 'M3 4h18v6H3z M3 14h18v6H3z M7 7h.1 M7 17h.1', state: 'pending' },
  { id: 'model-service', name: '模型服务', tech: 'Python · FastAPI', port: 8000,
    path: '/health', proxy: '/model/health',
    icon: 'M5 5h14v14H5z M9 9h6v6H9z M9 2v3 M15 2v3 M9 19v3 M15 19v3 M2 9h3 M2 15h3 M19 9h3 M19 15h3', state: 'pending' },
])
const labels = { up: '运行正常', pending: '检测中', down: '未连接', invalid: '响应异常' }
const checking = ref(false)
const lastCheck = ref('')
const ready = computed(() => modules.value.filter(item => item.state === 'up').length)
const summary = computed(() => {
  if (checking.value) return '正在检查服务'
  if (ready.value === modules.value.length) return '全部服务已就绪'
  return (modules.value.length - ready.value) + ' 个服务需要检查'
})

async function checkService(item) {
  item.state = 'pending'
  const controller = new AbortController()
  const timeout = setTimeout(() => controller.abort(), 3500)
  try {
    const response = await fetch(item.proxy || item.path, { cache: 'no-store', signal: controller.signal })
    if (!response.ok) {
      item.state = 'down'
      return
    }
    // 即便其他程序占用端口并返回 200，也不能把它误认为本项目的服务。
    const data = await response.json().catch(() => null)
    item.state = data?.service === item.id && data?.status === 'up' ? 'up' : 'invalid'
  } catch {
    item.state = 'down'
  } finally {
    clearTimeout(timeout)
  }
}

async function refresh() {
  if (checking.value) return
  checking.value = true
  await Promise.all(modules.value.slice(1).map(checkService))
  lastCheck.value = new Date().toLocaleTimeString('zh-CN', { hour12: false })
  checking.value = false
}

onMounted(refresh)
</script>

<template>
  <header>
    <div class="wrap bar">
      <img src="/mark.svg" alt="" width="38" height="38" />
      <strong>医学影像 AI 阅片平台</strong>
      <span class="local">
        <svg viewBox="0 0 24 24"><path d="M4 5h16v12H4z M2 20h20"/></svg>
        本地开发
      </span>
    </div>
  </header>

  <main class="wrap">
    <section class="banner" aria-live="polite">
      <div class="message">
        <div class="eyebrow">脑部 MRI <span>/</span> 环境检查</div>
        <h1>{{ summary }}</h1>
        <p v-if="checking">正在请求 Java 和 Python 的健康检查接口。</p>
        <p v-else-if="ready === modules.length">三个模块均可访问。可在 AI 分割页查看权重状态和推理结果。</p>
        <p v-else>请启动下方标出的服务，然后重新检测。</p>
      </div>
      <!-- 装饰性的分层图形，仅表示三个软件模块。 -->
      <svg class="planes" aria-hidden="true" viewBox="0 0 440 220" fill="none">
        <defs>
          <linearGradient id="layer" x2="1" y2="1">
            <stop stop-color="#42e1cc" stop-opacity=".42" />
            <stop offset="1" stop-color="#6edbfc" stop-opacity=".04" />
          </linearGradient>
          <pattern id="grid" width="48" height="24" patternUnits="userSpaceOnUse">
            <path d="M0 12 24 0 48 12 24 24Z" stroke="#72cfeb" stroke-opacity=".12"/>
          </pattern>
          <g id="plane" transform="matrix(1 .47 -1 .47 0 0)">
            <rect x="-61" y="-61" width="122" height="122" rx="12" stroke="#85e7e1" fill="url(#layer)"/>
            <rect x="-50" y="-50" width="100" height="100" rx="7" stroke="#b2fff7" opacity=".45"/>
            <circle r="37" stroke="#c3fff9" stroke-dasharray="3 4" />
          </g>
        </defs>
        <rect width="440" height="220" fill="url(#grid)"/>
        <g transform="translate(231 110)">
          <path d="M-116 -40v80 M116 -40v80 M0 -108v216" stroke="#94efec" opacity=".6" stroke-dasharray="3 5" />
          <use href="#plane" y="39" opacity=".55"/>
          <use href="#plane" opacity=".85"/>
          <use href="#plane" y="-39"/>
          <g transform="translate(0 -39)" stroke="#d2fff4" stroke-width="2.2">
            <path d="M-19 -9 19 9 M19 -9 -19 9"/>
          </g>
          <path d="M-169 -55h12m-6 -6v12 M155 44h12m-6 -6v12" stroke="#b7fff5"/>
        </g>
      </svg>
    </section>

    <section aria-labelledby="modules">
      <div class="heading">
        <h2 id="modules">模块状态</h2>
        <span v-if="lastCheck" class="time">上次检测 {{ lastCheck }}</span>
        <button type="button" :disabled="checking" @click="refresh">
          <svg viewBox="0 0 24 24"><path d="M20 10a8 8 0 1 0-1.4 7 M20 4v6h-6"/></svg>
          {{ checking ? '检测中' : '重新检测' }}
        </button>
      </div>
      <ul :aria-busy="checking">
        <li v-for="item in modules" :key="item.id" :class="item.state">
          <div class="symbol"><svg viewBox="0 0 24 24"><path :d="item.icon"/></svg></div>
          <div class="info">
            <h3>{{ item.name }}</h3>
            <span>{{ item.tech }}</span>
          </div>
          <a :href="'http://127.0.0.1:' + item.port + item.path" target="_blank" rel="noopener"
             :aria-label="'在新窗口打开' + item.name + '地址'">
            127.0.0.1:{{ item.port }}{{ item.path }}
            <svg viewBox="0 0 24 24"><path d="M6 18 18 6 M6 6h12v12"/></svg>
          </a>
          <span class="state">{{ labels[item.state] }}</span>
        </li>
      </ul>
    </section>
    <footer>仅供学习与演示，不用于临床诊断。</footer>
  </main>
</template>

<style scoped src="./status.css"></style>
