<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue'
import Icon from './Icon.vue'

const available = ref(false)
const oldServer = ref(false)
const controller = new AbortController()
onMounted(async () => {
  try {
    const res = await fetch('/api/dicom/teaching/availability', {cache:'no-store', signal:controller.signal})
    if (res.ok) available.value = (await res.json()).available === true
    else if (res.status === 404) oldServer.value = true
  } catch {
    // 只读教学片是可选资源。不影响正常导入。
  }
})
onBeforeUnmount(() => controller.abort())
</script>

<template>
  <div class="teaching" v-if="available">
    <div><b>公开头部 MRI</b><p>T1 · 32 张　 T2 · 27 张</p></div>
    <a href="#teaching" class="btn"><Icon name="scan"/>打开真实样例</a>
  </div>
  <p v-else-if="oldServer" role="status">当前后端版本较旧。请关闭旧启动窗口，再运行 step8.cmd 启用真实样例和检查存档。</p>
</template>

<style scoped>
.teaching{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap;
  padding:16px;border-radius:10px;border:1px solid #31585e;background:#102b33;text-align:left}
.teaching b{font-size:15px;color:#e4f8f6}
.teaching p{font-size:13px;margin-top:5px;color:#b0cccf}
.teaching a.btn{display:inline-flex;align-items:center;gap:6px;font-size:14px;color:var(--aqua);
  text-decoration:none;border:1px solid #367073;background:#163b42;padding:8px 12px;border-radius:7px}
.teaching a.btn:hover{border-color:var(--aqua)}
.reader .welcome .teaching :deep(svg){width:18px;height:18px}
</style>
