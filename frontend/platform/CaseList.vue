<script setup>
import { onBeforeUnmount, ref, watch } from 'vue'
import Icon from '../viewer/Icon.vue'
import { api, date, labels, pending } from './api.js'

const statusLabels = {...labels, COMPLETED:'分割完成', VIEWABLE:'MRI 已导入'}
const rows = ref([]), archived = ref(false), page = ref(0), query = ref('')
const loading = ref(true), busy = ref(false), error = ref('')
let timer, controller, disposed = false
function viewerLink(row) {
  return '#viewer/'+row.id+(row.latest_scan ? '/'+row.latest_scan : '')
}
function stop() {
  clearTimeout(timer)
  controller?.abort()
}
async function refresh(background=false) {
  stop()
  const {signal} = controller = new AbortController()
  if (!background) loading.value = true
  error.value = ''
  try {
    const params = new URLSearchParams({q:query.value.trim(),page:page.value,archived:archived.value})
    const result = await api('/cases?'+params,'GET',null,signal)
    if (signal.aborted) return
    if (!result.length && page.value) { page.value--; return }
    rows.value = result
    if (result.some(row => pending(row.state))) timer = setTimeout(() => refresh(true),1500)
  } catch (e) {
    if (!signal.aborted) error.value = e.message
  } finally {
    if (!signal.aborted) loading.value = false
  }
}
watch([query,archived], () => { page.value = 0 })
watch([query,archived,page], () => {
  stop()
  rows.value = []
  loading.value = true
  timer = setTimeout(refresh,180)
},{immediate:true})
onBeforeUnmount(() => { disposed = true; stop() })

async function changeArchive(row) {
  busy.value = true
  try {
    await api('/cases/'+row.id+'/archive?archived='+!archived.value,'PUT')
    if (!disposed) await refresh()
  } catch (e) { error.value = e.message }
  finally { busy.value = false }
}
</script>

<template>
  <section class="case-library" aria-label="病例列表">
    <div class="panel">
      <div class="filters flexline">
        <div class="tabs">
          <button :aria-pressed="!archived" @click="archived=false" :disabled="busy">当前病例</button>
          <button :aria-pressed="archived" @click="archived=true" :disabled="busy">已归档</button>
        </div>
        <div class="actions">
          <label class="search"><Icon name="search"/><input type="search" placeholder="搜索别名或病例编号" aria-label="搜索病例" v-model="query" maxlength="64"></label>
          <button aria-label="刷新列表" title="刷新" @click="refresh()" :disabled="loading||busy"><Icon name="reset"/></button>
        </div>
      </div>
      <p v-if="error" class="notice" role="alert">{{error}}</p>
      <div v-if="!rows.length" class="placeholder">
        <Icon :name="archived ? 'archive' : query ? 'search' : 'layers'"/>
        <h2>{{ loading ? '正在读取病例…' : error ? '未能读取列表' : query ? '没有匹配的病例' : archived ? '暂无归档病例' : '还没有病例' }}</h2>
        <button v-if="query && !loading" @click="query=''">清除搜索</button>
        <p v-else-if="!loading && !error && !archived">在「MRI 阅片」导入 DICOM，或在「AI 分割」上传四序列影像。保存后可在这里查看。</p>
      </div>
      <div v-else class="tablewrap">
        <table>
          <thead><tr><th>病例别名</th><th>病例编号</th><th>最近检查</th><th aria-sort="descending">更新时间</th><th>操作</th></tr></thead>
          <tbody><tr v-for="row in rows" :key="row.id">
            <td><span class="case-name" :title="row.alias">{{row.alias}}</span></td>
            <td><code :title="row.id">{{row.id.slice(0,8)}}</code></td>
            <td><span class="state-dot" :class="row.state">{{statusLabels[row.state]}}</span></td>
            <td>{{date(row.updated_at)}}</td>
            <td><div class="actions">
              <a v-if="row.state==='VIEWABLE'" :href="'#dicom/'+row.id+'/'+row.latest_scan">阅片</a>
              <a :href="viewerLink(row)">{{ row.state==='COMPLETED' ? '阅片' : pending(row.state) ? '进度' : '详情' }}</a>
              <a v-if="row.state==='COMPLETED'" :href="'#report/'+row.id+'/'+row.latest_scan">报告</a>
              <button class="linkbtn archive-action" :disabled="busy||pending(row.state)" @click="changeArchive(row)"
                      :title="archived ? '恢复病例' : '归档病例'" :aria-label="(archived ? '恢复' : '归档')+'病例 '+row.alias">
                <template v-if="archived">恢复</template><Icon v-else name="archive"/>
              </button>
            </div></td>
          </tr></tbody>
        </table>
      </div>
      <div v-if="page>0 || rows.length>=50" class="listend flexline">
        <span>本页 {{rows.length}} 例 · 按更新时间排序</span>
        <div class="actions"><button aria-label="上一页" :disabled="page===0||loading" @click="page--"><Icon name="prev"/></button>
          第 {{page+1}} 页
          <button aria-label="下一页" :disabled="rows.length<50||loading" @click="page++"><Icon name="next"/></button></div>
      </div>
    </div>
  </section>
</template>
