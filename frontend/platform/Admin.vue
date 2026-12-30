<script setup>
import { computed, onMounted, ref, onBeforeUnmount } from 'vue'
import { api, date, scanURL } from './api.js'
import Icon from '../viewer/Icon.vue'

const props = defineProps({id:String,scan:String})
const services = ref([
  {name:'业务服务', url:'/api/health', check:x=>x?.service==='backend' && x.status==='up', ready:'可接收本机请求'},
  {name:'病例库', url:'/api/cases', check:Array.isArray, ready:'可查询病例和历史检查'},
  {name:'分割模型', url:'/api/inference/info', check:x=>x?.threshold===.50 && x?.model},
])
const refreshing = ref(false), data = ref(), report = ref(), note = ref('')
const busy = ref(false), error = ref(''), feedback = ref('')
const completed = computed(() => data.value?.scans.filter(s=>s.state==='COMPLETED') ?? [])
const lifetime = new AbortController()
onBeforeUnmount(()=>lifetime.abort())
async function check() {
  if (refreshing.value) return
  refreshing.value=true
  await Promise.all(services.value.map(async s=>{
    s.state='检测中'
    s.detail='正在等待服务响应…'
    try {
      const r=await fetch(s.url,{cache:'no-store',signal:AbortSignal.any([lifetime.signal,AbortSignal.timeout(6000)])})
      const payload=await r.json()
      if (!r.ok || !s.check(payload)) {
        s.state='未就绪'
        s.detail='请检查启动窗口'
        return
      }
      s.state='正常'
      s.detail=s.ready ?? [payload.model,payload.device?.toUpperCase(),'阈值 '+payload.threshold.toFixed(2)].filter(Boolean).join(' · ')
    } catch { s.state='未连接'; s.detail='请检查启动窗口' }
  }))
  refreshing.value=false
}
onMounted(async()=>{
  if (!props.scan) return check()
  try {
    const result=await api('/reports/'+props.scan,'GET',null,lifetime.signal)
    if (result.case_id!==props.id || result.scan_id!==props.scan) throw Error('报告与病例不一致。')
    data.value=await api('/cases/'+props.id,'GET',null,lifetime.signal)
    report.value=result
    note.value=result.review||''
  } catch(e) { error.value=e.message }
})
function select(e) {
  location.hash='#admin/'+props.id+'/'+e.target.value
}
async function save() {
  busy.value=true
  feedback.value=error.value=''
  try {
    const saved=await api('/reports/'+props.scan+'/review','PUT',{review:note.value})
    note.value=saved.review
    feedback.value='复核备注已保存'
  } catch(e) { error.value=e.message }
  finally { busy.value=false }
}
</script>

<template>
  <section v-if="!scan">
    <div class="pagehead flexline"><h1>服务状态</h1>
      <button :disabled="refreshing" @click="check"><Icon name="reset"/>重新检测</button>
    </div>
    <div class="systems">
      <div class="panel system" v-for="s in services" :key="s.name">
        <div class="flexline"><h2>{{s.name}}</h2>
          <span class="state-dot" role="status" :class="{COMPLETED:s.state==='正常',FAILED:['未就绪','未连接'].includes(s.state)}">{{s.state}}</span>
        </div>
        <small>{{s.detail}}</small>
      </div>
    </div>
  </section>
  <section v-else>
    <div class="pagehead compact">
      <div class="flexline"><h1>检查复核</h1>
        <select v-if="completed.length>1" aria-label="选择复核检查" :value="scan" @change="select">
          <option v-for="s in completed" :key="s.id" :value="s.id">{{date(s.created_at)}} · {{s.id.slice(0,8)}}</option>
        </select>
        <small v-else-if="completed[0]?.created_at">{{date(completed[0].created_at)}} · {{scan.slice(0,8)}}</small>
      </div>
    </div>
    <p v-if="error" role="alert" class="notice">{{error}}</p>
    <form v-if="report" class="panel padded spaced" @submit.prevent="save">
      <div class="flexline"><h2>{{data.alias}}</h2>
        <div class="actions">
          <a :href="'#viewer/'+id+'/'+scan">阅片</a>
          <a :href="'#report/'+id+'/'+scan">查看报告</a>
          <a :href="'/api'+scanURL(id,scan)+'/mask'" download>下载预测掩码</a>
        </div>
      </div>
      <label>复核备注<textarea aria-label="复核备注" v-model="note" rows="6" maxlength="1000" :disabled="data.archived||busy"/></label>
      <div class="actions end"><span role="status">{{data.archived?'已归档 · 只读':feedback}}</span>
        <button class="primary" :disabled="data.archived||busy">保存复核备注</button></div>
    </form>
  </section>
</template>
<style scoped>
.systems{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}
.system{padding:18px 20px;display:grid;gap:8px}
@media(max-width:700px){.systems{grid-template-columns:1fr;gap:8px}.system{padding:12px 16px;gap:3px}}
</style>
