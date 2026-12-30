<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef } from 'vue'
import Icon from '../viewer/Icon.vue'
import { api, date, labels, pending, scanURL, decodePreview } from './api.js'
import Viewer from './Viewer.vue'
import Report from './Report.vue'

const props = defineProps({id:String, scanId:String, mode:String})
const source = shallowRef(null)
const item = ref(), report = ref(), preview = shallowRef(null)
const selected = ref(props.scanId)
const current = computed(() => item.value?.scans.find(s => s.id === selected.value))
const url = computed(() => current.value && scanURL(props.id,current.value.id))
const editing = ref(false), alias = ref(''), notes = ref('')
const error = ref(''), busy = ref(false), loadError = ref(''), imageError = ref('')
let timer
const lifetime = new AbortController()
const {signal} = lifetime
onBeforeUnmount(() => { clearTimeout(timer); lifetime.abort() })

async function load() {
  loadError.value = ''
  try {
    const data = await api('/cases/'+props.id,'GET',null,signal)
    if (signal.aborted) return
    selected.value ??= data.latest_scan
    item.value = data
    const scan = current.value
    if (!scan) {
      if (props.scanId) throw new Error('该病例中没有这次检查。')
      return
    }
    // 按指定检查编号轮询，避免追加检查后旧报告被最新任务覆盖。
    if (pending(scan.state)) {
      timer = setTimeout(load,700)
    } else if (scan.state === 'VIEWABLE') {
      source.value = await api(url.value+'/dicom','GET',null,signal)
    } else if (scan.state === 'COMPLETED') {
      const result = await api('/reports/'+scan.id,'GET',null,signal)
      if (result.scan_id !== scan.id || result.case_id !== props.id) throw new Error('报告与检查编号不一致。')
      report.value = result
      if (!signal.aborted) await loadImage()
    }
  } catch (e) { if (!signal.aborted) loadError.value = e.message }
}
onMounted(load)
async function loadImage() {
  imageError.value = ''
  try {
    const raw = await api(url.value+'/preview','GET',null,signal)
    if (!signal.aborted) preview.value = decodePreview(raw, report.value)
  } catch (e) { if (!signal.aborted) imageError.value = e.message }
}
function edit() {
  alias.value = item.value.alias
  notes.value = item.value.notes
  editing.value = true
}
async function update(retry=false) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    if (retry) {
      await api(url.value+'/retry','POST')
      if (!signal.aborted) await load()
    } else {
      item.value = await api('/cases/'+props.id,'PUT',{alias:alias.value,notes:notes.value})
      editing.value = false
    }
  } catch (e) { error.value = e.message }
  finally { busy.value = false }
}
function select(e) {
  const id = e.target.value
  const scan = item.value.scans.find(s => s.id===id)
  const page = props.mode==='report' && scan.state==='COMPLETED' ? 'report' : 'viewer'
  location.hash = '#'+page+'/'+props.id+'/'+id
}
</script>

<template>
  <section>
    <div class="pagehead compact">
      <div class="flexline" v-if="item">
        <div class="actions">
          <h1>{{item.alias}}</h1>
          <span class="state-dot" v-if="item.archived">已归档 · 只读</span>
          <button v-else title="编辑病例" aria-label="编辑病例" class="linkbtn" @click="edit"><Icon name="edit"/></button>
        </div>
        <div class="actions">
          <select v-if="current && item.scans.length>1" aria-label="切换检查" :value="current.id" @change="select">
            <option v-for="(scan,i) in item.scans" :key="scan.id" :value="scan.id">
              检查 {{item.scans.length-i}} · {{date(scan.created_at)}} · {{labels[scan.state]}}
            </option>
          </select>
          <small v-else-if="current?.created_at">{{date(current.created_at)}}</small>
          <a v-if="!item.archived && item.state==='VIEWABLE'" class="btn" :href="'#mri/'+id"><Icon name="upload"/>追加检查</a>
        </div>
      </div>
    </div>
    <p v-if="error" role="alert" class="notice">{{error}}</p>
    <form class="panel padded spaced editform" v-if="editing" @submit.prevent="update()">
      <label>脱敏病例别名<input type="text" required maxlength="64" v-model.trim="alias"></label>
      <label>病例备注<textarea rows="2" maxlength="500" v-model="notes"></textarea></label>
      <div class="actions end"><button type="button" @click="editing=false">取消</button>
        <button class="primary" :disabled="busy || !alias" type="submit">保存病例</button></div>
    </form>
    <div class="notice" v-if="loadError" role="alert">{{loadError}} <button @click="load()">重新加载</button></div>
    <div class="panel placeholder" v-else-if="!item">正在读取病例…</div>
    <div class="panel placeholder" v-else-if="!current">
      <Icon name="open"/><h2>尚未上传影像</h2><p>{{item.notes}}</p>
      <p v-if="!item.archived">可在「MRI 阅片」中导入新的检查。</p>
    </div>
    <section v-else-if="current.state==='VIEWABLE'" class="panel padded spaced">
      <div class="flexline">
        <div><h2>检查详情</h2>
          <p>原始 MRI 已保存 · 共 {{current.total}} 张 · 可随时重新阅片</p></div>
        <a class="btn primary" :href="'#dicom/'+id+'/'+current.id"><Icon name="scan"/>打开 MRI 阅片</a>
      </div>
      <div v-if="current.message" class="ai-caption"><strong>AI 分割条件</strong>
        <span>{{current.message}}</span></div>
      <div v-if="source" class="tablewrap">
        <table><thead><tr><th>原始序列名称</th><th>图像数</th><th>排序依据</th></tr></thead>
          <tbody><tr v-for="(stack,i) in source.series" :key="i">
            <td>{{stack.name || '未命名序列 '+(i+1)}}</td>
            <td>{{stack.slices.length}}</td>
            <td>{{ {geometry:'空间位置',instance:'切片序号',single:'单张影像'}[stack.order] }}</td>
          </tr></tbody>
        </table>
        <p v-for="note in source.warnings" :key="note">{{note}}</p>
      </div>
      <p v-if="item.notes">{{item.notes}}</p>
    </section>
    <div class="panel placeholder" v-else-if="pending(current.state)" role="status">
      <Icon name="pulse"/><h2>{{current.state==='QUEUED' ? '等待模型处理' : '正在进行 AI 分割'}}</h2>
      <progress :max="current.total||1" :value="current.total ? current.completed : undefined"></progress>
      <p v-if="current.total">已处理 {{current.completed}} / {{current.total}} 层</p>
      <p>完成后自动显示结果，也可先返回病例列表。</p>
    </div>
    <div class="panel placeholder" v-else-if="current.state==='FAILED'" role="alert">
      <h2>分割未完成</h2><p>{{current.message}}</p>
      <div class="actions" v-if="!item.archived && !pending(item.state)">
        <button @click="update(true)" :disabled="busy">重试该检查</button>

      </div>
    </div>
    <template v-else-if="report">
      <div class="switchline flexline">
        <div class="tabs">
          <a :class="{selected:mode!=='report'}" :href="'#viewer/'+id+(scanId ? '/'+scanId : '')"><Icon name="scan"/>影像阅片</a>
          <a :class="{selected:mode==='report'}" :href="'#report/'+id+(scanId ? '/'+scanId : '')"><Icon name="report"/>分割报告</a>
        </div>
        <a v-if="mode!=='report'" :href="'/api'+url+'/mask'" download>下载预测掩码</a>
        <div v-else class="actions">
          <a v-if="preview?.multiclass" :href="'/api'+url+'/mask'" download>下载分区掩码</a>
          <a :href="'#admin/'+id+'/'+current.id">检查复核</a>
        </div>

      </div>
      <div class="notice" v-if="imageError" role="alert">{{imageError}} <button @click="loadImage">重载影像</button></div>
      <div v-else-if="!preview && mode!=='report'" class="panel placeholder" role="status">正在加载四通道影像与预测掩码…</div>
      <Viewer v-if="preview" v-show="mode!=='report'" :active="mode!=='report'" :volume="preview" :report="report"/>
      <Report v-if="mode==='report'" :report="report" :volume="preview" :image-error="imageError"/>
    </template>
    <div v-else class="panel placeholder">正在读取报告…</div>
  </section>
</template>
