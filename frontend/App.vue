<script setup>
import { computed, onMounted, onBeforeUnmount, ref, shallowRef, nextTick } from 'vue'
import { api, scanURL } from './platform/api.js'
import { selectDicom, seriesPixels } from './platform/dicom.js'
import Status from './Status.vue'
import Inference from './Inference.vue'
import Platform from './platform/Platform.vue'
import Icon from './viewer/Icon.vue'
import Thumbnail from './viewer/Thumbnail.vue'
import TeachingLink from './viewer/TeachingLink.vue'
import Viewport from './viewer/Viewport.vue'
import { defaultWindow, requestStudy } from './viewer/series.js'

const study = shallowRef(null)
const doctor = import.meta.env?.VITE_DICOM_PORTAL === 'true'
const integrated = import.meta.env.VITE_CASES === 'true'
const route = ref(location.hash)
const ai = computed(() => !integrated && ['#inference','#ai'].includes(route.value))
const teaching = computed(() => route.value === '#teaching')
const saved = computed(() => integrated && /^#dicom\/([a-f0-9]{32})\/([a-f0-9]{32})$/.exec(route.value))
const portal = computed(() => integrated && !saved.value && !teaching.value)
let request, catalog
function switchPage() {
  const leavingSample = teaching.value
  route.value = location.hash
  status.value = false
  if (integrated || teaching.value || leavingSample) {
    request?.abort()
    study.value = catalog = null
    marks.value = []
    error.value = ''
    busy.value = false
    if (saved.value) loadStored(0)
    else if (teaching.value) open()
  }
}
async function loadStored(n) {
  request?.abort()
  const {signal} = request = new AbortController()
  const [,id,scan] = saved.value
  const base = scanURL(id,scan)+'/dicom'
  busy.value = true
  error.value = ''
  try {
    const source = catalog || await api(base,'GET',null,signal)
    const pixels = await seriesPixels(base,n,source.series[n],signal)
    if (signal.aborted) return false
    catalog = source
    // 仅保留当前序列的像素，其他序列保留索引。
    study.value = {...source,series:source.series.map((s,i)=>i===n ? pixels : s)}
    select(n)
    revision.value++
    return true
  } catch(e) {
    if (!signal.aborted) error.value = e.message
    return false
  } finally {
    if (!signal.aborted) busy.value = false
  }
}
const status = ref(false), busy = ref(false), error = ref('')
const files = ref(), folder = ref(), viewport = ref()
const active = ref(0), index = ref(0), revision = ref(0)
const stack = computed(() => study.value?.series[active.value])
const frame = computed(() => stack.value?.slices[index.value])
const info = computed(() => study.value?.study)
const tool = ref('window')
const tools = [
  ['window','调窗','左右拖动调整窗宽，上下拖动调整窗位'],
  ['pan','平移','按住左键拖动画面'],
  ['zoom','缩放','向上拖动放大，向下拖动缩小'],
  ['ruler','测距','在影像上拖出一条线段'],
  ['point','标记','在影像上单击，添加一个标记点'],
]
const hint = computed(() => tools.find(t => t[0] === tool.value)[2])
const manual = ref(null)
const win = computed(() => manual.value || defaultWindow(stack.value, frame.value))
const bounds = computed(() => {
  const range = Math.max(1, stack.value.high - stack.value.low + 1)
  const initial = defaultWindow(stack.value, frame.value)
  return {
    maxWidth: Math.ceil(Math.max(2*range, 2*initial.width)),
    minCenter: Math.floor(Math.min(stack.value.low - range/2, initial.center)),
    maxCenter: Math.ceil(Math.max(stack.value.high + range/2, initial.center)),
  }
})
const marks = ref([])
const currentMarks = computed(() => marks.value.filter(m => m.series === active.value && m.slice === index.value))
const dropped = ref(false)
let serial = 0

function chooseSeries(n) {
  if (saved.value) return active.value === n || loadStored(n)
  select(n)
  return true
}
function select(n) {
  active.value = n
  index.value = Math.floor(stack.value.slices.length / 2)
  manual.value = null
}

function go(n) {
  index.value = Math.min(stack.value.slices.length-1, Math.max(0, n))
}

function adjust(value) {
  if (!Number.isFinite(value.width) || !Number.isFinite(value.center)) return
  const b = bounds.value
  manual.value = {
    width: +Math.min(b.maxWidth, Math.max(1, value.width)).toFixed(2),
    center: +Math.min(b.maxCenter, Math.max(b.minCenter, value.center)).toFixed(2),
  }
}
function change(event, key) {
  adjust({ ...win.value, [key]: event.target.valueAsNumber })
  event.target.value = win.value[key]
}

async function reset() {
  manual.value = null
  await nextTick()
  viewport.value?.reset()
}

function add(mark) {
  serial++
  marks.value.push({ ...mark, id: serial, series: active.value, slice: index.value,
                     text: mark.text || '标记 ' + serial })
}
function remove(id) {
  marks.value = marks.value.filter(m => m.id !== id)
}
async function jump(mark) {
  if (active.value !== mark.series && !await chooseSeries(mark.series)) return
  go(mark.slice)
}

// 先完整解析新检查，再替换旧数据；读取失败时仍能继续查看旧序列。
async function open(selected = null) {
  if (busy.value || (selected && (!selected.length || integrated || teaching.value))) return
  if (!selected && !teaching.value) return
  if (marks.value.length && !window.confirm('打开新检查会清除当前标注，继续吗？')) return
  busy.value = true
  error.value = ''
  const { signal } = request = new AbortController()
  try {
    const input = selected && (await selectDicom(selected)).files
    if (signal.aborted) return
    const incoming = await requestStudy(input,signal)
    if (signal.aborted) return
    if (incoming.series.some(s => s.modality !== 'MR')) throw Error('请使用 MRI 检查。')
    study.value = incoming
    revision.value++
    marks.value = []
    serial = 0
    chooseSeries(0)
    tool.value = 'window'
  } catch (e) {
    if (!signal.aborted) error.value = e instanceof TypeError ? '无法连接阅片接口，请检查 Java 服务。' : e.message
  } finally {
    if (!signal.aborted) busy.value = false
  }
}

function closeStudy() {
  if (marks.value.length && !window.confirm('关闭后将清除当前影像和标注，继续吗？')) return
  if (teaching.value) { location.hash = '#mri'; return }
  if (integrated) { location.hash = '#cases'; return }
  study.value = null
  marks.value = []
  error.value = ''
}

function onFiles(event) {
  const chosen = Array.from(event.target.files)
  event.target.value = ''
  open(chosen)
}
function drop(event) {
  dropped.value = false
  open(Array.from(event.dataTransfer.files))
}
function onKey(event) {
  if (portal.value || ai.value || status.value || !study.value || busy.value || event.target.matches('input,button,textarea')) return
  if (['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)) {
    event.preventDefault()
    go(index.value + (['ArrowLeft','ArrowUp'].includes(event.key) ? -1 : 1))
  }
}
onMounted(() => {
  window.addEventListener('keydown', onKey)
  window.addEventListener('hashchange', switchPage)
  switchPage()
})
onBeforeUnmount(() => {
  request?.abort()
  window.removeEventListener('keydown', onKey)
  window.removeEventListener('hashchange', switchPage)
})
</script>

<template>
  <Platform v-if="portal" :hash="route" />
  <Inference v-if="ai" />
  <div v-if="status && !ai && !portal" class="health">
    <button class="return" @click="status=false">← 返回阅片</button>
    <Status />
  </div>
  <div v-if="!status && !ai && !portal" class="reader" @dragover.prevent="dropped=!integrated && !teaching" @drop.prevent="drop">
    <header class="mast">
      <img src="/mark.svg" alt="" width="34" height="34" />
      <strong>{{doctor ? '脑部 MRI 肿瘤辅助分割与阅片平台' : '脑部 MRI 影像工作站'}}</strong>
      <span v-if="!saved && !teaching" class="crumb">MRI 阅片</span>
      <nav>
        <a v-if="integrated" class="ai-link" href="#cases"><Icon name="prev"/>病例列表</a>
        <a v-if="saved || teaching" class="ai-link" href="#mri"><Icon name="scan"/>MRI 阅片</a>
        <a class="ai-link" href="#ai"><Icon name="layers"/>AI 分割</a>
        <template v-if="saved">
          <a class="ai-link" :href="'#viewer/'+saved[1]+'/'+saved[2]"><Icon name="cases"/>检查详情</a>
        </template>
        <template v-else-if="!teaching">
        <button @click="status=true"  title="查看服务状态"><Icon name="pulse"/><span>服务状态</span></button>
        <button @click="folder.click()" :disabled="busy"><Icon name="open"/>选择检查文件夹</button>
        <input ref="folder" hidden type="file" webkitdirectory multiple @change="onFiles" />
        <button class="primary" :disabled="busy" @click="files.click()"><Icon name="open"/>打开 DICOM</button>
        <input ref="files" hidden type="file" multiple @change="onFiles" />
        </template>
      </nav>
    </header>
    <div v-if="error" role="alert" class="error">
      {{ error }} <button aria-label="关闭提示" @click="error=''"><Icon name="close"/></button>
    </div>
    <div class="workspace" v-if="study">
      <aside class="studies">
        <section class="patient">
          <div class="block-title">检查信息<button title="关闭检查" aria-label="关闭检查" @click="closeStudy" :disabled="busy"><Icon name="close"/></button></div>
          <template v-if="saved">
            <h2>检查 {{saved[2].slice(0,8)}}</h2>
            <span class="badge">可阅片 · {{study.total}} 张</span>
            <p v-for="note in study.warnings" :key="note">{{note}}</p>
          </template>
          <template v-else-if="teaching">
            <h2>公开头部 MRI</h2>
            <span class="badge">真实样例 · {{ info.total }} 张</span>
            <p>W. R. B. Lionheart · 2015</p>
            <p><a href="https://doi.org/10.5281/zenodo.16956" target="_blank" rel="noopener noreferrer">Zenodo 16956</a> ·
              <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank" rel="noopener noreferrer">CC BY-SA 4.0</a></p>
            <p>选取 T1、T2 序列，移除原始文件头。</p>
          </template>
          <template v-else>
            <h2>本地检查</h2>
            <span class="sub">{{ [info.sex, info.age].filter(Boolean).join(' · ') || '未提供性别及年龄' }}</span>
          </template>
          <p v-if="info.date">{{ info.date.replace(/^(\d{4})(\d\d)(\d\d)$/, '$1-$2-$3') }}</p>
          <p v-if="!teaching">{{ info.description || '无检查描述' }}</p>
        </section>
        <section>
          <div class="block-title"><Icon name="layers"/>影像序列 <small>{{ study.series.length }}</small></div>
          <div class="stacks">
            <button v-for="(s,i) in study.series" :key="i" class="stack" :aria-pressed="active===i" @click="chooseSeries(i)">
              <Thumbnail v-if="s.slices[0].pixels" :stack="s" /><Icon v-else name="layers"/>
              <span><b>{{ s.name || '序列 ' + (s.number ?? i+1) }}</b><small>{{ s.modality }} · {{ s.slices.length }} 张</small></span>
            </button>
          </div>
        </section>
        <p v-if="saved && doctor" class="note">{{study.message}}</p>
        <p v-else-if="teaching" class="note">本样例仅用于阅片，不写入病例库。</p>
        <p v-else-if="!saved" class="note">可拖入同一次检查的多个文件。仅使用公开或已脱敏影像。</p>
      </aside>

      <main class="station">
        <div class="toolbar">
          <button v-for="t in tools" :key="t[0]" :aria-pressed="tool===t[0]" :title="t[2]" @click="tool=t[0]"><Icon :name="t[0]"/>{{t[1]}}</button>
          <button title="恢复初始灰度、缩放和平移" @click="reset"><Icon name="reset"/>重置</button>
        </div>
        <Viewport ref="viewport" :key="revision + '-' + active" :frame="frame" :stack="stack"
                  :index="index" :window="win" :marks="currentMarks" :tool="tool"
                  @slice="go" @window="adjust" @add="add" />
        <div class="scrub">
          <button aria-label="上一张" @click="go(index-1)" :disabled="index===0"><Icon name="prev"/></button>
          <span>{{ index+1 }} <em>/ {{ stack.slices.length }}</em></span>
          <button aria-label="下一张" @click="go(index+1)" :disabled="index===stack.slices.length-1"><Icon name="next"/></button>
          <input type="range" aria-label="切片序号" min="1" :max="stack.slices.length" :value="index+1" @input="go(+$event.target.value-1)" />
          <small v-if="frame.position!=null">{{ frame.position.toFixed(1) }} mm</small>
        </div>
      </main>

      <aside class="settings">
        <section class="levels">
          <div class="block-title"><Icon name="sliders"/>图像调节</div>
          <label>窗宽 <small>WW</small><input type="number" min="1" :max="bounds.maxWidth" step="any" :value="win.width" @change="change($event,'width')" /></label>
          <input type="range" min="1" :max="bounds.maxWidth" step="any" :value="win.width" aria-label="窗宽滑块" @input="change($event,'width')" />
          <label>窗位 <small>WL</small><input type="number" :min="bounds.minCenter" :max="bounds.maxCenter" step="any" :value="win.center" @change="change($event,'center')" /></label>
          <input type="range" :min="bounds.minCenter" :max="bounds.maxCenter" step="any" :value="win.center" aria-label="窗位滑块" @input="change($event,'center')" />
          <div class="presets"><button @click="manual=null">默认窗</button><button @click="manual=defaultWindow(stack,frame,true)">全灰度</button></div>
        </section>
        <section class="annotations">
          <div class="block-title"><Icon name="point"/>标注 <small>{{ marks.length }}</small></div>
          <div v-if="!marks.length" class="empty">
            <Icon name="ruler"/><b>暂无标注</b><span>选择测距或标记工具，在影像上操作。</span>
          </div>
          <div v-for="m in marks" :key="m.id" class="annotation">
            <button @click="jump(m)" :class="{here:m.slice===index && m.series===active}">
              <b>{{m.text}}</b><small>序列 {{m.series+1}} · 第 {{m.slice+1}} 张</small>
            </button>
            <button @click="remove(m.id)" :aria-label="'删除'+m.text" title="删除标注"><Icon name="trash"/></button>
          </div>
          <p class="note" v-if="marks.length">单击可定位。标注仅保留至本次阅片结束。</p>
        </section>
        <section class="details">
          <div class="pair">像素间距<span>{{ frame.spacing ? frame.spacing.join(' × ') + ' mm' : '未知 · 按像素测距' }}</span></div>
          <div class="pair">排序方式<span>{{ {geometry:'空间位置',instance:'序号（位置不全）',single:'单张影像'}[stack.order] }}</span></div>
        </section>
      </aside>
    </div>
    <div v-else class="welcome">
      <Icon name="layers"/>
      <h2>{{ busy ? '正在读取影像…' : saved || teaching ? '检查读取失败' : '打开 MRI 影像' }}</h2>
      <template v-if="!saved && !teaching && !busy">
        <p>选择检查文件夹，或拖入同一次检查的单帧灰度 DICOM 文件。</p>
        <TeachingLink/>
        <p>仅使用公开或已脱敏的影像。</p>
      </template>
    </div>
    <footer>
      <span v-if="saved && doctor">可阅片 · 暂不能分割</span>
      <span>{{ study ? hint + ' · 滚轮切换切片' : '仅在本机处理' }}</span>
      <span>仅供学习演示 · 不用于临床诊断</span>
    </footer>
    <div v-if="busy && study" class="veil" role="status">正在解析 DICOM…</div>
    <div v-if="dropped" class="veil drop" @dragleave="dropped=false">松开鼠标，导入一次检查</div>
  </div>
</template>
