<script setup>
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import { request, decode, draw } from './viewer/inference.js'
import { identify, verifySelection } from './platform/import.js'
import { api, sendScan } from './platform/api.js'
import Icon from './viewer/Icon.vue'
import Findings from './platform/Findings.vue'

const props = defineProps({ integrated:Boolean })
const alias = ref('')
const choice = ref('2d')
const algorithms = [
  ['2d','2D','逐层分割，适合单张切片或完整检查。'],
  ['25d','2.5D','同时读取上一层、当前层和下一层，预测当前层。请上传连续切片。'],
  ['multiclass','多类别分割','区分坏死核心、水肿或浸润区、增强肿瘤。上传同次检查的 GLI seg 可查看各分区评分。'],
  ['compare','双模型对比','保存两份分割结果，可分别查看报告、同步对照切片和 3D 模型。']
]
let modelRequest
function getModel() {
  return modelRequest ??= request('/info', {signal:task.signal}).then(info => {
    model.value = info
    return info
  }).catch(e => { modelRequest = null; throw e })
}
const modes = ['T1', 'T1ce', 'T2', 'FLAIR']
const model = ref(null), job = ref(null), selected = shallowRef(null)
const available = computed(() => algorithms.filter(([id]) => id==='2d' || model.value?.modes?.includes(id)))
const folder = ref(), dragging = ref(false)
const channel = ref(3), opacity = ref(65), visible = ref(true)
const upload = ref(), original = ref(), overlay = ref(), frame = shallowRef(null)
const busy = ref(false), error = ref(''), phase = ref(''), index = ref(0)
const complete = computed(() => job.value?.state === 'succeeded')
const pending = computed(() => complete.value && index.value !== frame.value?.index)
const task = new AbortController()
let frameRequest, timer, generation = 0

function explain(e) {
  if (e.name === 'AbortError') return
  error.value = e instanceof TypeError ? '无法连接服务，请确认启动窗口仍在运行。' : e.message
}

async function demo() {
  if (busy.value) return
  busy.value = true
  phase.value = '正在新建 BraTS 示例病例…'
  error.value = ''
  const {signal} = task
  let item
  try {
    const health = await fetch('/model/health', {cache:'no-store', signal})
    if (!health.ok) throw Error('模型服务未启动。仍可正常阅片和查看历史结果。')
    item = await api('/cases','POST',{alias:'BraTS 示例 · '+new Date().toTimeString().slice(0,8),notes:'公开测试样本 · '+algorithms.find(([id])=>id===choice.value)[1]})
    const url = await sendScan(item.id, null, choice.value)
    if (!signal.aborted) location.hash = choice.value==='multiclass' ? url.replace('#viewer/','#report/') : url
  } catch (e) {
    explain(e)
    if (item) error.value += ' 示例病例已新建，请在病例列表查看。'
  } finally { busy.value = false }
}

async function run() {
  const item = selected.value
  if (busy.value || !item) return
  busy.value = true
  error.value = ''
  phase.value = '正在校验输入…'
  const { signal } = task
  try {
    await verifySelection(item)
    if (signal.aborted) return
    phase.value = '正在连接模型服务…'
    await getModel()
    if (choice.value !== '2d' && !model.value.modes?.includes(choice.value))
      throw Error('所选模型未就绪，请检查服务或选择 2D。')
    const brats = item.kind === 'brats'
    if (!brats && item.files[0].size > model.value.max_bytes) {
      throw new Error('请选择 48 MiB 以内的非空 NPZ 或 NPY 文件。')
    }
    let body = item.files[0]
    if (brats) {
      body = new FormData()
      // 已校验同一次检查。seg 随四序列提交，模型只读取 images，预测完成后才能对照。
      for (const file of item.files) body.append('files', file, file.name)
    }
    if (props.integrated) {
      phase.value = brats ? '正在校验空间配准并存入病例库…' : '正在保存检查…'
      const form = brats ? body : new FormData()
      if (!brats) form.append('files', body, body.name)
      form.append('alias', alias.value.trim())
      if (choice.value !== '2d') form.append('mode', choice.value)
      const res = await fetch('/api/cases/ai', {method:'POST', body:form, signal})
      const ticket = await res.json().catch(() => null)
      if (res.status === 404 || res.status === 405) throw Error('当前后端版本不支持分割入库，请用 step8.cmd 或 step11.cmd 重启平台。')
      if (!res.ok || !ticket?.case_id || !ticket?.scan_id) throw Error(ticket?.message || '检查未能入库，请检查后台服务。')
      if (!signal.aborted) location.hash = '#report/'+ticket.case_id+'/'+ticket.scan_id
      return
    }
    phase.value = brats ? '正在预处理四个序列…' : '正在提交影像…'
    const start = await request(brats ? '/brats' : '/jobs', {
      method:'POST', body, signal,
      headers:brats ? {} : {'Content-Type':'application/octet-stream'}
    })
    phase.value = '任务已提交，等待推理…'
    const deadline = Date.now() + 300000
    while (!signal.aborted) {
      if (Date.now() > deadline) throw new Error('等待推理超时，请检查模型服务。')
      const status = await request('/jobs/' + start.id, { signal })
      if (status.id !== start.id) throw new Error('任务编号不匹配。')
      job.value = status
      if (status.state === 'failed') throw new Error(status.message)
      if (status.state === 'succeeded') {
        go(status.peak)
        break
      }
      if (status.total) phase.value = '正在分割 ' + status.completed + ' / ' + status.total + ' 层'
      await new Promise(resolve => setTimeout(resolve, 250))
    }
  } catch (e) { explain(e) }
  finally { busy.value = false }
}

function clear() {
  generation++
  alias.value = ''
  clearTimeout(timer)
  frameRequest?.abort()
  frame.value = job.value = selected.value = null
  if (!props.integrated) { modelRequest = null; model.value = null }
  error.value = ''
  visible.value = true
  opacity.value = 65
  channel.value = 3
}

function choose(list) {
  dragging.value = false
  if (busy.value || !list.length) return
  clear()
  try {
    const item = identify(list)
    if (item.kind === 'dicom') throw Error('DICOM 请从「MRI 阅片」打开。AI 分割需要四序列 NIfTI 或预处理数组。')
    selected.value = item
    if (item.kind === 'brats') alias.value = item.title.slice(0,64)
  } catch (e) { explain(e) }
}

// 快速滚动时只显示最后请求的层，先前任务的响应不得写入当前画布。
function go(value) {
  if (!complete.value) return
  index.value = Math.max(0, Math.min(job.value.total - 1, value))
  const i = index.value, id = job.value.id, token = ++generation
  clearTimeout(timer)
  frameRequest?.abort()
  error.value = ''
  timer = setTimeout(async () => {
    const ctl = frameRequest = new AbortController()
    try {
      const data = await request('/jobs/' + id + '/slices/' + i, { signal: ctl.signal })
      if (token === generation) frame.value = decode(data, id, i, model.value.size)
    } catch (e) {
      if (token === generation) explain(e)
    }
  }, 35)
}

watch([frame,channel,opacity,visible], () => {
  if (!frame.value || !original.value || !overlay.value) return
  draw(original.value, frame.value, channel.value, 0)
  draw(overlay.value, frame.value, channel.value, visible.value ? opacity.value : 0)
}, { flush:'post' })

async function download() {
  try {
    const blob = await request('/jobs/' + job.value.id + '/mask', { signal:task.signal })
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = 'prediction.npz'
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1500)
  } catch (e) { explain(e) }
}

function key(e) {
  if (!complete.value || e.target.matches('input,button')) return
  if (['ArrowLeft','ArrowRight'].includes(e.key)) go(index.value + (e.key === 'ArrowLeft' ? -1 : 1))
}
onMounted(() => {
  if (props.integrated) getModel().catch(() => {}) // 服务启动中时允许在提交时重新连接
  window.addEventListener('keydown', key)
})
onBeforeUnmount(() => {
  generation++
  task.abort()
  frameRequest?.abort()
  clearTimeout(timer)
  window.removeEventListener('keydown', key)
})
</script>

<template>
  <div class="inference" :class="{embedded:integrated}">
    <header v-if="!integrated"><div class="bar">
      <img src="/mark.svg" alt="" width="32" height="32" />
      <h1>脑部 MRI</h1>
      <nav aria-label="工作区">
        <a href="#mri"><Icon name="scan"/>MRI 阅片</a>
        <a href="#ai" aria-current="page"><Icon name="pulse"/>AI 分割</a>
      </nav>
    </div></header>
    <div class="ai-body">
      <section v-if="complete" class="line source">
        <div>
          <h2>{{selected.title}}</h2>
          <small v-if="model">{{model.model}} · 第 {{model.epoch}} 轮 · 阈值 {{model.threshold.toFixed(2)}} · {{model.device.toUpperCase()}}</small>
        </div>
        <button :disabled="busy" @click="clear"><Icon name="upload"/>新建分割</button>
      </section>
      <p v-if="error && complete" role="alert" class="error">{{error}}</p>
      <section class="wait" v-if="busy" aria-live="polite">
        <b>{{phase}}</b><progress :max="job?.total || 1" :value="job?.total ? job.completed : undefined"></progress>
      </section>
      <section v-else-if="!complete" class="import-ai">
        <div class="line">
          <h2>脑肿瘤 AI 分割</h2>
          <button v-if="integrated && !selected" class="linkbtn" @click="demo" aria-label="运行 BraTS 示例并入库"><Icon name="demo"/>运行 BraTS 示例并入库</button>
        </div>
        <p>选择同一检查的 T1、T1ce、T2、FLAIR。可附带 seg 标注，自动对照分割结果。</p>
        <div v-if="integrated && available.length>1" class="algorithm">
          <div class="row" role="group" aria-label="分割模型">
            <button v-for="[id,name] in available" :key="id" :aria-pressed="choice===id"
              :aria-label="name" @click="choice=id">{{name}}</button>
          </div>
          <p aria-live="polite">{{algorithms.find(a=>a[0]===choice)[2]}}</p>
        </div>
        <input ref="upload" type="file" aria-label="选择分割文件" accept=".npz,.npy,.nii,.nii.gz,.gz" multiple hidden
               @change="choose($event.target.files);$event.target.value=''">
        <input ref="folder" type="file" aria-label="选择 BraTS 文件夹" webkitdirectory multiple hidden
               @change="choose($event.target.files);$event.target.value=''">
        <div class="drop" :class="{dragging}" @dragover.prevent="dragging=true" @dragleave.self="dragging=false"
             @drop.prevent="choose($event.dataTransfer.files)">
          <Icon :name="selected ? 'layers' : 'upload'"/>
          <h3>{{ selected?.title || '拖入四序列影像或一份数组文件' }}</h3>
          <p role="status">{{selected?.detail || 'BraTS GLI · NIfTI　/　NPZ · NPY'}}</p>
          <div class="row">
            <button @click="folder.click()"><Icon name="open"/>选择 BraTS 文件夹</button>
            <button class="file-link" @click="upload.click()">{{selected?'重新选择文件':'选择文件'}}</button>
          </div>
        </div>
        <p v-if="error" role="alert" class="error">{{error}}</p>
        <div class="line launch">
          <label v-if="integrated" class="case-name">脱敏病例别名
            <input type="text" maxlength="64" placeholder="留空自动编号" v-model.trim="alias">
          </label>
          <small v-else>独立推理模式 · 临时保存</small>
          <button class="primary" :disabled="!selected" @click="run" aria-label="开始 AI 分割"><Icon name="pulse"/>{{integrated ? "分割并存入病例库" : "开始 AI 分割"}}</button>
        </div>
        <details>
          <summary>文件格式与大小要求</summary>
          <div class="formats">
            <div><b>BraTS GLI 文件夹</b><p>选择同一前缀的 t1n、t1c、t2w、t2f，支持 .nii 和 .nii.gz。<template v-if="integrated">标准 1 mm 网格可重建 3D。</template></p></div>
            <div><b>预处理数组</b><p>按 T1、T1ce、T2、FLAIR 排列的 float32 数组。每层 224 × 224，最多 192 层、48 MiB。<template v-if="integrated">缺少空间信息时仅提供 2D 结果。</template></p></div>
          </div>
        </details>
      </section>
      <template v-else>
        <Findings :report="job"/>
        <section class="line results">
          <div class="row"><span class="tag">推理完成</span><span>{{job.total}} 层</span>
            <span>预测前景 <b>{{job.foreground.toLocaleString()}}</b> 体素</span><span>{{job.seconds.toFixed(2)}} 秒</span>
          </div>
          <div class="row modes">
            <button v-for="(mode,k) in modes" :key="mode" :aria-pressed="channel===k" @click="channel=k">{{mode}}</button>
          </div>
        </section>
        <section class="scans" @wheel.prevent="go(index + Math.sign($event.deltaY))">
          <figure><figcaption>{{modes[channel]}} 灰度图 <small>{{model.size}} × {{model.size}}</small></figcaption>
            <canvas ref="original" aria-label="MRI 灰度影像" :style="{visibility:pending?'hidden':'visible'}"></canvas></figure>
          <figure><figcaption><span class="pred">全肿瘤预测</span>
            <small v-if="!pending">{{frame?.foreground.toLocaleString()}} 个预测像素</small></figcaption>
            <canvas ref="overlay" aria-label="模型预测叠加" :style="{visibility:pending?'hidden':'visible'}"></canvas></figure>
          <span v-if="pending" class="loading">{{error ? '本层暂不可用' : '正在读取切片…'}}</span>
        </section>
        <section class="controls">
          <div class="row scrub">
            <button aria-label="上一层" :disabled="index===0" @click="go(index-1)">‹</button>
            <output>{{index+1}} / {{job.total}}</output>
            <button aria-label="下一层" :disabled="index===job.total-1" @click="go(index+1)">›</button>
            <input aria-label="切片序号" type="range" min="0" :max="job.total-1" :value="index" :disabled="job.total===1" @input="go(+$event.target.value)">
            <small>{{pending ? '…' : 'Z = '+frame?.z}}</small>
            <button @click="go(job.peak)">{{job.foreground ? '最大预测层' : '中间层'}}</button>
          </div>
          <div class="line options">
            <div class="row">
              <label><input type="checkbox" v-model="visible"> 显示预测</label>
              <label>不透明度 <input type="range" min="0" max="100" v-model.number="opacity" :disabled="!visible"> {{opacity}}%</label>
            </div>
            <button @click="download">下载掩码 NPZ</button>
          </div>
        </section>
      </template>
      <footer v-if="complete || !integrated">
        <p v-if="complete">橙色为模型预测。离开前请下载掩码，服务仅保留最近 3 份结果，15 分钟后过期。</p>
        <p v-if="!integrated">仅使用已获授权的公开或脱敏影像。仅供教学与研究，不用于临床诊断。</p>
      </footer>
    </div>
  </div>
</template>

<style scoped>
.inference{background:#0b141d;color:var(--ink);min-height:100dvh;font-size:15px;line-height:1.5;color-scheme:dark;font-variant-numeric:tabular-nums}
.inference.embedded{min-height:0;background:transparent}
.ai-body,.bar{width:min(1100px,94%);margin:auto}.embedded .ai-body{width:100%}header{border-bottom:1px solid var(--line);background:#11202a}
.bar,.row,.line,button,a,figcaption,label{display:flex;align-items:center;gap:10px}
.line,figcaption{justify-content:space-between}.row,.line,.bar{flex-wrap:wrap}
.bar{min-height:68px}.bar a{color:#bfd0df;text-decoration:none;padding:10px 3px;border-bottom:2px solid transparent}
nav{display:flex;align-self:stretch;margin-left:24px;gap:24px}
.bar a:hover,.bar a[aria-current]{color:var(--aqua);border-color:var(--aqua)}
.import-ai{max-width:800px;margin:clamp(20px,4vh,36px) auto 0}
.import-ai h2{font-size:25px;margin-bottom:6px}
.import-ai p:not(.error){color:#a5baca;font-size:14px;line-height:1.8}
.drop{background:#10222d;border:1px dashed #416274;border-radius:14px;text-align:center;padding:clamp(22px,4vh,40px) 15px;margin:24px 0 16px}
.algorithm{margin-top:18px}
.algorithm .row{display:inline-flex;max-width:100%;flex-wrap:wrap;border-radius:10px;padding:4px;background:#0a141d;border:1px solid var(--line);gap:3px}
.algorithm button{font-size:14px;padding:6px 18px;border-color:transparent;background:transparent;color:#a5baca}
.algorithm button[aria-pressed=true]{color:#a6f6e9;background:#163c40;border-color:#296062}
.algorithm p{margin:7px 0 0}
.algorithm ~ .drop{margin-top:14px}
@media(max-width:580px){.algorithm .row{display:grid;grid-template-columns:1fr 1fr}.algorithm button{padding:8px 4px}}
.drop.dragging{background:var(--active);border-color:var(--aqua)}
.drop>svg{width:34px;height:34px;color:var(--aqua)}
.drop h3{margin:14px 0 5px;font-size:18px;overflow-wrap:anywhere}
.drop .row{margin-top:24px;justify-content:center;flex-wrap:wrap}
.case-name{flex:1;max-width:370px;display:flex;gap:12px;align-items:center;color:#aec5d4;white-space:nowrap}
.case-name input{min-width:0;margin:0!important}
.launch button{padding:10px 20px}
.import-ai details{margin-top:22px;border-top:1px solid var(--line);padding-top:14px}
.import-ai summary{cursor:pointer;font-size:14px;color:#adc1d0}
.import-ai .file-link,.import-ai .file-link:hover{border-color:transparent;background:none;color:var(--aqua);padding-inline:4px}
.import-ai .file-link:hover,.import-ai summary:hover{color:#a9fff1}
.formats{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px;margin-top:14px}
.formats p{margin-top:7px}
.wait{margin-top:32px}
.import-ai~footer{text-align:center}
@media(max-width:680px){nav{margin:auto;gap:10px}.bar{padding:8px 0}.formats{grid-template-columns:1fr}.bar a{gap:4px}.bar nav svg{display:none}}
h1,h2,figure{margin:0}h1{font-size:20px}h2{font-size:18px;overflow-wrap:anywhere}
.source{padding:20px 0 15px}.source>div:first-child{min-width:0}.ai-body{padding-bottom:20px}
button{cursor:pointer;font-size:14px;border-radius:7px;padding:8px 13px;border:1px solid #395161;background:#182936;color:var(--ink)}
button:enabled:hover,button[aria-pressed=true]{border-color:var(--aqua);color:var(--aqua);background:#18413e}
button.primary{color:#092d31;background:var(--aqua);border-color:var(--aqua);font-weight:600}
:deep(svg){width:17px;height:17px}
small,footer{color:#adc1d0;font-size:13px}
.results{border-top:1px solid var(--line);padding:12px 0;color:#bcd0dc;font-size:14px}
.results b,.tag{color:var(--aqua)}.tag{background:#163a39;border-radius:5px;padding:4px 9px}
.scans{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;position:relative}
figure,.controls,.wait{border:1px solid var(--line);background:#14232e;border-radius:11px;overflow:hidden}
figure{background:black}figcaption{background:#162631;padding:10px 15px;font-size:14px}
canvas{width:100%;height:clamp(260px,48vh,480px);object-fit:contain;display:block;image-rendering:pixelated}
.pred{color:#ffbf73}.pred:before{content:"";display:inline-block;width:11px;height:11px;border-radius:3px;background:#ffac41;margin-right:7px}
.controls{padding:12px 16px;margin:12px 0;font-size:14px}
input,progress{accent-color:var(--aqua)}input{cursor:pointer}
.scrub input{flex:1;min-width:100px}.scrub small{min-width:52px}.scrub button{padding:5px 11px}.scrub output{min-width:74px;text-align:center}
.options{border-top:1px solid var(--line);margin-top:10px;padding-top:10px}
.wait{min-height:320px;display:grid;align-content:center;justify-items:center;gap:18px}.wait progress{width:min(420px,85%)}
.loading{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);padding:8px;background:#13232f;border-radius:8px}
.error{background:#4d2933;color:#ffbfcc;padding:12px 15px;border-radius:7px;margin-bottom:10px}
footer{margin-top:14px}
@media(max-width:680px){.inference{font-size:14px}.scans{grid-template-columns:1fr}.bar{gap:6px}h1{font-size:17px}.bar a{font-size:12px}.bar img{width:24px;height:24px}.row{gap:6px}.controls{padding:10px}.scrub input{order:6;flex-basis:100%}button{padding:7px 9px}canvas{height:clamp(245px,40vh,340px)}}
</style>
