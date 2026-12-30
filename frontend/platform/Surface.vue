<script setup>
import { onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { scanURL } from './api.js'

const props=defineProps({report:Object,volume:Object,variant:{type:String,default:'primary'},label:String,sync:Object,shown:Object})
const emit=defineEmits(['choose'])
const canvas=ref(), state=ref('loading'), brain=ref(true), tumor=ref(true)
const lifetime=new AbortController()
const overlap=ref(true)
let model,timer
function fail() {
  state.value='failed'
  model=null
  lifetime.abort()
}
onMounted(async()=>{
  const {report,volume}=props
  if (!volume.pair) return fail()
  const {signal}=lifetime
  timer=setTimeout(fail,60000)
  try {
    async function loadBytes() {
      if (volume.glb) return volume.glb // 本地导出的独立报告也必须通过 parseModel 的同源校验
      const res=await fetch('/api'+scanURL(report.case_id,report.scan_id)+'/surface?variant='+props.variant,{cache:'no-store',signal})
      if (!res.ok || !res.headers.get('content-type')?.startsWith('model/gltf-binary')) throw Error()
      return res.arrayBuffer()
    }
    const [mod,bytes]=await Promise.all([import('./surface.js'),loadBytes()])
    if (signal.aborted) return
    model=await mod.mountModel(canvas.value,bytes,report,volume,i=>emit('choose',i),signal,props.variant,props.sync)
    if (!signal.aborted) { updateVisibility(); state.value='ready' }
  } catch { if (!signal.aborted) fail() }
  finally {clearTimeout(timer)}
})
function updateVisibility(){model?.show(brain.value,tumor.value,overlap.value,props.shown)}
watch([brain,tumor,overlap,()=>props.shown],updateVisibility,{deep:true})
onBeforeUnmount(()=>{ clearTimeout(timer); lifetime.abort() })
defineExpose({flash:z=>model?.flash(z)})
</script>

<template>
  <div v-if="state==='failed'" class="panel no-model" role="status">3D 生成失败，请查看 2D 结果</div>
  <figure v-else class="panel">
    <figcaption class="flexline"><b>{{label ? label+' · ' : ''}}3D 表面重建</b>
      <div class="actions" v-if="state==='ready'">
        <label><input type="checkbox" v-model="brain">脑表面</label>
        <label v-if="report.foreground && !volume.multiclass"><input type="checkbox" v-model="tumor">{{variant==='difference'?'分割区域':'肿瘤'}}</label>
        <label v-if="variant==='difference' && volume.regions?.Overlap"><input type="checkbox" v-model="overlap" :disabled="!tumor">重叠区</label>
      </div>
    </figcaption>
    <div class="model-stage">
      <canvas ref="canvas" :aria-label="(label ? label+' ' : '')+'脑与肿瘤三维模型'" @webglcontextlost.prevent="fail"></canvas>
      <small v-if="state==='loading'" role="status">正在加载 3D 模型…</small>
    </div>
    <div class="model-help">拖动旋转 · 滚轮缩放 · 右键平移<template v-if="report.foreground"> · 点击肿瘤定位切片</template></div>
  </figure>
</template>
<style scoped>
.model-stage,.no-model{display:grid;place-items:center;position:relative}
.no-model{min-height:180px;color:var(--muted)}
.model-stage{background:radial-gradient(ellipse at center,#192f49,#060f1b 77%)}
.model-stage small{position:absolute}
.platform .model-stage canvas{height:var(--scan-height);width:100%;min-width:0;background:transparent;image-rendering:auto}
.model-help{display:grid;place-items:center;text-align:center;min-height:52px;padding:6px 12px;color:var(--muted);font-size:13px}
label{display:flex;align-items:center;gap:5px;cursor:pointer;color:#a7d3ff;font-size:13px}
label+label{color:#ff9873}
label:nth-child(3){color:#71e7c0}
label:nth-child(3) input{accent-color:#54dfaf}
input{margin:0;width:15px;height:15px;accent-color:#78baff}
label+label input{accent-color:#ff7448}
</style>
