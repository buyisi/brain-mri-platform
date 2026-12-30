<script setup>
import { computed, ref, watch } from 'vue'
import { number } from './api.js'
import { reportModels, locationText } from './reportModels.js'
import Surface from './Surface.vue'
import Findings from './Findings.vue'
import Comparison from './Comparison.vue'
import ReportSlice from './ReportSlice.vue'
import RegionPanel from './RegionPanel.vue'

const props=defineProps({report:Object,volume:Object,imageError:String})
const multi=computed(()=>props.volume?.multiclass)
const channel=ref(3),opacity=ref(65)
const allRegions=()=>({NCR:true,ED:true,ET:true})
const shown=ref(allRegions())
function toggleRegion(key) {shown.value={...shown.value,[key]:!shown.value[key]}}
const tabs=[['two','2D 报告'],['primary','2.5D 报告'],['compare','双模型对比']]
const view=ref('primary'),index=ref(0),diff=ref(false),seg=ref(false)
const models=computed(()=>reportModels(props.report,props.volume))
const dual=computed(()=>!!models.value.two)
const comparing=computed(()=>dual.value && view.value==='compare')
const active=computed(()=>view.value==='two' && dual.value ? models.value.two : models.value.primary)
const visible=computed(()=>comparing.value ?
  diff.value ? [models.value.difference] : [models.value.two,models.value.primary] : [active.value])
const metrics=computed(()=>active.value.measurements)
const frame=computed(()=>props.volume?.frame(index.value))
const sync={listeners:new Set(),pose:null}
const stages=new Map()
function register(key,stage) { if (stage) stages.set(key,stage); else stages.delete(key) }
watch(()=>props.volume,v=>{
  index.value=v?.peak??0
  view.value=v?.comparison ? 'compare' : 'primary'
  diff.value=seg.value=false
  sync.pose=null
  shown.value=allRegions()
  channel.value=v?.multiclass ? 1 : 3
  opacity.value=65
},{immediate:true})
function change(id) {
  if (id===view.value) return
  view.value=id
  diff.value=seg.value=false
}
const mostDifferent=computed(()=>{
  const v=props.volume
  const values=v?.comparison?.common?.map((n,i)=>v.counts[i]+v.comparison.counts[i]-2*n)
  return values && Math.max(...values)>0 ? values.indexOf(Math.max(...values)) : -1
})
function flash() {
  for (const stage of stages.values()) stage.flash(props.volume.z[index.value])
}
function select(i) { index.value=Number(i); flash() }
</script>

<template>
  <article :aria-label="multi?'多类别分割报告':'全肿瘤分割报告'">
    <div v-if="dual" class="tabs report-tabs" role="group" aria-label="选择分割报告">
      <button v-for="[id,name] in tabs" :key="id" :aria-pressed="view===id" @click="change(id)">{{name}}</button>
    </div>
    <Comparison v-if="comparing" :models="models"/>
    <Findings v-else-if="volume || imageError" :report="active.report" :measurements="metrics" :model-label="active.label"/>
    <div v-if="!volume && !imageError" class="panel placeholder" role="status">正在加载分割图…</div>
    <template v-if="volume">
      <RegionPanel v-if="multi" :volume="volume" :shown="shown" @toggle="toggleRegion"/>
      <div v-if="multi" class="flexline displaybar multibar">
        <div class="tabs" role="group" aria-label="切片序列">
          <button :aria-pressed="channel===1" @click="channel=1">T1ce</button>
          <button :aria-pressed="channel===3" @click="channel=3">FLAIR</button>
        </div>
        <div v-if="multi.reference==='available'" class="tabs" role="group" aria-label="切片分区来源">
          <button :aria-pressed="!seg" @click="seg=false">分区预测</button>
          <button :aria-pressed="seg" @click="seg=true">参考标注</button>
        </div>
        <label>叠加不透明度 <input type="range" min="0" max="100" v-model.number="opacity"> {{opacity}}%</label>
        <span v-if="seg">切片显示参考标注，3D 保留模型预测</span>
      </div>
      <div v-if="dual" class="flexline displaybar">
        <div class="actions" role="group" aria-label="切片显示">
          <button :aria-pressed="!diff && !seg" @click="diff=seg=false">{{comparing?'并排':'预测'}}</button>
          <button v-if="comparing" :aria-pressed="diff" @click="diff=true;seg=false">差异</button>
          <button v-if="volume.comparison.seg_counts" :aria-pressed="seg" @click="seg=true;diff=false">对照标注</button>
        </div>
        <button v-if="comparing && mostDifferent>=0" class="linkbtn" @click="select(mostDifferent)">差异最大层 · 第 {{volume.z[mostDifferent]+1}} 层</button>
        <button v-if="!comparing && active.report.foreground" class="linkbtn" @click="select(active.volume.peak)">最大预测层 · 第 {{active.report.peak_z+1}} 层</button>
      </div>
      <div v-if="diff" class="legend">
        <span>仅 2D {{number(models.regions?.Only2D)}} 体素</span>
        <span>仅 2.5D {{number(models.regions?.Only25D)}} 体素</span>
        <span>两者重叠 {{number(models.regions?.Overlap)}} 体素</span>
      </div>
      <div v-if="seg && !multi" class="legend">
        <span>漏分</span><span>多分</span><span>预测与标注重叠</span>仅切片对照标注，3D 保留模型预测
      </div>
      <div class="images" :class="{paired:visible.length===2}">
        <ReportSlice v-for="m in visible" :key="m.variant" :model="m" :frame="frame" :seg="seg"
          :shown="multi?shown:null" :channel="channel" :opacity="opacity"
          :level="volume.z[index]" :dual="visible.length===2" @flash="flash"/>
        <div class="slice panel">
          <span>第 {{volume.z[index]+1}} 层</span>
          <input type="range" min="0" :max="volume.z.length-1" :value="index" :disabled="volume.z.length===1"
            aria-label="报告切片" @input="select($event.target.value)" @click="flash">
          <output>{{index+1}} / {{volume.z.length}}</output>
        </div>
        <Surface v-for="m in visible" :key="'surface-'+m.variant" :ref="el=>register(m.variant,el)"
          :report="m.report" :volume="m.volume" :variant="m.variant" :label="m.label"
          :sync="sync" :shown="multi?shown:null" @choose="index=$event"/>
      </div>
      <dl v-if="!comparing" class="panel summary">
        <div><dt>预测肿瘤位置</dt><dd>{{locationText(active)}}</dd></div>
        <div><dt>大小 · 左右 × 前后 × 上下</dt><dd>{{metrics ? metrics.size_mm.join(' × ')+' mm' : '缺少空间标尺'}}</dd></div>
        <div><dt>预测肿瘤体积</dt><dd>{{metrics ? Number(metrics.volume_ml.toFixed(3))+' mL' : '缺少空间标尺'}}</dd></div>
      </dl>
      <p v-if="!metrics || (comparing && !models.two.measurements)" class="explain">缺少可核对的原图空间标尺，无法可靠换算毫米和毫升。请使用原始四序列 NIfTI 重新提交。</p>
    </template>
    <p class="advice"><b>就医提示</b>请携带原始 MRI 和本页结果，到影像科或神经专科就诊复核。AI 预测不能代替临床诊断。</p>
  </article>
</template>

<style scoped>
.platform .report-tabs{width:max-content;max-width:100%;margin:0 0 14px;gap:3px}
.displaybar{margin:12px 0}
.multibar{justify-content:flex-start;gap:10px 20px;flex-wrap:wrap;color:#b3ccdc;font-size:13px}
.multibar label{display:flex;align-items:center;gap:8px}
.multibar input{width:110px;cursor:pointer}
.displaybar .actions{gap:6px}
.displaybar button{padding:5px 12px}
.legend{display:flex;gap:8px 20px;flex-wrap:wrap;color:#bbd0df;margin-bottom:12px;font-size:13px}
.legend span:before{content:'';display:inline-block;width:10px;height:10px;margin-right:6px;border-radius:2px;background:#50b0ff}
.legend span:nth-child(2):before{background:#ffac41}
.legend span:nth-child(3):before{background:#3be5b2}
.images{--scan-height:clamp(300px,44vh,490px);display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 16px;margin-bottom:16px}
.images :deep(figcaption){min-height:46px}
.slice{display:flex;grid-column:1/-1;align-items:center;gap:14px;min-height:48px;padding:8px 16px;color:var(--muted);font-size:13px}
.images:not(.paired) .slice{grid-row:2}
.slice input{min-width:0;flex:1;cursor:pointer}
.slice output{min-width:68px;text-align:right}
.summary{display:grid;grid-template-columns:1.2fr 1fr .8fr;padding:18px 0;margin:16px 0}
.summary div{padding:0 24px}
.summary div+div{border-left:1px solid var(--edge)}
dt{color:var(--muted);font-size:13px}
dd{margin:3px 0 0;font-weight:600;font-size:clamp(16px,1.5vw,20px)}
.summary div:last-child dd{color:#ffad86}
.explain{margin-bottom:12px}
.advice{line-height:1.8}
.advice b{color:var(--ink);margin-right:12px}
@media(max-width:780px){
  .images,.summary{grid-template-columns:1fr}
  .images{--scan-height:clamp(230px,70vw,360px)}
  .summary{gap:10px;padding:14px 0}
  .summary div{display:flex;gap:6px;justify-content:space-between;align-items:center;flex-wrap:wrap;padding:0 14px}
  .summary div+div{border:0}
  dd{margin:0}
  .platform .report-tabs{display:flex;width:100%;flex-wrap:nowrap}
  .platform .report-tabs button{font-size:13px;flex:1;padding:7px 2px}
  .displaybar button{padding:6px 8px;font-size:13px}
  .slice{gap:7px;padding:7px 10px}
}
</style>
