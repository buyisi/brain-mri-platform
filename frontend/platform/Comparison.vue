<script setup>
import { computed } from 'vue'
import { number, score } from './api.js'
import { locationText } from './reportModels.js'

const props=defineProps({models:{type:Object,required:true}})
const rows=computed(()=>[props.models.two,props.models.primary])
const metrics=[['dice','Dice'],['iou','IoU'],['precision','精确率'],['recall','召回率']]
const scored=r=>r.reference_state==='scored' && Number.isFinite(r.dice) && Number.isFinite(r.iou)
const hasScores=computed(()=>rows.value.some(m=>scored(m.report)))
const calibrated=computed(()=>rows.value.every(m=>m.measurements))
const amount=n=>calibrated.value ? Number((n/1000).toFixed(3))+' mL' : number(n)+' 个体素'
function display(r,key) {
  if (!scored(r) || !Number.isFinite(r[key])) return '—'
  return ['dice','iou'].includes(key) ? score(r[key]) : (100*r[key]).toFixed(2)+'%'
}
function higher(r,other,key) {
  return scored(r) && scored(other) && Number.isFinite(other[key]) && Number.isFinite(r[key])
    && r[key]>other[key] && display(r,key)!==display(other,key)
}
const conclusion=computed(()=>{
  const [a,b]=rows.value.map(m=>m.report)
  const delta=Math.abs(a.foreground-b.foreground)
  const gap=(calibrated.value ? '预测体积' : '预测体素数')+(delta ? '相差 '+amount(delta) : '相同')
  if (scored(a) && scored(b)) {
    const diff=Number(score(a.dice))-Number(score(b.dice))
    return (diff ? (diff>0 ? '2D' : '2.5D')+' 与本次标注的 Dice 更高，差值为 '+Math.abs(diff).toFixed(4) :
      '本次两组 Dice 保留四位小数后相同')+'。两组'+gap+'。'
  }
  const reason=[a,b].some(r=>r.reference_state==='invalid') ? '参考标注未通过格式或空间校验，无法可靠评分。' :
    [a,b].some(r=>r.reference_state==='empty') ? '参考标注与其中一份预测均为空，该组重合度没有可用的分母。' :
    '本次检查缺少有效的参考标注（seg），无法判断哪份预测更准确。'
  return '两组'+gap+'。'+reason
})
</script>

<template>
  <section class="panel results" aria-label="双模型对比">
    <div class="flexline heading">
      <h2>同次检查 · 两组预测</h2>
      <span v-if="hasScores">对照同一份{{models.primary.report.reference_source==='seg'?' seg ':''}}标注 · 绿色为较高值</span>
    </div>
    <div class="matrix" :class="{scored:hasScores}">
      <div class="row headings">
        <span>模型</span><span>预测范围</span><span>大小 · mm</span><span>{{calibrated?'预测体积':'预测体素数'}}</span>
        <template v-if="hasScores"><span v-for="[key,name] in metrics" :key="key">{{name}}</span></template>
      </div>
      <div class="row" v-for="(m,i) in rows" :key="m.variant">
        <b>{{m.label}}</b>
        <span data-name="预测范围">{{locationText(m)}}</span>
        <span data-name="大小 · mm">{{m.measurements?.size_mm.join(' × ') || '缺少标尺'}}</span>
        <span :data-name="calibrated?'体积':'体素数'">{{amount(m.report.foreground)}}</span>
        <template v-if="hasScores">
          <span v-for="[key,name] in metrics" :key="key" :data-name="name"
            :class="{higher:higher(m.report,rows[1-i].report,key)}">{{display(m.report,key)}}</span>
        </template>
      </div>
    </div>
    <p>{{conclusion}}</p>
  </section>
</template>

<style scoped>
.results{padding:15px 20px;margin-bottom:16px}
.heading span,.headings span{color:var(--muted);font-size:13px}
.heading{margin-bottom:10px}
.row{display:grid;align-items:center;grid-template-columns:.6fr 2fr 1.4fr 1.2fr;gap:10px;padding:9px 0;border-bottom:1px solid var(--edge)}
.scored .row{grid-template-columns:.6fr 2fr 1.4fr 1.15fr repeat(4,.76fr)}
.higher{color:var(--aqua);font-weight:650}
.results p{margin:10px 0 0;color:#d0e1ed}
@media(max-width:960px){
  .matrix{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
  .matrix .row{display:flex;align-items:stretch;flex-direction:column;gap:7px;border-top:1px solid var(--edge)}
  .matrix .headings{display:none}
  .row span{display:flex;justify-content:space-between;gap:3px;flex-wrap:wrap}
  .row span::before{content:attr(data-name);color:var(--muted);font-weight:400;font-size:12px}
  .row b{font-size:16px}
}
@media(max-width:520px){
  .results{padding:12px}
  .row span{display:grid;gap:0;font-size:13px}
  .row span[data-name="预测范围"]{min-height:60px;align-content:start}
}
</style>
