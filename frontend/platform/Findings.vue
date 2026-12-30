<script setup>
import { computed } from 'vue'
import { number, score } from './api.js'

const props=defineProps({report:{type:Object,required:true}, measurements:Object, modelLabel:String})
// 持久报告使用平铺字段，独立推理返回本次任务的 reference。只接受当前检查的有效值。
const comparison=computed(()=>props.report.reference || props.report)
const state=computed(()=>comparison.value.reference_state ?? comparison.value.state)
const source=computed(()=>comparison.value.reference_source ?? comparison.value.source)
const valid=n=>Number.isFinite(n) && n>=0 && n<=1
const percent=n=>(100*n).toFixed(2)+'%'
const scored=computed(()=>state.value==='scored' && valid(comparison.value.dice) && valid(comparison.value.iou))
const description=computed(()=>{
  const r=props.report, m=props.measurements
  if (!r.foreground) return '本次分析了 '+r.total+' 层 MRI，模型未标出疑似肿瘤区域。这一结果不能排除异常，请结合原始影像复核。'
  const z=m?.z_range
  const range=z && (z[0]===z[1] ? '第 '+(z[0]+1)+' 层' : '第 '+(z[0]+1)+'–'+(z[1]+1)+' 层')
  const position=range ? '（'+m.side+'，'+range+'）' : ''
  const peak=Number.isInteger(r.peak_z) ? '第 '+(r.peak_z+1)+' 层的预测面积最大。' : ''
  const layers=Number.isInteger(r.positive_slices) ? '在其中 '+r.positive_slices+' 层' : ''
  const amount=m ? '估算总体积为 '+m.volume_ml+' mL。' : '预测区域共 '+number(r.foreground)+' 个体素。'
  return '本次分析了 '+r.total+' 层 MRI，模型'+layers+'标出了疑似肿瘤区域'+position+'。'+peak+amount
})
const reason=computed(()=>{
  switch (state.value) {
    case 'absent': return '本次检查没有随影像保存参考标注（seg），缺少可对照的范围，因此无法评估预测与标注的重合程度。可将同次检查的 seg 文件和四个序列一起重新提交。'
    case 'invalid': return '已收到参考标注，但其格式、标签值或空间网格未通过校验，无法可靠对照。请核对标注与四个序列是否属于同一次检查并已对齐。'
    case 'empty': return '已收到参考标注，标注和预测中均没有肿瘤体素，重合指标的分母为零，因此不计算评分。'
    default: return '这份报告没有完整、有效的对照结果，无法判断分割与参考标注的重合程度。'
  }
})
const coverage=computed(()=>{
  const r=comparison.value
  if (r.reference_voxels===0) return '参考标注没有标出肿瘤区域，模型标出的范围均在标注以外。召回率没有可用的分母。'
  if (props.report.foreground===0) return '参考标注存在肿瘤区域，模型没有覆盖这些区域。因预测为空，无法计算精确率。'
  if (!valid(r.precision) || !valid(r.recall)) return '两项指标均按整次检查计算，越接近 1，预测区域与标注越一致。'
  return '预测覆盖了参考标注的 '+percent(r.recall)+'，预测区域中有 '+percent(r.precision)+' 与标注重合。'
})
const difference=computed(()=>{
  const {reference_voxels:truth,overlap_voxels:tp}=comparison.value
  const pred=props.report.foreground
  if (![truth,tp,pred].every(Number.isInteger) || tp<0 || tp>Math.min(truth,pred)) return ''
  const amount=n=>props.measurements ? (n/1000).toFixed(3)+' mL' : number(n)+' 个体素'
  if (truth===pred && truth===tp) return '两者在本次检查中完全重合。'
  const gap=truth===pred ? '' : '预测总体积比标注'+(truth>pred?'小 ':'大 ')+amount(Math.abs(truth-pred))+'。'
  return '标注内未覆盖 '+amount(truth-tp)+'，标注外多预测 '+amount(pred-tp)+'。'+(props.measurements ? gap : '')
})
</script>

<template>
  <section class="findings" aria-label="本次预测结果">
    <h2>{{modelLabel ? modelLabel+' 预测结果' : '预测结果'}}</h2>
    <p>{{description}}</p>
    <section v-if="scored" class="comparison" aria-label="与参考标注对照">
      <h3>{{modelLabel==='多类别分割'?'全肿瘤 · ':''}}{{source==='seg' ? '与上传的 seg 标注对照' : '与参考标注对照'}}</h3>
      <dl>
        <div><dt>Dice · 重叠系数</dt><dd>{{score(comparison.dice)}}</dd></div>
        <div><dt>IoU · 交并比</dt><dd>{{score(comparison.iou)}}</dd></div>
        <div v-if="valid(comparison.precision)"><dt>精确率</dt><dd>{{percent(comparison.precision)}}</dd></div>
        <div v-if="valid(comparison.recall)"><dt>召回率</dt><dd>{{percent(comparison.recall)}}</dd></div>
      </dl>
      <p>{{coverage}}{{difference}}</p>
      <small>Dice 和 IoU 越接近 1，预测与标注越一致。以上指标仅针对本次全肿瘤分割，参考标注只用于预测后的对照。</small>
    </section>
    <p v-else class="reason">{{reason}}</p>
  </section>
</template>

<style scoped>
.findings{padding:18px 22px;border:1px solid #2b424f;border-radius:12px;background:#12212d;margin:0 0 16px}
.findings h2,.findings h3,.findings p,.findings dl,.findings dd{margin:0}
.findings h2{font-size:17px;color:#f1f8fd}
.findings p{color:#d3e4ef;line-height:1.8;margin-top:5px;font-size:14px}
.findings .reason,.findings small{color:#a6bdcd;font-size:13px}
.comparison{margin-top:14px;border-top:1px solid #2b424f;padding-top:12px}
.comparison h3{font-weight:600;font-size:14px;color:#cbdfe9}
.comparison dl{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;padding:12px 0 4px}
.comparison dt{color:#aec8d9;font-size:13px}
.comparison dd{font-size:22px;color:#70e2ce;font-weight:600;line-height:1.35}
@media(max-width:620px){.findings{padding:14px}.comparison dl{grid-template-columns:1fr 1fr}.comparison dd{font-size:19px}}
</style>
