<script setup>
import { computed } from 'vue'
import { number, score } from './api.js'
import { subregions } from '../viewer/inference.js'

const props=defineProps({volume:Object,shown:Object})
defineEmits(['toggle'])
const multi=computed(()=>props.volume.multiclass)
const regions=computed(()=>multi.value.regions)
function amount(r) {
  return props.volume.measurements ? (r.voxels/1000).toFixed(3)+' mL' : number(r.voxels)+' 体素'
}
function overlap(r) {
  return r.state==='scored' ? 'Dice '+score(r.dice)+' · IoU '+score(r.iou) : '预测和标注均为空，未评分'
}
</script>

<template>
  <section class="panel regions" aria-label="肿瘤分区">
    <header class="flexline"><h3>分区预测</h3><span>勾选分区，同步显示切片和 3D 中的对应区域</span></header>
    <div class="regions-grid">
      <label v-for="r in subregions" :key="r.key" :class="{hiddenRegion:!shown[r.key]}"
          :style="{'--region':'rgb('+r.rgb.join(',')+')'}">
        <span><input type="checkbox" :checked="shown[r.key]" @change="$emit('toggle',r.key)">{{r.name}} · {{r.key}}</span>
        <b>{{amount(regions[r.key])}}</b>
        <template v-if="multi.reference==='available'">
          <small>{{overlap(regions[r.key])}}</small>
          <small v-if="regions[r.key].reference_voxels===0">参考标注没有此分区，模型额外标出 {{number(regions[r.key].voxels)}} 个体素。</small>
          <small v-else-if="regions[r.key].reference_voxels && !regions[r.key].voxels">参考标注有此分区，模型未检出。</small>
        </template>
      </label>
    </div>
    <div class="core">
      <span>肿瘤核心 TC（坏死核心 + 增强肿瘤）</span>
      <b>{{amount(regions.TC)}}</b>
      <span v-if="multi.reference==='available'">{{overlap(regions.TC)}}</span>
      <span v-else-if="multi.reference==='binary'">参考掩码仅含全肿瘤范围，无法计算各分区评分。</span>
      <span v-else-if="multi.reference==='invalid'">参考分区未通过校验，无法逐区对照。</span>
    </div>
  </section>
</template>
<style scoped>
.regions{padding:15px 20px;color:#adc4d4;font-size:13px}
.regions h3{margin:0;color:#e3f0f8;font-size:15px}
.regions-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0}
.regions-grid label{display:flex;align-items:center;flex-wrap:wrap;gap:5px 12px;padding:11px 14px;cursor:pointer;border:1px solid var(--edge);border-radius:8px;background:#0c1a24}
.regions-grid label:hover,.regions-grid label:focus-within{border-color:var(--region)}
.regions-grid label span{display:flex;align-items:center;gap:8px;color:var(--region);font-size:14px;font-weight:600}
.regions-grid input{margin:0;accent-color:var(--region);cursor:pointer;width:15px;height:15px}
.regions-grid label.hiddenRegion span{color:var(--muted)}
.regions-grid b{font-size:17px;margin-left:auto}
.regions-grid small{width:100%;font-size:13px}
.regions b{color:#eaf5ff;font-variant-numeric:tabular-nums}
.core{display:flex;align-items:center;flex-wrap:wrap;gap:4px 12px}
@media(max-width:840px){.regions{padding:12px}.regions-grid{grid-template-columns:1fr;gap:6px}.regions-grid label{padding:8px 10px}}
</style>
