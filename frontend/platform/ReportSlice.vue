<script setup>
import { ref, watchPostEffect } from 'vue'
import { draw } from '../viewer/inference.js'
const props=defineProps({model:Object,frame:Object,level:Number,seg:Boolean,dual:Boolean,shown:Object,channel:{type:Number,default:3},opacity:{type:Number,default:60}})
const emit=defineEmits(['flash'])
const canvas=ref(),problem=ref('')
watchPostEffect(()=>{
  if (!canvas.value || !props.frame) return
  try {
    const variant=props.model.variant
    const alpha=props.frame.labels ? props.opacity : variant==='difference' || props.seg ? 84 : 60
    draw(canvas.value,props.frame,props.channel,alpha,variant,props.seg,props.shown)
    problem.value=''
  } catch(e) {canvas.value.width=0; problem.value=e.message}
})
</script>
<template>
  <figure class="panel">
    <figcaption class="flexline">
      <b>{{frame?.labels ? (seg?'参考标注':'分区预测') : model.variant==='difference'?'预测差异':model.label+' 分割图'}} · {{channel===1?'T1ce':'FLAIR'}}</b>
      <span>第 {{level+1}} 层</span>
    </figcaption>
    <canvas ref="canvas" tabindex="0" role="button" :aria-label="dual ? model.label+' 报告结果图' : '报告结果图'"
      title="点击在 3D 中高亮此层" @click="emit('flash')" @keydown.enter.prevent="emit('flash')" @keydown.space.prevent="emit('flash')"></canvas>
    <p v-if="problem" role="alert">{{problem}}</p>
    <slot/>
  </figure>
</template>
<style scoped>
.platform canvas{height:var(--scan-height);cursor:crosshair}
</style>
