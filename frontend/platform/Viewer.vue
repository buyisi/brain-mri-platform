<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watchPostEffect } from 'vue'
import Icon from '../viewer/Icon.vue'
import { draw, subregions } from '../viewer/inference.js'
import { number } from './api.js'

const props = defineProps({volume:Object, report:Object, active:Boolean})
const modes = ['T1','T1ce','T2','FLAIR']
const index = ref(props.volume.peak), channel = ref(3), visible = ref(true), opacity = ref(60)
const left = ref(), right = ref(), problem = ref('')
const last = props.volume.z.length-1
const current = computed(() => props.volume.frame(index.value))
function step(delta) { index.value = Math.min(last,Math.max(0,index.value + delta)) }
function key(event) {
  if (!props.active || event.target.matches('input,select,textarea,button') || event.altKey || event.ctrlKey) return
  const direction = {ArrowLeft:-1,ArrowUp:-1,ArrowRight:1,ArrowDown:1}[event.key]
  if (direction) { event.preventDefault(); step(direction) }
}
onMounted(() => window.addEventListener('keydown',key))
onBeforeUnmount(() => window.removeEventListener('keydown',key))
// 两个画布始终引用同一帧。切换模态只改变底图，不改变模型输出。
watchPostEffect(() => {
  if (!left.value || !right.value) return
  try {
    draw(left.value,current.value,channel.value,props.volume.comparison && visible.value ? opacity.value : 0,
      props.volume.comparison ? '2d' : 'primary')
    draw(right.value,current.value,channel.value,visible.value ? opacity.value : 0)
    problem.value = ''
  } catch (e) {
    left.value.width = right.value.width = 0
    problem.value = e.message
  }
})
</script>
<template>
  <div class="film">
    <div class="flexline toolsline">
      <div class="actions">
        <button v-for="(name,i) in modes" :key="name" :aria-pressed="channel===i" @click="channel=i">{{name}}</button>
      </div>
      <div class="actions">
        <label><input type="checkbox" v-model="visible" aria-label="显示 AI 分割">显示 AI 分割</label>
        <label>不透明度 <input type="range" min="0" max="100" v-model.number="opacity" :disabled="!visible" aria-label="分割不透明度">
          <output>{{opacity}}%</output></label>
      </div>
    </div>
    <div v-if="volume.multiclass" class="actions">
      <span v-for="r in subregions" :key="r.key" :style="{color:'rgb('+r.rgb.join(',')+')'}">■ {{r.name}}</span>
    </div>
    <p v-if="problem" class="notice" role="alert">{{problem}}</p>
    <div class="frames" @wheel.prevent="step(Math.sign($event.deltaY))">
      <figure class="panel"><figcaption class="flexline"><b>{{modes[channel]}} {{volume.comparison && visible && opacity ? '· 2D 分割' : '灰度图'}}</b><span>Z = {{volume.z[index]}}</span></figcaption>
        <canvas ref="left" aria-label="MRI 灰度影像"></canvas>
      </figure>
      <figure class="panel"><figcaption class="flexline"><b class="pred">{{visible && opacity ? (volume.comparison ? '2.5D 分割' : volume.multiclass ? '多类别分割' : 'AI 分割叠加') : '已隐藏分割'}}</b>
        <span>{{number(volume.counts[index])}} 预测像素</span></figcaption>
        <canvas ref="right" aria-label="AI 分割叠加"></canvas>
      </figure>
    </div>
    <div class="panel scrubber">
      <div class="actions">
        <button aria-label="上一层" :disabled="!index" @click="step(-1)"><Icon name="prev"/></button>
        <output>{{index+1}} / {{last+1}}</output>
        <button aria-label="下一层" :disabled="index===last" @click="step(1)"><Icon name="next"/></button>
      </div>
      <div class="track">
        <div class="distribution" aria-hidden="true">
          <i v-for="(v,i) in volume.counts" :key="i" :class="{here:index===i}"
             :style="{height:(100*v/Math.max(1,report.peak_pixels))+'%'}"></i>
        </div>
        <input type="range" min="0" :max="last" v-model.number="index" :disabled="last===0" aria-label="切片序号">
      </div>
      <button @click="index=volume.peak" :disabled="!report.foreground">最大预测层</button>
    </div>
    <div class="flexline muted footnote">
      <span>滚轮或方向键切层 · 柱高表示{{volume.comparison ? ' 2.5D ' : ''}}每层预测像素数</span>
      <span>{{report.model}} · 第 {{report.epoch}} 轮 · 前景阈值 {{report.threshold.toFixed(2)}}</span>
    </div>
  </div>
</template>
