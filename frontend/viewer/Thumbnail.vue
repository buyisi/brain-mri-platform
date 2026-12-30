<script setup>
import { onMounted, ref, watch } from 'vue'
import { defaultWindow, toVoi } from './series.js'
const props = defineProps({ stack: Object })
const canvas = ref()

// 为侧栏采样 80×80 像素。主视图保留完整精度，使用 Cornerstone 独立渲染。
function draw() {
  const series = props.stack
  const f = series.slices[Math.floor(series.slices.length / 2)]
  const { windowWidth, windowCenter } = toVoi(defaultWindow(series, f))
  const ctx = canvas.value.getContext('2d')
  const image = ctx.createImageData(80, 80)
  const ratio = f.columns * (f.spacing?.[1] || 1) / (f.rows * (f.spacing?.[0] || 1))
  const w = Math.min(80, 80 * ratio), h = Math.min(80, 80 / ratio)
  for (let i = 0; i < 6400; i++) {
    const x = Math.floor(((i % 80) - (80-w)/2) * f.columns / w)
    const y = Math.floor((Math.floor(i / 80) - (80-h)/2) * f.rows / h)
    if (x < 0 || x >= f.columns || y < 0 || y >= f.rows) continue
    const raw = f.pixels[y*f.columns+x] * f.slope + f.intercept
    const intensity = ((raw - windowCenter) / windowWidth + 0.5) * 255
    image.data.fill(f.invert ? 255 - intensity : intensity, i*4, i*4+3)
    image.data[i*4+3] = 255
  }
  ctx.putImageData(image, 0, 0)
}
onMounted(draw)
watch(() => props.stack, draw)
</script>
<template><canvas ref="canvas" width="80" height="80" aria-hidden="true"></canvas></template>
