<script setup>
import { computed, onMounted, onBeforeUnmount, ref, shallowRef, watch } from 'vue'
import cs from 'cornerstone-core'
import { createImage, distance, toVoi } from './series.js'

const props = defineProps({
  frame: Object, stack: Object, index: Number, tool: String, window: Object, marks: Array,
})
const emit = defineEmits(['slice', 'window', 'add'])
const surface = ref()
const scale = ref(1)
const draft = shallowRef(null)
const overlays = shallowRef([])
const cursor = computed(() => ({ pan: 'move', zoom: 'zoom-in', window: 'ew-resize' }[props.tool] || 'crosshair'))
let image, drag, observer
let revision = 0

// 所有标注以图像像素为单位存储；平移、缩放或改变窗口大小后重新投影。
function project() {
  const map = point => cs.pixelToCanvas(surface.value, point)
  const items = draft.value ? [...props.marks, draft.value] : props.marks
  overlays.value = items.map(mark => ({
    ...mark, start: map(mark.start), end: mark.end && map(mark.end),
  }))
}

function update(view) {
  cs.setViewport(surface.value, view)
  scale.value = view.scale
  project()
}

function display(fit = false) {
  cancel()
  const el = surface.value
  image = createImage(props.frame, 'local:' + ++revision, props.window)
  const view = fit ? cs.getDefaultViewportForImage(el, image) : cs.getViewport(el)
  view.voi = toVoi(props.window)
  view.invert = image.invert
  cs.displayImage(el, image, view)
  scale.value = view.scale
  project()
}

function reset() {
  const view = cs.getDefaultViewportForImage(surface.value, image)
  view.voi = toVoi(props.window)
  update(view)
}
defineExpose({ reset })

onMounted(() => {
  cs.enable(surface.value)
  display(true)
  observer = new ResizeObserver(() => {
    const el = surface.value
    if (!el?.clientWidth || !el?.clientHeight) return
    cs.resize(el, false)
    scale.value = cs.getViewport(el).scale
    project()
  })
  observer.observe(surface.value)
})
onBeforeUnmount(() => {
  observer?.disconnect()
  cs.disable(surface.value)
})
watch(() => props.frame, () => display(), { flush: 'post' })
watch(() => props.window, () => {
  const view = cs.getViewport(surface.value)
  view.voi = toVoi(props.window)
  update(view)
}, { flush: 'post' })
watch(() => props.marks, project, { flush: 'post' })
watch(() => props.tool, cancel)

function point(event) {
  const box = surface.value.getBoundingClientRect()
  return cs.canvasToPixel(surface.value, { x: event.clientX - box.left, y: event.clientY - box.top })
}

function inside(p) {
  return p.x >= 0 && p.x < image.width && p.y >= 0 && p.y < image.height
}

function start(event) {
  if (event.button !== 0 || drag) return
  const origin = point(event)
  const mode = props.tool
  if (['point','ruler'].includes(mode) && !inside(origin)) return
  if (mode === 'point') {
    emit('add', { start: origin })
    return
  }
  event.currentTarget.setPointerCapture(event.pointerId)
  drag = { mode, origin, id: event.pointerId, x: event.clientX, y: event.clientY,
           view: cs.getViewport(surface.value), window: props.window }
}

function move(event) {
  if (drag?.id !== event.pointerId) return
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y
  if (drag.mode === 'window') {
    const rate = Math.max(1, props.stack.high - props.stack.low) / 300
    emit('window', { width: drag.window.width + dx * rate, center: drag.window.center - dy * rate })
  } else if (drag.mode === 'ruler') {
    const end = point(event)
    end.x = Math.min(image.width - 0.001, Math.max(0, end.x))
    end.y = Math.min(image.height - 0.001, Math.max(0, end.y))
    draft.value = { start: drag.origin, end, text: distance(drag.origin, end, props.frame.spacing) }
    project()
  } else {
    const view = cs.getViewport(surface.value)
    if (drag.mode === 'zoom') {
      const base = cs.getDefaultViewportForImage(surface.value, image).scale
      view.scale = Math.min(base * 12, Math.max(base * 0.2, drag.view.scale * Math.exp(-dy/150)))
    } else {
      // 非正方形像素在两个方向的显示比例不同。
      const ratio = image.columnPixelSpacing / image.rowPixelSpacing
      // getViewport 只做浅拷贝，创建新对象以保留按下鼠标时的初始偏移。
      view.translation = {
        x: drag.view.translation.x + dx / (view.scale * Math.max(1, ratio)),
        y: drag.view.translation.y + dy / (view.scale * Math.max(1, 1/ratio)),
      }
    }
    update(view)
  }
}

function finish(event) {
  if (drag?.id !== event.pointerId) return
  if (drag.mode === 'ruler' && Math.hypot(event.clientX-drag.x, event.clientY-drag.y) >= 3) {
    move(event)
    emit('add', draft.value)
  }
  cancel()
}

function cancel() {
  drag = null
  if (draft.value) {
    draft.value = null
    project()
  }
}

let lastWheel = 0
function wheel(event) {
  if (drag || !event.deltaY || event.timeStamp - lastWheel < 55) return
  lastWheel = event.timeStamp
  emit('slice', props.index + Math.sign(event.deltaY))
}
</script>

<template>
  <div class="viewport" :style="{ cursor }" @wheel.prevent="wheel"
       @pointerdown="start" @pointermove="move" @pointerup="finish"
       @pointercancel="cancel" @lostpointercapture="cancel" @contextmenu.prevent>
    <div class="surface" ref="surface"></div>
    <svg class="overlays" aria-hidden="true">
      <g v-for="(m,i) in overlays" :key="i">
        <line v-if="m.end" :x1="m.start.x" :y1="m.start.y" :x2="m.end.x" :y2="m.end.y"/>
        <circle :cx="m.start.x" :cy="m.start.y" r="4"/>
        <circle v-if="m.end" :cx="m.end.x" :cy="m.end.y" r="4"/>
        <text :x="(m.end || m.start).x + 8" :y="(m.end || m.start).y - 7">{{ m.text }}</text>
      </g>
    </svg>
    <div class="corner top-left">{{ stack.modality }} · {{ stack.name || '未命名序列' }}</div>
    <div class="corner top-right">{{ frame.columns }} × {{ frame.rows }}</div>
    <div class="corner bottom-left">WW {{ +window.width.toFixed(2) }}　WL {{ +window.center.toFixed(2) }}</div>
    <div class="corner bottom-right">{{ Math.round(scale * 100) }}%</div>
  </div>
</template>
