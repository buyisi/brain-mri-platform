<script setup>
import { computed, watch } from 'vue'
import Icon from '../viewer/Icon.vue'
import Inference from '../Inference.vue'
import CaseList from './CaseList.vue'
import Upload from './Upload.vue'
import Admin from './Admin.vue'
import Study from './Study.vue'
import './platform.css'

const doctor = import.meta.env?.VITE_DICOM_PORTAL === 'true'
const props = defineProps({hash:String})
const route = computed(() => {
  if (props.hash === '#inference') return {page:'ai'}
  if (props.hash === '#history') return {page:'cases'}
  if (props.hash === '#dicom') return {page:'mri'}
  const m = /^#(viewer|report|upload|mri|ai|admin)(?:\/([a-f0-9]{32})(?:\/([a-f0-9]{32}))?)?$/.exec(props.hash)
  if (!m || (!m[2] && ['viewer','report'].includes(m[1]))) return {page:'cases'}
  const page = m[1]==='upload' ? 'mri' : m[1]==='ai' && m[2] ? 'viewer' : m[1]
  return {page, id:m[2], scan:m[3]}
})
const sections = [
  {page:'cases', icon:'cases', label:'病例列表'},
  {page:'mri', icon:'scan', label:'MRI 阅片'},
  {page:'ai', icon:'layers', label:'AI 分割'},
  {page:'admin', icon:'pulse', label:'后台管理'},
]
const active = computed(() => ['viewer','report'].includes(route.value.page) ? 'cases' : route.value.page)
watch(() => props.hash, () => window.scrollTo(0,0))
</script>
<template>
  <div class="platform">
    <header class="topbar"><div class="shell flexline">
      <div class="brand"><img src="/mark.svg" width="32" height="32" alt="">{{doctor ? '脑部 MRI 肿瘤辅助分割与阅片平台' : '脑部 MRI 影像工作站'}}</div>
      <nav aria-label="工作区">
        <a v-for="s in sections" :key="s.page" :href="'#'+s.page" :aria-current="active===s.page ? 'page' : undefined">
          <Icon :name="s.icon"/>{{s.label}}
        </a>
      </nav>
    </div></header>
    <main class="shell">
      <Admin v-if="route.page==='admin'" :key="hash" :id="route.id" :scan="route.scan"/>
      <Inference v-else-if="route.page==='ai'" integrated/>
      <CaseList v-else-if="route.page==='cases'"/>
      <Upload v-else-if="route.page==='mri'" :key="route.id" :id="route.id"/>
      <Study v-else :key="route.id + '/' + route.scan" :id="route.id" :scan-id="route.scan" :mode="route.page"/>
    </main>
    <footer class="shell">仅供教学与研究 · 请使用公开或已脱敏的影像 · AI 结果不能作为诊断依据</footer>
  </div>
</template>
