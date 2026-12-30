<script setup>
import { ref, shallowRef, onBeforeUnmount, onMounted } from 'vue'
import Icon from '../viewer/Icon.vue'
import TeachingLink from '../viewer/TeachingLink.vue'
import { api } from './api.js'
import { selectDicom } from './dicom.js'

const props = defineProps({ id:String })
const alias = ref(''), notes = ref(''), selection = shallowRef(null)
const stage = ref(''), error = ref(''), locked = ref(Boolean(props.id))
const folder = ref(), files = ref()
let disposed = false
onBeforeUnmount(()=>{ disposed = true })
onMounted(async()=>{
  if (!props.id) return
  try {
    const item = await api('/cases/'+props.id)
    alias.value = item.alias
    if (item.archived) throw Error('归档病例只读，请先恢复。')
    locked.value = false
  } catch(e) { error.value=e.message }
})

async function choose(event) {
  const input = Array.from(event.target.files)
  if (!input.length || stage.value) return
  event.target.value = ''
  error.value = ''
  selection.value = null
  stage.value = '正在检查文件头…'
  try { selection.value = await selectDicom(input) }
  catch(e) { error.value = e.message }
  finally { stage.value = '' }
}
async function submit() {
  if (!selection.value || stage.value || locked.value) return
  error.value = ''
  stage.value = '正在导入、校验并整理序列…'
  const body = new FormData()
  selection.value.files.forEach((file,i)=>body.append('files',file,i+'.dcm'))
  if (props.id) body.set('caseId',props.id)
  else {
    body.set('alias',alias.value.trim())
    body.set('notes',notes.value.trim())
  }
  try {
    const saved = await api('/dicom/studies','POST',body)
    if (!disposed) location.hash = '#dicom/'+saved.case_id+'/'+saved.scan_id
  } catch(e) { error.value = e.message }
  finally { stage.value = '' }
}
</script>

<template>
  <section class="uploadpage">
    <div class="pagehead">
      <h1>{{ id ? '追加 MRI 检查' : 'MRI 阅片' }}</h1>
      <p>{{ id ? '追加至 '+alias+'，请选择同一患者的另一次检查。' : '选择一位患者的一次 DICOM 检查，支持单个或多个序列。影像将保存在本机。' }}</p>
    </div>
    <form class="panel padded spaced" @submit.prevent="submit">
      <div>
        <input hidden ref="folder" type="file" webkitdirectory multiple aria-label="选择检查文件夹" @change="choose">
        <input hidden ref="files" type="file" multiple aria-label="选择影像文件" @change="choose">
        <button type="button" class="dropzone" :disabled="locked||!!stage" @click="folder.click()">
          <Icon name="open"/>
          <b>{{ selection ? selection.files.length+' 个文件 · '+(selection.bytes/1024**2).toFixed(1)+' MiB' : '选择检查文件夹' }}</b>
          <span>{{ selection ? '点击重新选择文件夹' : '自动读取子目录中的所有序列' }}</span>
        </button>
        <button type="button" class="linkbtn" :disabled="locked||!!stage" @click="files.click()">或直接多选影像文件</button>
        <p v-if="selection?.skipped">已排除 {{selection.skipped}} 个缩略图、目录或辅助文件。</p>
      </div>
      <template v-if="!id">
        <label>病例别名<input type="text" aria-label="病例别名" placeholder="选填，留空将自动编号" maxlength="64" v-model="alias"></label>
        <details><summary>添加备注</summary>
          <textarea aria-label="病例备注" rows="2" maxlength="500" placeholder="选填，请勿填写身份信息" v-model="notes"></textarea>
        </details>
      </template>
      <p v-if="error" class="notice" role="alert">{{error}}</p>
      <div class="flexline"><span role="status">{{stage}}</span>
        <button class="primary" type="submit" aria-label="导入并阅片" :disabled="locked||!!stage||!selection"><Icon name="scan"/>导入并阅片</button>
      </div>
    </form>
    <details>
      <summary>文件格式与大小要求</summary>
      <p>未压缩、单帧、灰度 MR DICOM，支持无后缀文件。最多 2048 张，单张不超过 16 MiB，整次请求小于 512 MiB。</p>
    </details>
    <TeachingLink v-if="!id"/>
  </section>
</template>
