// 由 check_surface.py 调用，使用与浏览器相同的 GLTFLoader 和坐标映射。
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {resolve} from 'node:path'
import {gzipSync} from 'node:zlib'
import {Raycaster,Vector3,Box3} from 'three'
import {parseModel,pickedSlice} from './surface.js'
import {decodePreview} from './api.js'
import {build} from 'vite'
import vue from '@vitejs/plugin-vue'

const read=name=>readFileSync(resolve(process.argv[2],name))
const buffer=buf=>buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength)
const source=JSON.parse(read('report.json'))
const fields=['case_id','scan_id','total','threshold','positive_slices','foreground','peak_z','peak_pixels',
  'reference_state','reference_source','reference_voxels','overlap_voxels','dice','iou','precision','recall']
const report=Object.fromEntries(fields.map(key=>[key,source[key]]))
const glb=read('sample.glb'), preview=read('preview.bin')
const volume=decodePreview(buffer(preview),report)
const {brain,tumor,meta,scene}=await parseModel(buffer(glb),report,volume)
assert.ok(brain.material.transparent && !tumor.material.transparent)
assert.ok(brain.geometry.index.count>0 && tumor.geometry.index.count>0)
await assert.rejects(parseModel(buffer(glb),{...report,scan_id:'wrong'},volume))
await assert.rejects(parseModel(buffer(glb),report,{...volume,pair:'wrong'}))
const center=new Box3().setFromObject(tumor).getCenter(new Vector3())
const ray=new Raycaster(new Vector3(center.x,center.y,.3),new Vector3(0,0,-1))
const hit=ray.intersectObject(tumor)[0]
assert.ok(hit)
const index=pickedSlice(hit.point.y,meta,volume)
assert.ok(volume.counts[index]>0)
assert.ok(Math.abs(hit.point.y-(meta.y_origin+volume.z[index]*meta.y_step))<=.00051)
scene.traverse(o=>{o.geometry?.dispose();o.material?.dispose()})
console.log('[OK] Three.js GLTFLoader, material, identity, triangle picking and slice plane')

if (process.argv.includes('--export')) {
  // 限定本次验收样本的只读输出，内联本地资源，在离线浏览器里复用实际报告组件。
  const out=resolve('../outputs/step6/BraTS-GLI-01666-000')
  const entry=resolve('platform/offline-entry.js')
  const bundle=await build({configFile:false,logLevel:'error',plugins:[vue(),{
    name:'local-report',
    resolveId(id){if(id===entry)return id},
    load(id){if(id===entry)return `
      import {createApp,markRaw} from 'vue'
      import Report from './Report.vue'
      import {decodePreview} from './api.js'
      import '../style.css'
      import './platform.css'
      const bytes=id=>Uint8Array.from(atob(document.getElementById(id).textContent),c=>c.charCodeAt(0))
      async function start() {
        const report=JSON.parse(document.getElementById('data').textContent)
        const stream=new Blob([bytes('slices')]).stream().pipeThrough(new DecompressionStream('gzip'))
        const volume=decodePreview(await new Response(stream).arrayBuffer(),report)
        volume.glb=bytes('model').buffer
        createApp(Report,{report,volume:markRaw(volume)}).mount('#app')
      }
      start().catch(()=>{document.getElementById('app').textContent='无法打开报告，请使用支持 gzip 解压的新版浏览器。'})
    `}
  }],build:{write:false,cssCodeSplit:false,rollupOptions:{input:entry,output:{inlineDynamicImports:true,format:'iife'}}}})
  const js=bundle.output.find(x=>x.type==='chunk').code.replaceAll('</script','<\\/script')
  const css=bundle.output.find(x=>x.fileName.endsWith('.css')).source
  mkdirSync(out,{recursive:true})
  const scored=report.reference_state==='scored'
  if (scored) writeFileSync(resolve(out,'tumor.glb'),glb)
  writeFileSync(resolve(out,scored?'report.html':'report-no-seg.html'),`<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>BraTS-GLI-01666-000 · 分割报告</title>
    <style>${css} .platform .images{--scan-height:clamp(310px,52vh,535px)}.heading{padding:24px 0}</style>
    <body class="platform"><main class="shell">
    <header class="heading flexline"><h1>脑部 MRI 分割报告</h1><span>BraTS-GLI-01666-000</span></header>
    <div id="app">正在读取本地报告…</div></main>
    <script type="application/json" id="data">${JSON.stringify(report)}</script>
    <script type="application/octet-stream" id="model">${glb.toString('base64')}</script>
    <script type="application/octet-stream" id="slices">${gzipSync(preview).toString('base64')}</script>
    <script>${js}</script></body></html>`)
  console.log('[OK] Local interactive report:',out)
}
