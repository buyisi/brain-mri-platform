import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {parseModel} from './surface.js'
import {decodePreview} from './api.js'
const read=file=>readFileSync(resolve(process.argv[2],file))
const buffer=buf=>buf.buffer.slice(buf.byteOffset,buf.byteOffset+buf.byteLength)
const report=JSON.parse(read('report.json'))
const v=decodePreview(buffer(read('preview.bin')),report)
const glb=buffer(read('sample.glb'))
const {regions,brain,meta}=await parseModel(glb,report,v)
assert.ok(brain.material.transparent)
const names=['NCR','ED','ET'],counts=[0,0,0,0]
for(let i=0;i<v.z.length;i++){
  const frame=v.frame(i)
  assert.ok(frame.referenceLabels)
  for (const n of frame.labels) counts[n]++
}
for (const [index,key] of names.entries()){
  const n=counts[index+1],mesh=regions.find(x=>x.name===key)
  assert.equal(n,v.multiclass.regions[key].voxels)
  assert.equal(n,meta.voxel_counts[key])
  assert.equal(Boolean(mesh),Boolean(n))
}
await assert.rejects(parseModel(glb,{...report,scan_id:'wrong'},v))
console.log('[OK] Vue decoder and Three.js multi-region meshes',meta.voxel_counts)
