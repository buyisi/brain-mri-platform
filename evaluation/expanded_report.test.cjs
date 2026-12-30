// 用报告脚本逐层核对 FLAIR 对齐、色彩覆盖和体素总数，不执行任意外部 HTML。
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const html = fs.readFileSync(process.argv[2] || 'outputs/expanded-v1/index.html','utf8').replace(/\r\n/g,'\n')
const template = fs.readFileSync(path.join(__dirname,'expanded_report.html'),'utf8').replace(/\r\n/g,'\n')
const payload = html.match(/const d=(\{.*\})\nconst by=/)
assert.ok(payload)
const d = JSON.parse(payload[1])
const nodes = {}
const count = d.paired ? 4 : 3
assert.equal(html.match(/<canvas /g).length, count)
const canvases = Array.from({length:count},()=>({
  getContext(){
    return {
      createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
      putImageData:image=>{this.data=image.data}
    }
  }
}))
function tablePart(){
  return {insertRow:()=>({appendChild(){},insertCell:()=>({})})}
}
const doc = {
  getElementById:id=>nodes[id] ||= {createTHead:tablePart,createTBody:tablePart},
  createElement:()=>({}), querySelectorAll:()=>canvases,
}
const code = template.match(/<script>([\s\S]*?)<\/script>/)[1].replace('const d=__EXPERIMENT__','')
new Function('document','d',code)(doc,d)
const row=d.results.find(r=>r.case===d.focus)
const mining = d.experiment==='hard-negative'
assert.equal(nodes.slice.value,d.preview.worst??d.preview.peak)
if(mining){
  if(d.guarded){
    assert.equal(nodes.supplement.hidden,false)
    assert.ok(nodes.guardText.textContent.includes('50%'))
    if(d.guarded.test)assert.ok(nodes.guardText.textContent.includes(d.guarded.patients+' 位新患者'))
  }
  assert.ok(nodes.fp.textContent.includes((100*d.paired.candidate.empty_fp_rate).toFixed(2)+'%'))
  assert.ok(nodes.retention.textContent.includes((100*d.paired.control.small_recall).toFixed(2)+'%'))
  nodes.peak.onclick()
  assert.equal(nodes.slice.value,d.preview.peak)
  if(d.preview.worst!=null){
    nodes.worst.onclick()
    const i=nodes.slice.value, a=d.preview.areas
    assert.equal(a.reference[i],0)
    assert.equal(a.base[i],Math.max(...a.base.filter((v,j)=>a.reference[j]===0)))
  }
}
assert.ok(nodes.summary.textContent.includes(d.test.candidate.dice.toFixed(4)))
if(d.previous_test){
  assert.ok(nodes.paired.textContent.includes(d.previous_test.candidate.dice.toFixed(4)))
  if(d.paired){
    assert.ok(nodes.setup.textContent.includes(mining?'误报层':'分层抽样'))
    assert.ok(nodes.focus.textContent.includes(row.base.dice.toFixed(4)))
    assert.ok(nodes.focus.textContent.includes(row.control.dice.toFixed(4)))
    assert.ok(nodes.summary.textContent.includes(d.paired.control.dice.toFixed(4)))
    assert.ok(nodes.baseline.textContent.includes(d.test.mean_gain.toFixed(4)))
    assert.ok(nodes.paired.textContent.includes(d.previous_test.base.dice.toFixed(4)))
    assert.equal(d.control_history.at(-1).unique_slices,d.history.at(-1).unique_slices)
    assert.equal(Number(d.history.at(-1).unique_slices),d.config.samples_by_round.reduce((a,b)=>a+b,0))
  }else assert.equal(Number(d.history.at(-1).unique_slices),d.config.splits.train.slices)
  assert.equal(d.previous_test.patients,d.results.filter(r=>r.split==='previous_test').length)
}
function verifyCase(id,preview){
const counts=Array(count).fill(0)
const row=d.results.find(r=>r.case===id)
assert.equal(nodes.name.textContent,id)
assert.ok(nodes.focus.textContent.includes(row.candidate.dice.toFixed(4)))
if(mining&&preview.loss_layer!=null){
  nodes.loss.onclick()
  const diff=preview.missed.candidate.map((v,i)=>v-preview.missed.control[i])
  assert.equal(diff[nodes.slice.value],Math.max(...diff))
}
for(let i=0;i<preview.z.length;i++){
  nodes.slice.value=i
  nodes.slice.oninput()
  assert.equal(nodes.z.textContent,'原始第 '+(preview.z[i]+1)+' 层')
  for(const [j,canvas] of canvases.entries()){
    let area=0
    for(let k=0;k<canvas.data.length;k+=4) area+=Number(canvas.data[k]!==canvas.data[k+1])
    if(mining)assert.equal(area,preview.areas[['reference','base','control','candidate'][j]][i])
    counts[j]+=area
  }
}
const columns=d.paired?['base','control','candidate']:['base','candidate']
assert.deepEqual(counts,[row.target,...columns.map(k=>row[k].tp+row[k].fp)])
console.log('Verified', id, preview.z.length, 'layers, voxel counts', counts)
}
verifyCase(d.focus,d.preview)
if(d.alternate){
  nodes.toggle.onclick()
  verifyCase(d.alternate,d.secondary)
  nodes.toggle.onclick()
  assert.equal(nodes.name.textContent,d.focus)
}
