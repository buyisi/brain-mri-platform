// 执行仓库内的模板脚本，逐层核对离线报告颜色、像素数和二值掩码。
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const page = fs.readFileSync(process.argv[2] || 'outputs/step4/index.html', 'utf8').replace(/\r\n/g,'\n')
const template = fs.readFileSync(path.join(__dirname, 'report.html'), 'utf8').replace(/\r\n/g,'\n')
const code = template.match(/<script>([\s\S]*?)<\/script>/)[1]
assert.ok(page.includes('<script>'+code+'</script>'))
const payload = page.match(/<script type="application\/json" id="payload">([\s\S]+?)<\/script>/)[1]
const data = JSON.parse(payload)
const nodes = {}
const ui = id => nodes[id] ||= {
  getContext(){
    return {
      createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
      putImageData:img=>{this.buffer=img.data}
    }
  }
}
ui('payload').textContent = payload
const init = new Function('document', code + '\nreturn {show}')
const viewer = init({getElementById:ui})
const s = data.example
assert.equal(ui('slice').value, s.area.indexOf(Math.max(...s.area)))
const best = data.history.find(r=>r.epoch===data.best)
assert.equal(best.val_dice,Math.max(...data.history.map(r=>r.val_dice)))
for(const key of ['dice','iou','loss']){
  assert.equal(ui(key).textContent,best['val_'+key].toFixed(4))
  assert.equal(ui('plot-'+key).innerHTML.match(/<polyline /g).length,2)
  assert.doesNotMatch(ui('plot-'+key).innerHTML,/NaN|Infinity|undefined/)
}
let tp=0,truth=0,predicted=0
for(let z=0;z<s.z.length;z++){
  viewer.show(z)
  const raw=ui('raw').buffer, label=ui('truth').buffer, pred=ui('pred').buffer
  assert.equal(raw.length,data.config.size**2*4)
  const a=Buffer.from(s.label[z],'base64'), b=Buffer.from(s.prediction[z],'base64')
  let n=0, m=0
  for(let i=0;i<raw.length/4;i++){
    const on=label[4*i+1]>label[4*i], guess=pred[4*i]>pred[4*i+1]
    assert.equal(on,!!(a[i>>3]&(128>>(i&7))))
    assert.equal(guess,!!(b[i>>3]&(128>>(i&7))))
    assert.equal(raw[i*4],raw[i*4+1])
    n+=on
    m+=guess
    tp+=on&&guess
  }
  assert.equal(n,s.area[z])
  assert.equal(m,s.predicted[z])
  truth+=n
  predicted+=m
}
if(data.config.splits.val.cases===1){
  assert.equal(2*tp/(truth+predicted),data.validation.val.dice)
  assert.equal(tp/(truth+predicted-tp),data.validation.val.iou)
}
ui('next').onclick()
assert.equal(ui('slice').value,s.z.length-1)
ui('prev').onclick()
assert.equal(ui('slice').value,s.z.length-2)
ui('peak').onclick()
assert.equal(ui('slice').value,s.area.indexOf(Math.max(...s.area)))
console.log('Verified 3 charts and',s.z.length,'validation slices.',{tp,truth,predicted})
