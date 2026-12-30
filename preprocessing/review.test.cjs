/* 在 Node 下测试质检页的数据解码及绘图逻辑，不启动服务器。 */
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const { inflateSync } = require('node:zlib')

const dir = path.resolve(process.argv[2] || 'outputs/step3/qc')
const template = fs.readFileSync(path.join(__dirname, 'review.html'), 'utf8')
const code = template.match(/<script>([\s\S]+?)<\/script>/)[1]

function control() {
  return {
    style: {}, children: [], checked: true, value: '65', textContent: '',
    append(...items){this.children.push(...items)},
    setAttribute(k,v){this[k]=v}, addEventListener(){},
    getContext(){
      return {
        createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
        putImageData:img=>{this.buffer=img.data}
      }
    }
  }
}

async function check(file) {
  const page = fs.readFileSync(path.join(dir,file),'utf8')
  const payload = page.match(/<script id="payload" type="application\/json">([\s\S]+?)<\/script>/)[1]
  assert.ok(page.includes('<script>'+code+'</script>'))
  const data = JSON.parse(payload)
  assert.equal(data.options[data.current].page,file)
  for(const item of data.options) assert.ok(fs.existsSync(path.join(dir,item.page)))
  assert.equal(data.images.length,4)
  for(let z=0;z<data.z.length;z++){
    const labels = inflateSync(Buffer.from(data.labels[z],'base64'))
    assert.equal(labels.length, data.size ** 2)
    assert.equal(labels.reduce((n,v)=>n+(v>0),0),data.counts[z])
    for (const channel of data.images) {
      assert.equal(inflateSync(Buffer.from(channel[z],'base64')).length, data.size ** 2)
    }
  }
  const nodes = {}
  const ui = id => nodes[id] ||= control()
  ui('payload').textContent = payload
  ui('modes').children = [control(),control(),control(),control()]
  // 执行仓库内固定模板中的 JS。检查页的输入仅作为 JSON 数据读取。
  const init = new Function('document','location', code + '\nreturn {selectMode,go,render}')
  const viewer = init({getElementById:ui,createElement:control},{assign:()=>{}})
  const peak = data.counts.indexOf(Math.max(...data.counts))
  for(let mode=0;mode<4;mode++){
    await viewer.selectMode(mode)
    assert.equal(ui('slice').value,peak)
    const raw = inflateSync(Buffer.from(data.images[mode][peak],'base64'))
    const before = ui('gray').buffer
    const after = ui('overlay').buffer
    let colored = 0
    for(let i=0;i<raw.length;i++){
      assert.equal(before[i*4],raw[i])
      if(after[i*4] !== after[i*4+1]) colored++
    }
    assert.equal(colored, data.counts[peak])
  }
  ui('visible').checked = false
  await viewer.render()
  assert.deepEqual(ui('gray').buffer,ui('overlay').buffer)
  await viewer.go(-1)
  assert.equal(ui('prev').disabled,true)
  await viewer.go(9999)
  assert.equal(ui('next').disabled,true)
  await ui('focus').onclick()
  assert.equal(ui('slice').value,peak)
  return data.z.length
}

;(async()=>{
  const files=fs.readdirSync(dir).filter(n=>n.endsWith('.html'))
  assert.ok(files.length)
  let layers=0
  for(const file of files) layers+=await check(file)
  console.log('QC passed:',files.length,'pages,',layers,'slices, all four modalities and per-slice labels')
})().catch(error=>{console.error(error);process.exitCode=1})
