// 运行固定模板中的绘图脚本，逐像素核对掩码、颜色、汇总和导航。
const fs=require('node:fs')
const path=require('node:path')
const assert=require('node:assert/strict')
const read=p=>fs.readFileSync(p,'utf8').replace(/\r\n/g,'\n')
const folder=process.argv[2] || 'outputs/step5'
const results=JSON.parse(read(path.join(folder,'results.json')))
const code=read(path.join(__dirname,'report.html')).match(/<script>([\s\S]*?)<\/script>/)[1]

function node(){
  return {
    children:[],checked:true,classList:{toggle(){}},scrollIntoView(){},
    append(...items){this.children.push(...items)},
    getContext(){
      return {
        createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
        putImageData:img=>{this.buffer=img.data}
      }
    }
  }
}

function check(index){
  const page=read(path.join(folder,index===1?'index.html':'case-'+String(index).padStart(3,'0')+'.html'))
  assert.ok(page.includes('<script>'+code+'</script>'))
  const payload=page.match(/<script type="application\/json" id="payload">([\s\S]*?)<\/script>/)[1]
  const data=JSON.parse(payload), c=data.case
  assert.deepEqual(c,results.cases[index-1])
  assert.deepEqual(data.overall,results.overall)
  const nodes={}
  const ui=k=>nodes[k] ||= node()
  ui('payload').textContent=payload
  const init=new Function('document','location',code+'\nreturn {show,peak,fp,fn,hd}')
  const view=init({getElementById:ui,createElement:node},{assign(){}})
  assert.equal(ui('layer').value,view.peak)
  for(const k of ['scores','curve','groups'])assert.doesNotMatch(ui(k).innerHTML,/NaN|undefined|Infinity/)
  assert.equal(ui('curve').innerHTML.match(/<tr>/g).length,data.plan.curve.length)
  for(let n=0;n<c.z.length;n++){
    view.show(n)
    const gt=Buffer.from(data.images.label[n],'base64')
    const raw=Buffer.from(data.images.gray[n],'base64')
    assert.equal(raw.length,data.size**2)
    for(const [id,variant] of [['before','baseline'],['after','selected']]){
      const rgb=ui(id).buffer,pred=Buffer.from(data.images[variant][n],'base64')
      let tp=0,fp=0,fn=0
      for(let i=0;i<raw.length;i++){
        const mask=128>>(i&7),truth=gt[i>>3]&mask,on=pred[i>>3]&mask
        const r=rgb[4*i],g=rgb[4*i+1],b=rgb[4*i+2]
        if(truth && on){assert.ok(g>b && b>r);tp++}
        else if(on){assert.ok(r>g && g>b);fp++}
        else if(truth){assert.ok(r>b && b>g);fn++}
        else{assert.ok(r===g && g===b && b===raw[i])}
      }
      const score=c[variant].layers[n]
      assert.deepEqual([tp,fp,fn],[score.tp,score.fp,score.fn])
    }
  }
  ui('next').onclick()
  assert.equal(ui('layer').value,c.z.length-1)
  ui('prev').onclick()
  assert.equal(ui('layer').value,c.z.length-2)
  for(const k of ['fp','fn','hd']){
    if(view[k]<0)continue
    ui(k).onclick()
    assert.equal(ui('layer').value,view[k])
  }
  ui('largest').onclick()
  ui('annotate').checked=false
  ui('annotate').onchange()
  const gray=Buffer.from(data.images.gray[view.peak],'base64')
  for(let i=0;i<gray.length;i++)assert.equal(ui('ref').buffer[4*i],gray[i])
  assert.equal(ui('examples').children.length,view.hd<0?2:3)
  for(const btn of ui('examples').children){
    btn.onclick()
    const buf=btn.children[1].buffer
    assert.equal(buf.length,data.size**2*8)
    for(let j=0;j<data.size;j++){
      for(const [side,k] of [[0,'before'],[1,'after']]){
        const start=(2*j+side)*data.size*4
        assert.deepEqual(buf.slice(start,start+data.size*4),ui(k).buffer.slice(j*data.size*4,(j+1)*data.size*4))
      }
    }
  }
  console.log('Verified',c.name,c.z.length,'slices with both thresholds and',ui('examples').children.length,'comparison pairs')
}
for(let i=1;i<=results.test.cases;i++)check(i)
