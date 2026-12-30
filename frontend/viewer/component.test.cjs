/* 在 Vue 自定义渲染器中挂载真实组件，模拟 HTTP 回包和画布，无需运行浏览器。 */
const assert = require('node:assert/strict')
const {test} = require('node:test')
const {readFileSync} = require('node:fs')
const {join} = require('node:path')
const {parse,compileScript} = require('vue/compiler-sfc')
const {transformSync} = require('esbuild')
const {nextTick} = require('vue')
const {node,renderer} = require('./test-renderer.cjs')

function loadComponent(){
  const source = readFileSync(join(__dirname,'../Inference.vue'),'utf8')
  const script = compileScript(parse(source).descriptor,{id:'inference',inlineTemplate:true})
  const code = transformSync(script.content,{format:'cjs',platform:'node'}).code
  const m={exports:{}}
  const imports = name => name.endsWith('.vue') ? {render:()=>null} :
    name.startsWith('.') ? require(join(__dirname,'..',name)) : require(name)
  new Function('require','module','exports',code)(imports,m,m.exports)
  return m.exports.default
}
async function until(condition){
  for(let i=0;i<150;i++){
    if(condition())return
    await new Promise(resolve=>setTimeout(resolve,10))
  }
  assert.fail('组件状态没有按预期更新')
}
test('仅主动提交后分割，切换模态和层号，下载当前任务的掩码',async()=>{
  const root=node('root')
  const all=n=>[n,...n.children.flatMap(all)]
  const aria=label=>all(root).find(n=>n.props['aria-label']===label)
  const requested=[]
  const live = process.env.MRI_LIVE_TEST === '1'
  const http = global.fetch
  const frames = new Map()
  global.window = new EventTarget()
  let saved
  global.Document = class {createElement(){return {click(){saved=this.download}}}}
  global.document = new Document()
  global.fetch=async (path,options)=>{
    requested.push(path)
    if(live){
      const res=await http('http://127.0.0.1:'+(process.env.MRI_WEB_PORT||5173)+path,options)
      assert.ok(res.ok)
      if(path.includes('/slices/')){
        const data=await res.clone().json()
        frames.set(data.index,data)
      }
      return res
    }
    if(path.endsWith('/info'))return Response.json({size:4,device:'cpu',threshold:.5})
    if(path.endsWith('/jobs') || path.endsWith('/brats')){
      if(path.endsWith('/brats')){
        const files = options.body.getAll('files')
        assert.equal(files.length,5)
        assert.ok(files.some(f=>f.name.includes('-seg.')))
      }
      return Response.json({id:'demo1'})
    }
    if(path.endsWith('/demo1'))return Response.json({id:'demo1',state:'succeeded',total:2,foreground:2,seconds:.01,peak:0})
    if(path.endsWith('/mask'))return new Response('test')
    const index=Number(path.at(-1))
    return Response.json({id:'demo1',size:4,index,z:index+1,foreground:1,
      gray:[0,1,2,3].map(i=>btoa(String.fromCharCode(index+10*i).repeat(16))),mask:btoa('\x80\x00')})
  }
  const app=renderer.createApp(loadComponent())
  app.mount(root)
  try{
    const left=()=>aria('MRI 灰度影像')?.pixels
    const pick=async files=>{
      aria('选择分割文件').props.onChange({target:{files}})
      await nextTick()
    }
    const start=()=>aria('开始 AI 分割')
    assert.ok(start().props.disabled)
    await pick([new File(['bad'],'IM001.dcm')])
    assert.ok(start().props.disabled)
    assert.deepEqual(requested,[])
    const input=live ? readFileSync(join(__dirname,'../../outputs/step3/test/case-012.npz')) : Buffer.from([80,75,3,4])
    await pick([new File([input],'case.npz')])
    assert.equal(start().props.disabled,false)
    assert.deepEqual(requested,[])
    await start().props.onClick()
    assert.deepEqual(requested.slice(0,2),['/api/inference/info','/api/inference/jobs'])
    if(live){
      for(let i=0;!left() && i<600;i++)await new Promise(resolve=>setTimeout(resolve,100))
      assert.ok(left(),'真实任务未能绘制到画布')
      const peak=[...frames.keys()][0]
      function checkPixels(index,channel){
        const f=frames.get(index)
        const values=Buffer.from(f.gray[channel],'base64')
        const bits=Buffer.from(f.mask,'base64')
        const right=aria('模型预测叠加').pixels
        let foreground=0
        for(let i=0;i<values.length;i++){
          assert.equal(left()[4*i],values[i])
          const on=!!(bits[i>>3]&(128>>(i&7)))
          assert.equal(right[i*4]!==right[i*4+1],on)
          if(on)foreground++
        }
        assert.equal(foreground,f.foreground)
        console.log('Verified live canvases',f.z,channel,foreground)
      }
      checkPixels(peak,3)
      all(root).find(n=>n.tag==='button' && n.text==='T1').props.onClick()
      await nextTick()
      checkPixels(peak,0)
      const next=peak<Number(aria('切片序号').props.max)?peak+1:peak-1
      if(next>=0){
        const old=left()
        aria(next>peak?'下一层':'上一层').props.onClick()
        await until(()=>left()!==old)
        checkPixels(next,0)
      }
      await all(root).find(n=>n.text==='下载掩码 NPZ').props.onClick()
      assert.equal(saved,'prediction.npz')
      return
    }
    await until(()=>left()?.[0]===30)
    assert.ok(aria('模型预测叠加').pixels[0]>left()[0])
    all(root).find(n=>n.tag==='button' && n.text==='T1').props.onClick()
    await nextTick()
    assert.equal(left()[0],0)
    aria('下一层').props.onClick()
    await until(()=>left()[0]===1)
    const opacity=all(root).find(n=>n.props.type==='range' && n.props['onUpdate:modelValue'])
    opacity.props['onUpdate:modelValue'](0)
    await nextTick()
    assert.deepEqual(aria('模型预测叠加').pixels,left())
    await all(root).find(n=>n.text==='下载掩码 NPZ').props.onClick()
    assert.equal(saved,'prediction.npz')
    assert.equal(requested.at(-1),'/api/inference/jobs/demo1/mask')
    all(root).find(n=>n.tag==='button' && n.children.some(c=>c.text.trim()==='新建分割')).props.onClick()
    await nextTick()
    assert.ok(!left())
    const header=Buffer.alloc(352)
    header.write('n+1',344)
    await pick(['t1n','t1c','t2w','t2f','seg'].map(k=>new File([header],'BraTS-GLI-00001-000-'+k+'.nii')))
    await start().props.onClick()
    await until(()=>left()?.[0]===30)
    assert.ok(requested.includes('/api/inference/brats'))
    assert.ok(requested.every(p=>p.startsWith('/api/inference/')&&!p.endsWith('/demo')))
  }finally{app.unmount();global.fetch=http}
})

test('综合平台将四序列存入病例库，并直接打开返回的那次检查报告',async()=>{
  const http=global.fetch
  const before=global.location
  global.location={hash:'#ai'}
  global.window=new EventTarget()
  global.Document=class {}
  global.document=new Document()
  const root=node('root')
  const all=n=>[n,...n.children.flatMap(all)]
  const aria=label=>all(root).find(n=>n.props['aria-label']===label)
  const cid='1'.repeat(32), sid='2'.repeat(32)
  const calls=[]
  global.fetch=async (path,opt)=>{
    calls.push(path)
    if(path==='/api/inference/info')return Response.json({threshold:.5,max_bytes:48*1024**2,modes:['2d','25d','compare']})
    assert.equal(path,'/api/cases/ai')
    assert.equal(opt.body.get('alias'),'BraTS-GLI-01666-000')
    assert.equal(opt.body.get('mode'),'compare')
    assert.equal(opt.body.getAll('files').length,5)
    assert.equal(opt.body.getAll('files').filter(f=>f.name.includes('-seg.')).length,1)
    return Response.json({case_id:cid,scan_id:sid,state:'QUEUED'},{status:202})
  }
  const app=renderer.createApp(loadComponent(),{integrated:true})
  app.mount(root)
  try {
    const head=new Uint8Array(352)
    head.set([110,43,49,0],344)
    const files=['t1n','t1c','t2w','t2f','seg'].map(tag=>new File([head],'BraTS-GLI-01666-000-'+tag+'.nii'))
    aria('选择分割文件').props.onChange({target:{files}})
    await nextTick()
    assert.match(all(root).map(n=>n.text).join(' '),/已识别 seg 参考标注/)
    await new Promise(r=>setTimeout(r,10))
    assert.equal(aria('2D').props['aria-pressed'],true)
    aria('双模型对比').props.onClick()
    await nextTick()
    await aria('开始 AI 分割').props.onClick()
    assert.deepEqual(calls,['/api/inference/info','/api/cases/ai'])
    assert.equal(location.hash,'#report/'+cid+'/'+sid)
  } finally {app.unmount();global.fetch=http;global.location=before}
})
