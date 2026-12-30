// 测试医生端。默认使用内存模拟服务，--dicom-only --check 才提交到独立验收库。
const {test} = require('node:test')
const assert = require('node:assert/strict')
const {readFileSync,readdirSync} = require('node:fs')
const {resolve,dirname} = require('node:path')
const {parse,compileScript} = require('vue/compiler-sfc')
const {transformSync} = require('esbuild')
const {nextTick} = require('vue')
const {node,renderer} = require('../viewer/test-renderer.cjs')
const {selectDicom} = require('./dicom.js')

function load(path) {
  const descriptor = parse(readFileSync(path,'utf8'),{filename:path}).descriptor
  const script = compileScript(descriptor,{id:'stored',inlineTemplate:true})
  const code = transformSync(script.content,{format:'cjs',platform:'node',
    define:{'import.meta.env':'{"VITE_CASES":"true","VITE_DICOM_PORTAL":"true"}'}}).code
  const m = {exports:{}}
  const imports = name => {
    if (!name.startsWith('.')) return require(name)
    const file = resolve(dirname(path),name)
    if (file.endsWith('.css')) return {}
    if (name.endsWith('Viewport.vue')) return {render:()=>null}
    return file.endsWith('.vue') ? load(file) : require(file)
  }
  new Function('require','module','exports',code)(imports,m,m.exports)
  return m.exports.default
}

const fake = new File([Buffer.alloc(128),'DICM'],'MR0001')
test('允许无扩展名和大于 512 张，跳过辅助文件，拒绝伪装的影像和数组',async()=>{
  const batch=await selectDicom([...Array(620).fill(fake),new File(['x'],'image.png'),new File(['x'],'DICOMDIR')])
  assert.equal(batch.files.length,620)
  assert.equal(batch.skipped,2)
  await assert.rejects(selectDicom([fake,new File(['x'],'wrong.dcm')]),/文件头/)
  for(const name of ['data.nii','data.nii.gz','data.npz','data.npy','a.zip'])
    await assert.rejects(selectDicom([new File([fake],name)]))
  await assert.rejects(selectDicom(Array(2049).fill(fake)),/2048/)
})

test('AI 直接进入上传，DICOM 只导入一次，可切层、换序列、查限制、返回原检查',async()=>{
  const live = process.env.MRI_STORED_TEST==='1'
  const root=node('root')
  const all=n=>[n,...n.children.flatMap(all)]
  const aria=name=>all(root).find(n=>n.props['aria-label']===name)
  const link=prefix=>all(root).find(n=>n.props.href?.startsWith(prefix))
  const words=()=>all(root).map(n=>n.text).join(' ')
  const wait=async condition=>{
    const end=Date.now()+(live ? 90000 : 4000)
    while(!condition() && Date.now()<end) {
      if (all(root).find(n=>n.props.role==='alert')) assert.fail(words().slice(-500))
      await new Promise(r=>setTimeout(r,25))
    }
    assert.ok(condition(),words().slice(-500))
  }
  let hash='#cases', submitted=0
  global.window=Object.assign(new EventTarget(),{scrollTo(){}})
  global.location={get hash(){return hash},set hash(v){hash=v;window.dispatchEvent(new Event('hashchange'))}}
  global.Document=class {}
  global.document=new Document()
  const http=global.fetch
  const cid='a'.repeat(32), sid='b'.repeat(32)
  const slice={rows:2,columns:2,signed:false,slope:1,intercept:0,low:0,high:100,spacing:[1,1]}
  const series=['T1','T2'].map(name=>({name,order:'geometry',slices:Array(4).fill(slice)}))
  const scan={id:sid,state:'VIEWABLE',total:8,message:'暂不能分割。缺少 T1ce、FLAIR。'}
  const item={id:cid,alias:'测试',state:scan.state,latest_scan:sid,scans:[scan]}
  global.fetch=async(path,opt)=>{
    if(opt?.method==='POST') {
      assert.equal(path,'/api/dicom/studies')
      submitted++
    }
    if(live) return http('http://127.0.0.1:'+(process.env.MRI_WEB_PORT||5173)+path,opt)
    if(path.includes('/cases?')) return Response.json([item])
    if(path.endsWith('/studies')) return Response.json({case_id:cid,scan_id:sid})
    if(path.endsWith('/dicom')) return Response.json({study:{},series,total:8,message:scan.message})
    if(/\/dicom\/\d+$/.test(path)) return new Response(new ArrayBuffer(32))
    return Response.json(item)
  }
  const app=renderer.createApp(load(resolve(__dirname,'../App.vue')))
  try {
    app.mount(root)
    await wait(()=>link('#viewer/'))
    assert.ok(link('#mri') && link('#ai') && !/NPZ|NIfTI/.test(words()))
    location.hash='#ai'
    await wait(()=>aria('选择分割文件'))
    assert.ok(!aria('搜索病例') && !link('#ai/') && !link('#inference'))
    location.hash='#mri'
    await wait(()=>aria('选择检查文件夹'))
    const folder=process.env.MRI_DICOM_FOLDER
    const files=live ? readdirSync(folder).filter(n=>/\.dcm$/i.test(n)).map(n=>new File([readFileSync(resolve(folder,n))],n)) : [fake]
    await aria('选择检查文件夹').props.onChange({target:{files}})
    await nextTick()
    assert.equal(aria('导入并阅片').props.disabled,false)
    await all(root).find(n=>n.tag==='form').props.onSubmit({preventDefault(){}})
    await wait(()=>aria('下一张') && link('#viewer/'))
    const study=location.hash
    assert.match(study,/^#dicom\//)
    const before=aria('切片序号').props.value
    aria('下一张').props.onClick()
    await nextTick()
    assert.equal(aria('切片序号').props.value,before+1)
    const stacks=()=>all(root).filter(n=>n.props.class==='stack')
    assert.equal(stacks().length,2)
    await stacks()[1].props.onClick()
    await wait(()=>stacks()[1].props['aria-pressed'])
    assert.ok(aria('窗宽滑块') && words().includes('暂不能分割'))
    assert.equal(link('#ai').props.href,'#ai')
    location.hash=link('#viewer/').props.href
    await wait(()=>words().includes('AI 分割条件') && words().includes('空间位置'))
    assert.ok(!words().includes('Dice') && !link('#report/'))
    assert.ok(link('#mri/') && !aria('切换检查'))
    assert.equal(link('#dicom/').props.href,study)
    location.hash=study.replace('#dicom/','#ai/')
    await nextTick()
    assert.ok(words().includes('AI 分割条件'))
    assert.equal(link('#dicom/').props.href,study)
    location.hash=study
    await wait(()=>aria('下一张'))
    assert.equal(submitted,1)
  } finally { app.unmount(); global.fetch=http }
})
