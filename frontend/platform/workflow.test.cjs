// 默认测试只用内存数据。--platform --check 在独立临时数据库上追加真实链路测试。
const {test} = require('node:test')
const assert = require('node:assert/strict')
const {readFileSync} = require('node:fs')
const {resolve,dirname} = require('node:path')
const {parse,compileScript} = require('vue/compiler-sfc')
const {transformSync} = require('esbuild')
const {nextTick} = require('vue')
const {node,renderer} = require('../viewer/test-renderer.cjs')
const {decodePreview,score} = require('./api.js')

function load(path) {
  const source = readFileSync(path,'utf8')
  const script = compileScript(parse(source,{filename:path}).descriptor,{id:'platform',inlineTemplate:true})
  const code = transformSync(script.content,{format:'cjs',platform:'node',
    define:{'import.meta.env.VITE_CASES':'"true"'}}).code
  const m = {exports:{}}
  const imports = name => {
    if (!name.startsWith('.')) return require(name)
    const file = resolve(dirname(path),name)
    if (file.endsWith('.css')) return {}
    if (name.endsWith('Viewport.vue') || name.endsWith('Thumbnail.vue')) return {render:()=>null}
    return file.endsWith('.vue') ? load(file) : require(file)
  }
  new Function('require','module','exports',code)(imports,m,m.exports)
  return m.exports.default
}

const cid='a'.repeat(32), sid='b'.repeat(32)
const report = {case_id:cid,scan_id:sid,model:'2D U-Net',epoch:10,total:2,foreground:1,positive_slices:1,
  peak_pixels:1,peak_z:11,threshold:.5,reference_state:'absent',dice:null,iou:null,seconds:1,review:''}
function data(comparison,multiclass) {
  const header = Buffer.from(JSON.stringify({size:224,z:[11,15],threshold:.5,counts:[1,0],comparison,multiclass}))
  const n = 224**2, start = 4+header.length
  const planes=multiclass ? (multiclass.reference==='available'?5:3) : comparison ? 2 : 1
  const raw = new ArrayBuffer(start+n*8+n/4*planes)
  new DataView(raw).setUint32(0,header.length,true)
  const bytes = new Uint8Array(raw)
  bytes.set(header,4)
  for(let i=0;i<8;i++) bytes.fill(10*i,start+i*n,start+(i+1)*n)
  bytes[start+n*8] = 128
  if (comparison) bytes[start+n*8+n/4] = 192
  if (multiclass) bytes[start+n*8+n/4] = 128
  if (planes===5) bytes[start+n*8+n] = 128
  return raw
}
test('多类别按真实标签回放，隐藏分区只改变着色，参考标注和序列可切换',async()=>{
  const regions={NCR:{voxels:1,state:'scored',dice:0,iou:0,reference_voxels:0},ED:{voxels:0,state:'scored',dice:0,iou:0,reference_voxels:1},
    ET:{voxels:0,state:'empty'},TC:{voxels:1,state:'scored',dice:0,iou:0}}
  const Report=load(resolve(__dirname,'Report.vue'))
  for(const reference of ['available','absent','binary']){
    const raw=data(null,{regions,reference})
    const r={...report,model:'BraTS 多类别分割 · 2D'}
    if(reference!=='absent') Object.assign(r,{reference_state:'scored',dice:1,iou:1})
    const volume=decodePreview(raw,r)
    const root=node('root'),app=renderer.createApp(Report,{volume,report:r})
    app.mount(root)
    await nextTick()
    const nodes=n=>[n,...n.children.flatMap(nodes)]
    const words=()=>nodes(root).map(n=>n.text).join(' ')
    const canvas=()=>nodes(root).find(n=>n.props['aria-label']==='报告结果图')
    const button=name=>nodes(root).find(n=>n.tag==='button' && n.text===name)
    assert.match(words(),/多类别分割 预测结果.*坏死核心.*水肿或浸润区.*增强肿瘤.*肿瘤核心 TC/)
    assert.doesNotMatch(words(),/mL/)
    assert.equal(volume.frame(0).labels[0],1)
    assert.ok(canvas().pixels[2]>canvas().pixels[0])
    const ncr=nodes(root).find(n=>n.tag==='input' && n.props.type==='checkbox')
    ncr.props.onChange()
    await nextTick()
    assert.deepEqual([...canvas().pixels.slice(0,3)],[10,10,10])
    assert.equal(volume.frame(0).labels[0],1)
    button('FLAIR').props.onClick()
    await nextTick()
    assert.equal(canvas().pixels[0],30)
    if(reference==='available'){
      assert.match(words(),/Dice 0\.0000 · IoU 0\.0000/)
      assert.match(words(),/均为空，未评分/)
      assert.match(words(),/额外标出 1 个体素/)
      assert.match(words(),/有此分区，模型未检出/)
      button('参考标注').props.onClick()
      await nextTick()
      assert.equal(volume.frame(0).referenceLabels[0],2)
      assert.ok(canvas().pixels[1]>canvas().pixels[2])
      assert.match(words(),/3D 保留模型预测/)
    }else{
      assert.ok(!button('参考标注'))
      if(reference==='absent') assert.doesNotMatch(words(),/Dice|IoU/)
      else assert.match(words(),/参考掩码仅含全肿瘤/)
    }
    app.unmount()
    new Uint8Array(raw)[raw.byteLength-(reference==='available'?4:2)*224*224/4]=0
    assert.throws(()=>volume.frame(0))
  }
})

test('双模型同层回放并校验两份掩码，缺少参考时不展示评分',async()=>{
  const raw=data({counts:[2,0],common:[1,0]})
  const volume=decodePreview(raw,report)
  assert.equal(volume.frame(0).mask[1],0)
  assert.equal(volume.frame(0).mask2d[1],1)
  assert.equal(volume.frame(1).mask2d[1],0)
  assert.throws(()=>decodePreview(raw.slice(0,-1),report))
  const root=node('root')
  const Report=load(resolve(__dirname,'Report.vue'))
  const app=renderer.createApp(Report,{volume,report:{...report,model:'2.5D U-Net'}})
  app.mount(root)
  await nextTick()
  const nodes=n=>[n,...n.children.flatMap(nodes)]
  const words=()=>nodes(root).map(n=>n.text).join(' ')
  assert.match(words(),/2D .*?2 个体素.*?2\.5D .*?1 个体素/)
  assert.doesNotMatch(words(),/Dice|IoU/)
  nodes(root).find(n=>n.tag==='button' && n.text==='差异').props.onClick()
  await nextTick()
  assert.match(words(),/两者重叠/)
  app.unmount()
  new Uint8Array(raw)[raw.byteLength-1] = 1
  assert.throws(()=>volume.frame(1))
})

test('模型报告切换时评分、测量与图像同源，保留浏览层号',async()=>{
  const measurements={size_mm:[1,2,1],volume_ml:.002,side:'左侧',z_range:[11,11]}
  const volume=decodePreview(data({counts:[2,0],common:[1,0],measurements,reference_state:'scored',
    reference_source:'seg',reference_voxels:2,overlap_voxels:2,dice:1,iou:1,precision:1,recall:1}),report)
  volume.measurements={size_mm:[1,1,1],volume_ml:.001,side:'右侧',z_range:[11,11]}
  const root=node('root')
  const app=renderer.createApp(load(resolve(__dirname,'Report.vue')),{volume,report:{...report,
    model:'2.5D U-Net',reference_state:'scored',reference_source:'seg',dice:2/3,iou:.5,precision:1,recall:.5}})
  const nodes=n=>[n,...n.children.flatMap(nodes)]
  const words=()=>nodes(root).map(n=>n.text).join(' ')
  const button=async text=>{nodes(root).find(n=>n.tag==='button' && n.text===text).props.onClick();await nextTick()}
  const aria=label=>nodes(root).find(n=>n.props['aria-label']===label)
  app.mount(root)
  await nextTick()
  assert.match(words(),/1\.0000.*0\.6667/)
  await button('2D 报告')
  assert.match(words(),/2D 预测结果.*1\.0000.*左侧.*0\.002 mL/)
  assert.doesNotMatch(words(),/0\.6667|右侧/)
  const pixels=aria('报告结果图').pixels.slice()
  await button('2.5D 报告')
  assert.match(words(),/2\.5D 预测结果.*0\.6667.*右侧.*0\.001 mL/)
  assert.notEqual(aria('报告结果图').pixels[4],pixels[4])
  aria('报告切片').props.onInput({target:{value:'1'}})
  await button('双模型对比')
  await button('差异')
  assert.match(words(),/第 16 层/)
  await button('2D 报告')
  assert.equal(aria('报告切片').props.value,1)
  app.unmount()
})

test('检查原始层号、掩码像素、空分数与损坏数据',()=>{
  const raw = data(), preview = decodePreview(raw,report)
  assert.equal(preview.z[1],15)
  assert.equal(preview.frame(0).mask[0],1)
  assert.equal(preview.frame(1).gray[3][0],70)
  assert.equal(score(null),'—')
  assert.equal(score(0),'0.0000')
  assert.throws(()=>decodePreview(raw.slice(1),report))
  assert.throws(()=>decodePreview(raw,{...report,peak_z:15}))
  assert.throws(()=>decodePreview(raw,{...report,foreground:0}))
  new Uint8Array(raw)[raw.byteLength-1] = 1
  assert.throws(()=>preview.frame(1))
})

test('报告说明预测效果和范围，三维失败不阻断结果，有效评分包括零分',async()=>{
  const Report=load(resolve(__dirname,'Report.vue'))
  for (const dice of [null,0,.9173]) {
    const root=node('root')
    const volume=decodePreview(data(),report)
    volume.measurements={volume_ml:.001,size_mm:[1,1,1],side:'右侧',z_range:[11,11]}
    const app=renderer.createApp(Report,{volume,report:{...report,dice,iou:.8,reference_state:'scored'}})
    app.mount(root)
    await nextTick()
    const nodes=n=>[n,...n.children.flatMap(nodes)]
    const content=nodes(root).map(n=>n.text).join(' ')
    assert.match(content,/就医提示/)
    assert.match(content,/右侧 · 第 12 层/)
    assert.match(content,/0.001 mL/)
    assert.match(content,/3D 生成失败，请查看 2D 结果/)
    assert.match(content,/本次分析了 2 层 MRI/)
    assert.doesNotMatch(content,/验证集|复核备注/)
    if (dice===null) {
      assert.doesNotMatch(content,/Dice|IoU/)
      assert.match(content,/没有完整、有效的对照结果/)
    } else {
      assert.match(content,/Dice/)
      assert.match(content,/IoU/)
      assert.ok(content.includes(score(dice)))
    }
    const image=nodes(root).find(n=>n.props['aria-label']==='报告结果图')
    const before=image.pixels
    nodes(root).find(n=>n.props['aria-label']==='报告切片').props.onInput({target:{value:'1'}})
    await nextTick()
    assert.ok(image.pixels && before && image.pixels[0]!==before[0])
    app.unmount()
  }
})

test('已存报告没有影像时仍展示结果。无参考、无效、空标注分别解释且不绘制评分',()=>{
  const Findings=load(resolve(__dirname,'Findings.vue'))
  for (const [state,why] of [['absent',/没有随影像保存参考标注/],['invalid',/未通过校验/],['empty',/分母为零/]]) {
    const root=node('root')
    const app=renderer.createApp(Findings,{report:{...report,reference_state:state,dice:.9,iou:.8}})
    app.mount(root)
    const words=n=>[n.text,...n.children.flatMap(words)]
    const content=words(root).join(' ')
    assert.match(content,why)
    assert.doesNotMatch(content,/Dice|IoU|精确率|召回率|0.9000/)
    app.unmount()
  }
})
test('整例报告和临时任务共用对照解释，区分漏分、多分和零分',()=>{
  const Findings=load(resolve(__dirname,'Findings.vue'))
  const scored={dice:.8,iou:2/3,precision:.8,recall:.8,reference_voxels:5,overlap_voxels:4}
  for (const fields of [{...scored,reference_state:'scored',reference_source:'seg'},
     {reference:{...scored,state:'scored',source:'seg'}}]) {
    const root=node('root')
    const app=renderer.createApp(Findings,{report:{...report,foreground:5,...fields}})
    app.mount(root)
    const words=n=>[n.text,...n.children.flatMap(words)]
    const content=words(root).join(' ')
    assert.match(content,/与上传的 seg 标注对照/)
    assert.match(content,/0.8000/)
    assert.match(content,/0.6667/)
    assert.match(content,/预测覆盖了参考标注的 80.00%/)
    assert.match(content,/标注内未覆盖 1 个体素，标注外多预测 1 个体素/)
    app.unmount()
  }
})

const {identify,verifySelection} = require('./import.js')
test('按本机 GLI 目录导入嵌套序列，拒绝同目录下混入其他编号或通道',()=>{
  const study='BraTS-GLI-00000-000'
  function volume(tag, modality, id='00000057') {
    const file=new File(['volume'], id+'_brain_'+modality+'.nii')
    Object.defineProperty(file,'webkitRelativePath',{value:study+'/'+study+'-'+tag+'.nii/'+file.name})
    return file
  }
  const group=[volume('t1n','t1'),volume('t1c','t1ce'),volume('t2w','t2')]
  const result=identify([...group,volume('t2f','flair')])
  assert.equal(result.files[3].name,study+'-t2f.nii')
  assert.throws(()=>identify([...group,volume('t2f','flair','00000058')]),/核对/)
  assert.throws(()=>identify([...group,volume('t2f','t2')]),/核对/)
})
test('BraTS 同次检查按模态识别，可不带标注，拒绝跨时间点与缺失通道',async()=>{
  const head=Buffer.alloc(352)
  head.write('n+1',344)
  const file=(key,visit='000')=>new File([head],'BraTS-GLI-00001-'+visit+'-'+key+'.nii')
  const images=['t2w','t2f','t1n','t1c'].map(k=>file(k))
  await verifySelection(identify(images))
  assert.equal(identify(images).hasSeg,false)
  assert.match(identify(images).detail,/未检测到 seg/)
  assert.equal(identify([...images,file('seg')]).hasSeg,true)
  assert.match(identify([...images,file('seg')]).detail,/已识别 seg/)
  assert.throws(()=>identify([...images,file('seg','001')]),/时间点/)
  assert.throws(()=>identify(images.slice(0,3)),/缺少 t1c/)
  assert.throws(()=>identify([...images,images[0]]),/重复/)
})
test('依据文件头检查 DICOM 和数组，拒绝伪装或混合上传',async()=>{
  const head=Buffer.alloc(132)
  head.write('DICM',128)
  const dcm=new File([head],'IM0001')
  const array=new File([Buffer.from([80,75,3,4])],'example.npz')
  assert.equal(identify([dcm]).kind,'dicom')
  assert.equal(identify([array]).kind,'array')
  await verifySelection(identify([dcm]))
  await verifySelection(identify([array]))
  assert.throws(()=>identify([dcm,array]))
  await assert.rejects(verifySelection(identify([new File([head],'bad.npy')])))
})

async function workflow(live) {
  const root=node('root')
  const all=n=>[n,...n.children.flatMap(all)]
  const find=(tag,text)=>all(root).find(n=>n.tag===tag && n.text===text)
  const aria=name=>all(root).find(n=>n.props['aria-label']===name)
  const href=prefix=>all(root).find(n=>n.props.href?.startsWith(prefix))
  const content=()=>all(root).map(n=>n.text).join(' ')
  const checkNavigation=active=>{
    const links=all(root).filter(n=>n.tag==='a')
    for (const route of ['#cases','#mri','#ai','#admin']) {
      assert.equal(links.filter(n=>n.props.href===route).length,1,route)
    }
    assert.deepEqual(links.filter(n=>n.props['aria-current']==='page').map(n=>n.props.href),[active])
    assert.ok(!href('#history') && !href('#inference'))
  }
  const wait=async condition=>{
    const end=Date.now()+(live ? 120000 : 4000)
    while(!condition() && Date.now()<end) {
      const error=all(root).find(n=>n.props.role==='alert')
      if (error) assert.fail(content().slice(-600))
      await new Promise(r=>setTimeout(r,25))
    }
    assert.ok(condition(),content().slice(-600))
  }
  let hash='#cases'
  global.window=Object.assign(new EventTarget(),{scrollTo(){}})
  global.location={get hash(){return hash},set hash(v){
    hash=v
    window.dispatchEvent(new Event('hashchange'))
  }}
  global.Document=class {}
  global.document=new Document()
  const http=global.fetch
  let loads=0, teachingReads=0, finishHealthCheck
  const item={id:cid,alias:'测试',state:'COMPLETED',latest_scan:sid,scans:[{id:sid,state:'COMPLETED'}]}
  global.fetch=async(path,opt)=>{
    if(path.endsWith('/preview')) loads++
    if(path==='/api/dicom/teaching') teachingReads++
    assert.notEqual(path,'/api/dicom/demo')
    if(live) return http('http://127.0.0.1:'+(process.env.MRI_WEB_PORT||5173)+path,opt)
    if(path==='/api/health') return Response.json({service:'backend',status:'up'})
    if(path==='/api/cases' && opt?.method!=='POST') return Response.json([item])
    if(path==='/api/inference/info') return new Promise(resolve=>{
      finishHealthCheck=()=>resolve(Response.json({threshold:0.5,model:'2D U-Net',device:'cpu'}))
    })
    if(path==='/api/dicom/teaching/availability') return Response.json({available:true})
    if(path==='/api/dicom/teaching') {
      const slice={rows:2,columns:2,low:0,high:100,spacing:[1,1]}
      const series=[27,32].map(n=>({modality:'MR',order:'geometry',slices:Array(n).fill(slice)}))
      const header=Buffer.from(JSON.stringify({study:{total:59},series}))
      const offset=4+header.length+(header.length%2)
      const packet=Buffer.alloc(offset+59*8,32)
      packet.writeUInt32LE(offset-4,0)
      header.copy(packet,4)
      return new Response(packet)
    }
    if(path.includes('/archive?')) {
      assert.equal(opt.method,'PUT')
      item.archived=path.endsWith('=true')
      return Response.json(item)
    }
    if(path.includes('/cases?')) return Response.json(path.includes('archived=true')===!!item.archived ? [item] : [])
    if(path.endsWith('/demo')) return Response.json({scan_id:sid},{status:202})
    if(path.endsWith('/preview')) return new Response(data())
    if(path.endsWith('/review')) return Response.json({...report,...JSON.parse(opt.body)})
    if(path.includes('/reports/')) return Response.json(report)
    return Response.json(item)
  }
  const App=load(resolve(__dirname,'../App.vue'))
  const app=renderer.createApp(App)
  app.mount(root)
  try {
    await wait(()=>href('#viewer/'))
    checkNavigation('#cases')
    assert.ok(aria('搜索病例') && !aria('运行 BraTS 示例并入库'))
    assert.doesNotMatch(content(),/导入 MRI 检查/)
    if (!live) {
      assert.ok(!aria('上一页') && !aria('下一页'))
      await aria('归档病例 测试').props.onClick()
      await wait(()=>content().includes('还没有病例'))
      checkNavigation('#cases')
      find('button','已归档').props.onClick()
      await wait(()=>aria('恢复病例 测试'))
      await aria('恢复病例 测试').props.onClick()
      await wait(()=>content().includes('暂无归档病例'))
      find('button','当前病例').props.onClick()
      await wait(()=>href('#report/'))
    }
    location.hash=href('#ai').props.href
    await nextTick()
    assert.ok(aria('开始 AI 分割')?.props.disabled)
    assert.ok(aria('选择分割文件') && !aria('选择检查文件夹'))
    checkNavigation('#ai')
    assert.ok(aria('运行 BraTS 示例并入库') && !aria('搜索病例'))
    location.hash=href('#mri').props.href
    await nextTick()
    assert.ok(aria('导入并阅片')?.props.disabled)
    checkNavigation('#mri')
    assert.ok(!aria('选择分割文件') && !aria('开始 AI 分割'))
    assert.ok(!content().includes('合成'))
    assert.equal(teachingReads,0)
    if (!live) {
      await wait(()=>href('#teaching'))
      location.hash=href('#teaching').props.href
      await wait(()=>aria('下一张'))
      assert.equal(teachingReads,1)
      assert.ok(content().includes('真实样例 · 59 张'))
      assert.equal(aria('切片序号').props.max,27)
      const stacks=all(root).filter(n=>n.props.class==='stack')
      stacks[1].props.onClick()
      await nextTick()
      assert.equal(aria('切片序号').props.max,32)
      assert.ok(!aria('开始 AI 分割'))
    }
    location.hash='#history'
    await wait(()=>href('#viewer/'))
    checkNavigation('#cases')
    location.hash='#inference'
    await wait(()=>aria('运行 BraTS 示例并入库'))
    checkNavigation('#ai')
    await aria('运行 BraTS 示例并入库').props.onClick()
    await wait(()=>aria('AI 分割叠加')?.pixels)
    const scanRoute=location.hash
    const left=()=>aria('MRI 灰度影像').pixels
    const right=()=>aria('AI 分割叠加').pixels
    function foreground(pixels) {
      let count=0
      for(let i=0;i<pixels.length;i+=4) if(pixels[i]!==pixels[i+1]) count++
      return count
    }
    const peak=foreground(right())
    assert.ok(peak>0)
    assert.equal(foreground(left()),0)
    const peakPixels=right()
    aria('显示 AI 分割').props['onUpdate:modelValue'](false)
    await nextTick()
    assert.deepEqual(right(),left())
    aria('显示 AI 分割').props['onUpdate:modelValue'](true)
    aria('分割不透明度').props['onUpdate:modelValue'](30)
    await nextTick()
    assert.equal(foreground(right()),peak)
    assert.ok(right().some((v,i)=>v!==peakPixels[i]))
    const flair=left()
    find('button','T1').props.onClick()
    await nextTick()
    assert.ok(left().some((v,i)=>v!==flair[i]))
    aria('下一层').props.onClick()
    await nextTick()
    const next=left()
    const reportRoute=href('#report/').props.href
    location.hash=reportRoute
    await nextTick()
    await wait(()=>aria('报告结果图')?.pixels)
    assert.deepEqual(aria('报告结果图').pixels,peakPixels)
    assert.equal(loads,1)
    if(live) {
      const id=scanRoute.split('/')[2]
      const r=await (await global.fetch('/api/reports/'+id)).json()
      assert.equal(peak,r.peak_pixels)
      assert.ok(content().includes(score(r.dice)) && content().includes(score(r.iou)))
      assert.doesNotMatch(content(),/验证集/)
      console.log('[OK] Vue: example, progress, modality, opacity, slice and result image',r.peak_z,peak)
    }
    assert.match(content(),/就医提示/)
    assert.ok(!aria('复核备注'))
    checkNavigation('#cases')
    const reviewRoute=href('#admin/').props.href
    assert.equal(reviewRoute,scanRoute.replace('#viewer/','#admin/'))
    location.hash=scanRoute
    await nextTick()
    assert.deepEqual(left(),next)
    assert.equal(loads,1)
    location.hash=href('#admin').props.href
    await wait(()=>content().includes('服务状态'))
    checkNavigation('#admin')
    assert.ok(!aria('搜索病例') && !href('#viewer/') && !href('#admin/'))
    if (!live) {
      await wait(()=>finishHealthCheck && content().includes('检测中'))
      assert.doesNotMatch(content(),/请检查启动窗口/)
      finishHealthCheck()
      await wait(()=>content().includes('阈值 0.50'))
    }
    location.hash=reviewRoute
    await wait(()=>aria('复核备注'))
    aria('复核备注').props['onUpdate:modelValue']('复核记录测试')
    await nextTick()
    await all(root).find(n=>n.tag==='form').props.onSubmit({preventDefault(){}})
    await wait(()=>content().includes('复核备注已保存'))
    if (!live) {
      location.hash='#mri'
      await wait(()=>aria('选择检查文件夹'))
      assert.ok(aria('导入并阅片').props.disabled)
      assert.ok(!aria('开始分割'))
      return
    }

    // 从重新挂载的报告页验证数据库中的备注，随后通过真实文件上传追加一层无标签检查。
    location.hash='#cases'
    await wait(()=>href('#report/'))
    location.hash=scanRoute.replace('#viewer/','#admin/')
    await wait(()=>aria('复核备注'))
    assert.equal(aria('复核备注').value,'复核记录测试')
    location.hash=reportRoute
    await wait(()=>aria('报告结果图')?.pixels)
    assert.equal(loads,2)
    const single=(await (await global.fetch('/api/cases?q=A')).json()).find(c=>c.alias==='演示 A')
    const path='/api/cases/'+single.id+'/scans/'+single.latest_scan+'/image'
    const file=new File([await (await global.fetch(path)).arrayBuffer()],'single.npy')
    // 通过内部 API 在同一病例追加旧数组，验证检查切换。
    const caseId=scanRoute.split('/')[1]
    const task=await (await global.fetch('/api/cases/'+caseId+'/scans',{method:'POST',
      headers:{'Content-Type':'application/octet-stream'},body:file})).json()
    location.hash='#viewer/'+caseId+'/'+task.scan_id
    await wait(()=>aria('AI 分割叠加')?.pixels && location.hash.startsWith('#viewer/'))
    assert.equal(aria('下一层').props.disabled,true)
    location.hash=href('#report/').props.href
    await nextTick()
    assert.match(content(),/就医提示/)
    assert.ok(!aria('复核备注'))
    aria('切换检查').props.onChange({target:{value:scanRoute.split('/')[2]}})
    await nextTick()
    await wait(()=>aria('报告结果图')?.pixels)
    assert.ok(!aria('复核备注'))
    assert.equal(foreground(aria('报告结果图').pixels),peak)
    console.log('[OK] Vue: saved review, reload, NPY upload, missing scores and scan history')
    location.hash='#mri'
    await wait(()=>aria('选择检查文件夹'))
    location.hash='#cases'
    await wait(()=>href('#viewer/'))
    console.log('[OK] Vue: switched to MRI and returned to cases')
    // 实际 DICOM 的一次导入、换序列和重开由 stored.test.cjs 在临时库中验证。
    if (process.env.MRI_BRATS_FOLDER) {
      const folder = process.env.MRI_BRATS_FOLDER
      const list = require('node:fs').readdirSync(folder).filter(n=>/\.nii(\.gz)?$/i.test(n))
      const inputs = list.map(n=>new File([readFileSync(resolve(folder,n))],n))
      const baseline = await (await global.fetch('/api/reports/'+scanRoute.split('/')[2])).json()
      for(const includeSeg of [true,false]) {
        const chosen=inputs.filter(f=>includeSeg || !/-seg\.nii/i.test(f.name))
        const body=new FormData()
        for (const file of chosen) body.append('files',file)
        const saved=await (await global.fetch('/api/cases/'+caseId+'/brats',{method:'POST',body})).json()
        location.hash='#viewer/'+caseId+'/'+saved.scan_id
        await wait(()=>aria('AI 分割叠加')?.pixels && location.hash.startsWith('#viewer/'))
        const id=location.hash.split('/')[2]
        const result=await (await global.fetch('/api/reports/'+id)).json()
        assert.equal(result.reference_state,includeSeg?'scored':'absent')
        assert.equal(result.dice,includeSeg?baseline.dice:null)
        assert.equal(result.foreground,baseline.foreground)
        assert.deepEqual(right(),peakPixels)
        console.log('[OK] BraTS NIfTI via Vue + Java + model',chosen.length,result.total,result.foreground,result.peak_z,result.dice)
      }
    }
  } finally { app.unmount(); global.fetch=http }
}

test('Vue 挂载、切层、透明度、切换报告并返回原层',()=>workflow(false))
if(process.env.MRI_PLATFORM_TEST==='1') test('临时库真实分割与历史回放',()=>workflow(true))
