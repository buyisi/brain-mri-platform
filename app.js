
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)]
const paths={
 layers:'M2 7l10-5 10 5-10 5zm0 5 10 5 10-5M2 17l10 5 10-5',
 grid:'M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z',
 compare:'M12 2v20M8 5H3v14h5M16 5h5v14h-5M5 12h4m6 0h4',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9a3 3 0 1 1 4.5 2.6c-1.55.84-1.5 1.4-1.5 2.4M12 17v.15',
 git:'M9 22v-3.6c-3 .9-4 .2-5.4-2M15 22v-4a3.6 3.6 0 0 0-1-2.5C17 15 20.5 14 20.5 8.9a6.3 6.3 0 0 0-1.7-4.3c.2-.9.15-1.9-.2-2.7-1.7-.1-3.2.8-4 1.4a12 12 0 0 0-5.3 0c-1.2-.8-2.4-1.5-4-1.4-.4 1.2-.5 2-.2 2.9A6 6 0 0 0 3.5 9c0 4.8 3 6.1 6.6 6.5A3.8 3.8 0 0 0 9 18.4',
 scan:'M3 8V4a1 1 0 0 1 1-1h4m8 0h4a1 1 0 0 1 1 1v4m0 8v4a1 1 0 0 1-1 1h-4m-8 0H4a1 1 0 0 1-1-1v-4M2 12h20M7 9a5.7 5.7 0 0 1 10 0M7 15a5.7 5.7 0 0 0 10 0',
 file:'M6 2h8l5 5v15H5V2zm8 0v6h5M9 12h6m-6 4h6',
 database:'M20 5a8 3 0 1 1-16 0 8 3 0 0 1 16 0M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0',
 chart:'M3 4v16h18M6 15l4-6 4 4 6-8', prev:'M6 5v14m12-14L8 12l10 7z',next:'M18 5v14M6 5l10 7-10 7z',play:'M6 4v16l13-8z',pause:'M8 5v14M16 5v14',
 target:'M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0M12 1v5m0 12v5M1 12h5m12 0h5M12 11v2',
 shield:'M12 2 4 5v6c0 5 3.5 8.4 8 11 4.5-2.6 8-6 8-11V5zM9 12l2 2 4-5',
 close:'M6 6l12 12M6 18 18 6',max:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',min:'M9 3v6H3m18 0h-6V3m0 18v-6h6M3 15h6v6',
 reset:'M3 4v6h6M4 9a8.5 8.5 0 1 1 .6 8',eye:'M2 12Q12-3 22 12 12 27 2 12M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0',hide:'M3 3l18 18M6 6.5Q3 9 2 12q6 9 14 6M10 5q7-1 12 7l-3 4M9 10a3 3 0 0 0 4.5 4',
 minus:'M5 12h14',plus:'M5 12h14M12 5v14',cube:'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10',
 mouse:'M5 9a7 7 0 0 1 14 0v6a7 7 0 1 1-14 0zM12 6v4',cross:'M12 3v6m0 6v6M3 12h6m6 0h6M12 12v.01',
 print:'M6 8V3h12v5M6 17H3V8h18v9h-3M6 14h12v7H6zm11-3h1'
}
const icon=n=>`<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[n]}"/></svg>`
$$('[data-i]').forEach(e=>e.innerHTML=icon(e.dataset.i))
const tool=(action,label,i,cl='')=>`<button type="button" class="tool ${cl}" data-action="${action}" title="${label}" aria-label="${label}">${icon(i)}</button>`
const modes={two:'2D',context:'2.5D',multi:'多类别'},series={t1:'T1',t1ce:'T1ce',t2:'T2',flair:'FLAIR'}
const colors={ET:'#ff5261',NCR:'#ae88ff',ED:'#ff9d39',Tumor:'#ff744b',two:'#56b6ff',context:'#ffa449',both:'#3cd7b9',ref:'#6fe9ff'}
const rgb=Object.fromEntries(Object.entries(colors).map(([k,s])=>[k,[1,3,5].map(i=>parseInt(s.slice(i,i+2),16))]))
const areas={ED:'水肿 / 浸润区',ET:'增强肿瘤',NCR:'坏死核心'},classes=['','NCR','ED','ET']
const sz=224,n=sz*sz,voxels={},assets={},imgs={},stats={},dataCache={}
const state={tab:'analyze',model:'multi',ch:'flair',idx:75,visible:{ET:true,ED:true,NCR:true,Tumor:true},brain:true,opacity:.65,zoom:1,dx:0,dy:0,reference:false,mask:true,readMask:false,diff:false,contrast:1,bright:0}
let study,labels,playing=0,three=null,version=0,timer=0,cam=null,hot=null,refCounts={},difference=[],multiRows={},loading3d=null
const bit=(p,mode)=>mode==='two'?p&1:mode==='context'?p>>1&1:mode==='multi'?p>>2&3:p>>4
const fmt=x=>(x/1000).toFixed(3), score=x=>Number.isFinite(x)?x.toFixed(4):'—', pct=x=>Number.isFinite(x)?(x*100).toFixed(2)+'%':'—'
const clamp=(v,lo,hi)=>Math.min(hi,Math.max(lo,v))
const codeZ=()=>study.slices[state.idx]+1
const range=m=>m.z_range.map(x=>x+1).join('–')+' 层'
const size=m=>m.size_mm.join(' × ')+' mm'
const selected=()=>state.tab==='compare'?'two':state.model
const colorsFor=k=>k==='two'&&state.tab==='compare'?colors.two:k==='context'&&state.tab==='compare'?colors.context:colors.Tumor
function notify(s){$('#toast').textContent=s;$('#toast').classList.add('show');clearTimeout(timer);timer=setTimeout(()=>$('#toast').classList.remove('show'),2800)}
async function fetchData(p){
 const r=await fetch('./data/'+p+'.bin')
 if(!r.ok)throw Error('asset '+p)
 const content=await r.arrayBuffer()
 if(new Uint8Array(content)[0]!==31)return content
 return new Response(new Blob([content]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
}
const binary=k=>assets[k]??=(fetchData(k).catch(e=>{delete assets[k];throw e}))
async function channel(k){
 if(imgs[k])return
 const a=new Uint8Array(await binary(k))
 if(a.length!==labels.length)throw Error('bad channel')
 imgs[k]=a
}
function metrics(tp,a,b){return {tp,a,b,dice:2*tp/(a+b),iou:tp/(a+b-tp),precision:tp/a,recall:tp/b}}
function compute(){
 if(labels.length!==n*study.slices.length)throw Error('grid')
 const diff=Array(study.slices.length).fill(0), both=[0,0,0,0], hits=[0,0,0,0], pred=[0,0,0,0], truth=[0,0,0,0]
 for(const k of Object.keys(modes)){
  const v=study.models[k];let tp=0,a=0,b=0;v.counts=[]
  for(let j=0;j<study.slices.length;j++){
   let c=0
   for(let i=j*n;i<(j+1)*n;i++){
    const p=labels[i],r=p>>4,t=bit(p,k)
    if(t){a++;c++;if(r)tp++}if(r)b++
    if(k==='multi'){
     pred[t]++;truth[r]++;if(t===r)hits[t]++
     const code=p&3;both[code]++;if(code===1||code===2)diff[j]++
    }
   }
   v.counts.push(c)
  }
  if(Math.round(v.volume_ml*1000)!==a||v.counts[v.peak]!==Math.max(...v.counts))throw Error('wrong volume')
  stats[k]=metrics(tp,a,b)
 }
 for(let i=1;i<4;i++)multiRows[classes[i]]=metrics(hits[i],pred[i],truth[i])
 difference=diff;refCounts=both
}
function opts(items,value,prop,cl=''){return `<div class="btns ${cl}">${Object.entries(items).map(([k,v])=>`<button data-${prop}="${k}" class="${k===value?'active':''}" aria-pressed="${k===value}">${v}</button>`).join('')}</div>`}
const sw=(code,name,val)=>`<button data-action="${code}" class="inline ${val?'on':''}" aria-pressed="${val}"><i class="switch"></i>${name}</button>`
const mods=()=>opts(series,state.ch,'ch')
function view2(k,label,mode,ch){
 return `<article class="view panel" data-kind="${k}" data-display="${mode}" data-series="${ch}">
 <div class="bar"><div class="panelTitle">${icon('scan')}${label}</div><div class="tools">${state.tab==='read'?'':mods()}${tool('expand','全屏显示','max')}</div></div>
 <div class="scan"><canvas class="frame" aria-label="${label}，滚轮切层，拖动平移"></canvas><span class="edge west">R</span><span class="edge east">L</span><span class="edge north">A</span><span class="edge south">P</span><div class="scale">20 mm</div><div class="axisLabel"></div><div class="pending"><span class="spinner"></span></div></div>
 <div class="viewFoot"><div class="tools">${tool('out','缩小','minus')}<span class="zoomValue">100%</span>${tool('in','放大','plus')}<span class="divide"></span>${tool('reset2d','重置图像','reset')}</div><div class="tools">${sw('mask','分割叠加',state.tab==='read'?state.readMask:state.mask)}</div></div></article>`
}
function view3(){
 return `<article class="view panel" data-kind="volume"><div class="bar"><div class="panelTitle">${icon('cube')}三维重建</div><div class="tools">${sw('brain','脑表面',state.brain)}<span class="divide"></span>${tool('reset3d','重置视角','reset')}${tool('expand','全屏显示','max')}</div></div>
 <div class="stage3d"><canvas aria-label="三维脑表面与预测肿瘤，拖动旋转，点击肿瘤定位切片"></canvas><div class="compass"></div><div class="pending"><span class="spinner"></span>正在加载三维表面</div></div>
 <div class="viewFoot"><span class="cKey">${icon('mouse')} 拖动旋转 · 滚轮缩放 · 右键平移</span><button class="inline" data-action="hint3">${icon('cross')}点击病灶定位</button></div></article>`
}


const dot=color=>`<i class="dot" style="background:${color}"></i>`
const rail=(name,label,value,min,max,unit)=>`<label class="opacity">${label}<input type="range" data-adjust="${name}" aria-label="${label}" min="${min}" max="${max}" value="${value}"><output>${value}${unit}</output></label>`
const alpha=()=>rail('opacity','叠加透明度',Math.round((1-state.opacity)*100),0,100,'%')
const scorePanel=q=>`<div class="scores"><div><span>Dice</span><strong>${score(q.dice)}</strong></div><div><span>IoU</span><strong>${score(q.iou)}</strong></div><div><span>精确率</span><strong>${pct(q.precision)}</strong></div><div><span>召回率</span><strong>${pct(q.recall)}</strong></div></div>`
const outlineButton=()=>`<button class="textButton" data-action="ref" aria-pressed="${state.reference}" title="在切片上叠加青色人工标注轮廓">${icon(state.reference?'hide':'eye')}${state.reference?'隐藏轮廓':'标注轮廓'}</button>`
function side(){
 const s=state,m=study.models[s.model],q=stats[s.model]
 const areasList=s.model==='multi'?areas:{Tumor:'全肿瘤'}
 const rows=Object.entries(areasList).map(([name,title])=>({name,title,a:name==='Tumor'?q.a:multiRows[name].a}))
 let html=''
 if(s.tab==='analyze'){
  html=`<div class="section"><h2 class="modelTitle">分割模型</h2>${opts(modes,s.model,'model','models')}
  <div><div class="volumeLabel">全肿瘤体积 <span class="tiny">· WT</span></div><div class="volume">${fmt(q.a)}<small>mL</small></div></div>
  <div class="line">空间范围<b>${size(m)}</b></div><div class="line">位置<b>${m.side} · ${range(m)}</b></div></div>
  <div class="section grow"><div class="scoreTitle"><h2>${s.model==='multi'?'肿瘤分区':'预测区域'}</h2><span class="tiny">体积 / mL</span></div>
  <div class="stack">${rows.map(({name,a})=>`<span style="flex:${a};background:${colors[name]}"></span>`).join('')}</div>
  ${rows.map(({name,title,a})=>`<div class="row ${s.visible[name]?'':'off'}"><span>${dot(colors[name])}${title} <small class="tiny">${name==='Tumor'?'WT':name}</small></span>
    <span class="num">${fmt(a)}${tool('region:'+name,(s.visible[name]?'隐藏':'显示')+title,s.visible[name]?'eye':'hide','eye')}</span></div>`).join('')}
  ${alpha()}</div><div class="section grow"><div class="scoreTitle"><h2>标注对照</h2>${outlineButton()}</div>${scorePanel(q)}</div>`
 }else if(s.tab==='read'){
  html=`<div class="section"><h2>多序列同步阅片</h2><div class="line">当前层<b id="readZ">${codeZ()} / 155</b></div><div class="line">体素间距<b>1 × 1 × 1 mm</b></div><div class="line">视图<b>轴位 · LPS</b></div><div class="line">保留层数<b>${study.slices.length} 层</b></div></div>
  <div class="section grow"><h2>显示设置</h2>${rail('bright','亮度',s.bright,-80,80,'')}${rail('contrast','对比度',Math.round(s.contrast*100),30,220,'%')}
  <div class="line"><span class="cKey">${icon('scan')} 缩放</span><div class="tools">${tool('out','缩小','minus')}<span class="zoomValue">${Math.round(s.zoom*100)}%</span>${tool('in','放大','plus')}</div></div>
  <button class="ghost" data-action="reset2d">${icon('reset')}重置图像</button></div>
  <div class="section grow"><div class="scoreTitle"><h2>${modes[s.model]} 分割</h2>${outlineButton()}</div>
  <button class="ghost ${s.readMask?'active':''}" data-action="mask">${icon('layers')}${s.readMask?'隐藏':'显示'}预测掩码</button>
  <p>四个序列共用同一原图层号。滚动切层，按住左键平移，双击图像可单独放大。</p></div>`
 }else{
  const a=stats.two,b=stats.context
  html=`<div class="section grow"><h2>同层对比</h2><div class="compareTable"><span>全肿瘤</span><b style="color:${colors.two}">2D</b><b style="color:${colors.context}">2.5D</b>
  ${[['体积 mL',fmt(a.a),fmt(b.a)],['Dice',score(a.dice),score(b.dice)],['IoU',score(a.iou),score(b.iou)],['精确率',pct(a.precision),pct(b.precision)],['召回率',pct(a.recall),pct(b.recall)]].map(r=>r.map(v=>`<span>${v}</span>`).join('')).join('')}</div></div>
  <div class="section grow"><h2>预测差异</h2><div class="stack">${[1,3,2].map(i=>`<span style="flex:${refCounts[i]};background:${[null,colors.two,colors.context,colors.both][i]}"></span>`).join('')}</div>
  ${['仅 2D','仅 2.5D','两者重叠'].map((t,i)=>`<div class="row"><span>${dot([colors.two,colors.context,colors.both][i])}${t}</span><b>${fmt(refCounts[i+1])} mL</b></div>`).join('')}
  <button data-action="diff" class="ghost ${s.diff?'active':''}">${icon('compare')}${s.diff?'恢复并排对比':'显示差异叠加'}</button>${alpha()}</div>
  <div class="section"><div class="scoreTitle"><h2>参考标注</h2>${outlineButton()}</div><p>两种模型使用同一检查和 0.50 阈值。差异颜色只表示模型间的分歧。</p></div>`
 }
 $('#side').innerHTML=html
}
function drawPixel(canvas,ch,mode,idx,opt={}){
 const gray=imgs[ch],g=canvas.getContext('2d'),canvasWidth=g.canvas.width,canvasHeight=g.canvas.height
 if(!gray)return
 const tmp=document.createElement('canvas');tmp.width=sz;tmp.height=sz
 const tx=tmp.getContext('2d'),image=tx.createImageData(sz,sz),a=image.data, start=idx*n, s=state
 const show=opt.report|| (s.tab==='read'?s.readMask:s.mask)
 const ref=s.reference&&!opt.report
 const lookup=Array.from({length:64},(_,p)=>{
  if(!show)return null
  if(mode==='diff')return [null,rgb.two,rgb.context,rgb.both][p&3]
  const v=bit(p,mode)
  if(!v)return null
  const name=mode==='multi'?classes[v]:'Tumor'
  if(!opt.report&&s.tab!=='compare'&&!s.visible[name])return null
  return mode!=='multi'&&s.tab==='compare'&&!opt.report?rgb[mode]:rgb[name]
 })
 for(let i=0;i<n;i++){
  const j=start+i,o=i*4,v=gray[j],pixel=labels[j]
  let val=opt.report?v:v?clamp((v-128)*s.contrast+128+s.bright,0,255):0
  let color=lookup[pixel],k=opt.report?.60:s.opacity
  if(color&&k>0&&(lookup[labels[j+1]]!==color||lookup[labels[j-1]]!==color||lookup[labels[j+sz]]!==color||lookup[labels[j-sz]]!==color))k=Math.min(1,k*1.55)
  if(ref&&pixel>=16&&(labels[j-1]<16||labels[j+1]<16||labels[j-sz]<16||labels[j+sz]<16)){color=rgb.ref;k=1}
  if(color){a[o]=val+(color[0]-val)*k;a[o+1]=val+(color[1]-val)*k;a[o+2]=val+(color[2]-val)*k}
  else a[o]=a[o+1]=a[o+2]=val
  a[o+3]=255
 }
 tx.putImageData(image,0,0)
 const W=canvasWidth,H=canvasHeight,S=Math.min(W,H)*(opt.report?1:s.zoom)
 g.fillStyle='#000';g.fillRect(0,0,W,H);g.imageSmoothingQuality='high';g.drawImage(tmp,(W-S)/2+(opt.report?0:s.dx*S),(H-S)/2+(opt.report?0:s.dy*S),S,S)
}
function paintFrames(){
 for(const v of $$('.view[data-series]')){
  const c=v.querySelector('canvas'),ch=v.dataset.series, w=c.clientWidth,h=c.clientHeight,d=Math.min(devicePixelRatio,2)
  if(!imgs[ch]||!w||!h)continue
  c.width=Math.round(w*d);c.height=Math.round(h*d)
  drawPixel(c,ch,v.dataset.display,state.idx)
  v.querySelector('.scale').style.width=Math.min(w*.6,20*Math.min(w,h)*state.zoom/sz)+'px'
  v.querySelector('.axisLabel').textContent='第 '+codeZ()+' 层'
  v.querySelector('.pending').hidden=true
  const label=v.querySelector('.chip');if(label)label.remove()
  if(state.reference)v.querySelector('.scan').insertAdjacentHTML('beforeend',`<div class="chip">${dot(colors.ref)}参考标注</div>`)
 }
 $$('.zoomValue').forEach(e=>e.textContent=Math.round(state.zoom*100)+'%')
}
function bindFrames(){
 $$('.scan').forEach(el=>{
  observer.observe(el)
  el.onwheel=e=>{e.preventDefault(); if(e.ctrlKey)zoom(e.deltaY>0?-.15:.15);else {stop();move(state.idx+Math.sign(e.deltaY))}}
  el.ondblclick=()=>expand(el.closest('.view'))
  let drag
  el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,dx:state.dx,dy:state.dy}}
  el.onpointermove=e=>{if(!drag)return;const l=state.zoom*Math.min(el.clientHeight,el.clientWidth);state.dx=clamp(drag.dx+(e.clientX-drag.x)/l,-.44,.44);state.dy=clamp(drag.dy+(e.clientY-drag.y)/l,-.44,.44);paintFrames()}
  el.onpointerup=el.onpointercancel=()=>{drag=null}
 })
}
function zoom(v){state.zoom=clamp(Math.round((state.zoom+v)*100)/100,.65,4);paintFrames()}
const observer=new ResizeObserver(()=>paintFrames())
function expand(v){
 const btn=v.querySelector('[data-action=expand]'),big=v.classList.toggle('big')
 btn.innerHTML=icon(big?'min':'max');btn.title=big?'退出全屏':'全屏显示';btn.setAttribute('aria-label',btn.title)
 stop();paintFrames()
}
function mount(){
 const ver=++version
 if(three){cam=three.snapshot();three.destroy();three=null}
 observer.disconnect()
 const s=state
 $$('.mobileModels').forEach(x=>x.remove())
 $$('.top nav button').forEach(b=>{b.classList.toggle('active',b.dataset.tab===s.tab);b.setAttribute('aria-pressed',b.dataset.tab===s.tab)})
 $('#work').dataset.view=s.tab
 const views=$('#views')
 views.className='views '+(s.tab==='read'?'readGrid':s.tab==='compare'?'comparePanels':'')
 if(s.tab==='read')views.innerHTML=Object.entries(series).map(([ch,v])=>view2(ch,ch==='t1ce'?'T1ce · 增强':v,s.model,ch)).join('')
 if(s.tab==='compare')views.innerHTML=view2('a','2D 预测','two',s.ch)+view2('b',s.diff?'预测差异':'2.5D 预测',s.diff?'diff':'context',s.ch)
 if(s.tab==='analyze'){
  views.insertAdjacentHTML('beforebegin',opts(modes,s.model,'model','mobileModels'))
  views.innerHTML=view2('a','轴位切片',s.model,s.ch)+view3()
  loading3d=Promise.all([import('./volume.js'),binary('brain'),binary(s.model)]).then(([module,brain,tumor])=>{
   if(version!==ver)return
   three=module.viewer($('.stage3d canvas'),$('.compass'),brain,tumor,{...s,colors,camera:cam,pick(z,name){
    const mode=state.model
    const valid=study.slices.map((value,i)=>i).filter(i=>study.models[mode].counts[i]>0 && (name==='Tumor'||labels.subarray(i*n,(i+1)*n).some(p=>classes[bit(p,mode)]===name)))
    if(!valid.length)return
    const index=valid.reduce((i,j)=>Math.abs(z-study.slices[j])<Math.abs(z-study.slices[i])?j:i)
    stop();move(index,false)
    const big=$('.view.big');if(big)expand(big)
    if(innerWidth<=760)$('#views').scrollIntoView({block:'center'})
   }})
   $('.stage3d .pending').hidden=true
  }).catch(e=>{if(ver===version){$('.stage3d .pending').innerHTML='3D 生成失败，请查看 2D 结果';console.warn('3D',e)}})
 }
 side();bindFrames();updateFrames();chart();move(s.idx,false)
}
async function updateFrames(){
 const ver=version
 for(const el of $$('.view[data-series]')){
   const ch=state.tab==='read'?el.dataset.series:state.ch;el.dataset.series=ch
   if(!imgs[ch]){const pending=el.querySelector('.pending');pending.hidden=false;pending.classList.remove('retry');pending.innerHTML='<span class="spinner"></span>';el.querySelector('canvas').width=1}
   channel(ch).then(()=>{if(ver===version&&ch===el.dataset.series)paintFrames()}).catch(()=>{
    if(ver===version&&ch===el.dataset.series){const p=el.querySelector('.pending');p.classList.add('retry');p.innerHTML='<button class="ghost" data-action="retry">加载失败，重新读取</button>'}
   })
 }
 $$('[data-ch]').forEach(e=>{e.classList.toggle('active',e.dataset.ch===state.ch);e.setAttribute('aria-pressed',e.classList.contains('active'))})
}


function chart(){
 const c=$('#area'), d=Math.min(devicePixelRatio,2),w=c.clientWidth,h=c.clientHeight
 c.width=w*d;c.height=h*d
 const g=c.getContext('2d');g.scale(d,d)
 const counts=state.tab==='compare'?[study.models.two.counts,study.models.context.counts]:[study.models[state.model].counts],peak=Math.max(...counts.flat(),1)
 $('#chartLabel').textContent=state.tab==='compare'?'2D / 2.5D':'全肿瘤面积'
 g.strokeStyle='#33455a';g.beginPath();g.moveTo(0,h-1);g.lineTo(w,h-1);g.stroke()
 for(let x=0;x<w;x+=Math.max(1,w/80)){g.fillStyle='#293b4c';g.fillRect(x,h-5,1,5)}
 counts.forEach((series,idx)=>{
   const col=state.tab==='compare'?(idx?colors.context:colors.two):'#4fdfc6'
   const fill=g.createLinearGradient(0,0,0,h);fill.addColorStop(0,col+'95');fill.addColorStop(1,col+'18')
   const path=new Path2D()
   series.forEach((y,i)=>path.lineTo(i*w/(series.length-1),h-1-(h-4)*y/peak))
   g.strokeStyle=col;g.lineWidth=1.6;g.stroke(path)
   path.lineTo(w,h);path.lineTo(0,h);path.closePath();g.fillStyle=fill;g.fill(path)
 })
 const z=study.slices
 $('#ticks').innerHTML=[z[0]+1,30,50,70,90,110,130,z.at(-1)+1].filter((x,i)=>w>450||[0,2,4,7].includes(i)).map(v=>`<span style="left:${100*z.indexOf(v-1)/(z.length-1)}%">${v}</span>`).join('')
}
function move(index,flash=true){
 state.idx=clamp(index,0,study.slices.length-1)
 $('#slice').value=state.idx;$('#slice').setAttribute('aria-valuetext','原图第 '+codeZ()+' 层')
 $('#current').textContent=codeZ()
 $('#needle').style.left=state.idx*100/(study.slices.length-1)+'%'
 $('#prev').disabled=state.idx===0;$('#next').disabled=state.idx===study.slices.length-1
 if($('#readZ'))$('#readZ').textContent=codeZ()+' / 155'
 paintFrames();if(flash)three?.flash(study.slices[state.idx])
}
function stop(){
 clearInterval(playing);playing=0;$('#play').innerHTML=icon('play')
 $('#play').title='连续播放';$('#play').setAttribute('aria-label','连续播放')
}
function play(){
 if(playing){stop();return}
 if(state.idx===study.slices.length-1)move(0)
 $('#play').innerHTML=icon('pause');$('#play').title='暂停';$('#play').setAttribute('aria-label','暂停')
 playing=setInterval(()=>{if(state.idx>=study.slices.length-1)stop();else move(state.idx+1)},180)
}
function popup(title,body){
 stop();$('#dialogName').textContent=title;$('#dialogBody').innerHTML=body;$('#dialog').showModal()
}
function report(){
 const k=selected(),m=study.models[k],q=stats[k],cmp=state.tab==='compare'
 const table=cmp?[['2D · WT',stats.two],['2.5D · WT',stats.context]]:[['全肿瘤 WT',q],...(k==='multi'?Object.entries(areas).map(([x,t])=>[x,multiRows[x]]):[])]
 const description=(model)=>{
  const v=study.models[model],a=stats[model]
  return `<h3>${modes[model]} · 预测范围</h3><p>在 ${study.slices.length} 个有效层中，有 ${v.counts.filter(Boolean).length} 层检测到预测前景，位于原图第 ${range(v)}，${v.side}。第 ${study.slices[v.peak]+1} 层截面积最大，为 ${v.counts[v.peak].toLocaleString()} mm²。包围盒为 ${size(v)}，依次为左右、前后、上下。</p><p>相对于本次参考标注，漏分 ${fmt(a.b-a.tp)} mL，多分 ${fmt(a.a-a.tp)} mL。${a.a<a.b?'预测体积比标注小':'预测体积比标注大'} ${fmt(Math.abs(a.a-a.b))} mL。</p>`
 }
 popup('分割报告',`<div class="tiny">示例检查 01　/　BraTS 2023 GLI　/　${cmp?'双模型对比':modes[k]+' 分割'}</div>
 <div class="snapshot"><canvas width="448" height="448"></canvas><div><span class="muted">${cmp?'2D 与 2.5D 预测体积':'全肿瘤预测体积'}</span><br><strong>${fmt(q.a)}${cmp?' / '+fmt(stats.context.a):''} mL</strong>
 <p>参考标注 ${fmt(q.b)} mL</p><p>图示 ${modes[k]} · FLAIR 第 ${study.slices[m.peak]+1} 层</p></div></div>
 ${description(k)}${cmp?description('context'):''}
 <h3>与人工标注对照</h3><table><thead><tr><th>区域</th><th>体积 mL</th><th>Dice</th><th>IoU</th><th>召回率</th></tr></thead><tbody>${table.map(([name,a])=>`<tr><td>${name}</td><td>${fmt(a.a)}</td><td>${score(a.dice)}</td><td>${score(a.iou)}</td><td>${pct(a.recall)}</td></tr>`).join('')}</tbody></table>
 <p>${!cmp&&k==='multi'?'WT 是坏死核心（NCR）、水肿或浸润区（ED）及增强肿瘤（ET）的并集。':''}指标按本例三维体素计算，反映与标注的重合程度，不能代表模型的总体表现。</p>
 <h3>计算说明</h3><p>四模态配准输入，CPU 预先推理。${cmp?'两种模型使用相同输入和阈值 0.50。':'推理阈值 0.50，模型取自第 '+m.epoch+' 轮。'}参考标注仅参与推理后的对照。体积按 1 mm³ 体素计数，与三维显示精度和分区显隐无关。</p>
 <p class="tiny" style="margin-top:14px">仅供研究与工程验证，不构成诊断意见。请由专业医生结合原始影像和临床资料复核。</p><div class="reportActions"><button class="ghost" data-action="close">关闭</button><button class="primary" data-action="print">${icon('print')}打印报告</button></div>`)
 drawPixel($('.snapshot canvas'),'flair',k,m.peak,{report:true})
}
function guide(){
 popup('工作站使用说明',`<h3>研究数据</h3><p>本页使用一例获授权的 BraTS 2023 GLI 去标识化检查，展示配准后的四个 MRI 序列，以及该检查的真实预计算结果。在线版仅供回放，不接收上传，不连接病例库。浏览器可读取演示所需的切片、标注和表面数据。</p>
 <h3>切片与显示</h3><p>原始网格为 240 × 240 × 155，保留第 ${study.slices[0]+1} 至 ${study.slices.at(-1)+1} 层，共 ${study.slices.length} 层。图像以 224 × 224 窗口显示。左侧 R 和右侧 L 表示受检者的右、左。滚轮或方向键切层，拖动平移，双击放大。面积曲线显示各层的全肿瘤预测面积。</p>
 <h3>三维联动</h3><p>脑表面取自本次检查的 T1ce，分割表面取自当前模型的预测掩码。切换层号时平面短暂高亮。拖动旋转，滚轮缩放，右键或双指平移，点选肿瘤可定位到对应切片。表面仅提供空间参照。</p>
 <h3>模型与标注</h3><p>2D 使用当前层的四个序列，2.5D 同时使用相邻层。多类别模型将区域分为 ED、ET 和 NCR。启用“标注轮廓”查看青色参考边界。模型对比页的差异颜色表示两个预测的交集和各自独有的区域。所有模型在相同输入上使用 CPU 推理，阈值为 0.50。</p>
 <div class="reportActions"><button class="primary" data-action="close">知道了</button></div>`)
}
function bind(){
 $('#slice').max=study.slices.length-1
 $('#prev').onclick=()=>{stop();move(state.idx-1)}
 $('#next').onclick=()=>{stop();move(state.idx+1)}
 $('#play').onclick=play
 $('#peak').onclick=()=>{stop();move(study.models[selected()].peak)}
 $('#report').onclick=report
 $('#guide').onclick=guide
 $('#close').onclick=()=>$('#dialog').close()
 $('#dialog').onclick=e=>{if(e.target===$('#dialog'))$('#dialog').close()}
 document.addEventListener('keydown',e=>{
  if($('#dialog').open)return
  if(e.key==='Escape'&&$('.view.big'))expand($('.view.big'))
  if(e.target.matches('input'))return
  if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();stop();move(state.idx+(e.key==='ArrowRight'?1:-1))}
 })
 document.addEventListener('input',e=>{
  const t=e.target
  if(t.id==='slice'){stop();move(+t.value);return}
  const prop=t.dataset.adjust
  if(prop){state[prop]=prop==='opacity'?1-t.value/100:prop==='bright'?+t.value:t.value/100;t.nextElementSibling.textContent=t.value+(prop==='bright'?'':'%');paintFrames()}
 })
 document.addEventListener('click',e=>{
  const b=e.target.closest('button');if(!b)return
  const {tab,model,ch,action}=b.dataset
  if(tab&&tab!==state.tab){stop();state.tab=tab;state.bright=0;state.contrast=1;state.dx=state.dy=0;state.zoom=1;state.mask=true;state.reference=false;mount()}
  if(model&&model!==state.model){stop();state.model=model;state.mask=true;mount()}
  if(ch){state.ch=ch;updateFrames()}
  if(!action)return
  switch(action){
   case 'close':$('#dialog').close();break
   case 'print':window.print();break
   case 'expand':expand(b.closest('.view'));break
   case 'retry':updateFrames();break
   case 'in':zoom(.15);break
   case 'out':zoom(-.15);break
   case 'reset2d':state.zoom=1;state.dx=state.dy=state.bright=0;state.contrast=1;side();paintFrames();break
   case 'brain':state.brain=!state.brain;b.classList.toggle('on',state.brain);b.setAttribute('aria-pressed',state.brain);three?.state(state);break
   case 'reset3d':three?.reset();break
   case 'hint3':three?.flash(study.slices[state.idx]);notify('点击三维病灶，切片将跳转到相同层面');break
   case 'ref':state.reference=!state.reference;side();paintFrames();break
   case 'diff':state.diff=!state.diff;state.mask=true;mount();break
   case 'mask':{
    const prop=state.tab==='read'?'readMask':'mask';state[prop]=!state[prop]
    if(state.tab==='read')side()
    $$('.view [data-action=mask]').forEach(el=>{el.classList.toggle('on',state[prop]);el.setAttribute('aria-pressed',state[prop])})
    paintFrames();break
   }
  }
  if(action.startsWith('region:')){
    const k=action.split(':')[1];state.visible[k]=!state.visible[k];side();paintFrames();three?.state(state)
  }
 })
 new ResizeObserver(chart).observe($('#track'))
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()})
}
async function init(){
 try{
  const [s,l,f]=await Promise.all([fetch('./data/study.json').then(r=>r.json()),binary('labels'),binary('flair')])
  study=s;labels=new Uint8Array(l);imgs.flair=new Uint8Array(f)
  if(f.byteLength!==l.byteLength)throw Error('size')
  compute();state.idx=study.models.multi.peak
  bind();mount();$('#loading').hidden=true
 }catch(err){console.error(err);$('#loading').innerHTML='<div>影像读取失败，请检查网络或使用新版浏览器。<button class="primary">重新加载</button></div>';$('#loading button').onclick=()=>location.reload()}
}
init()

