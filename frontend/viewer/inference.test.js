import { test } from 'node:test'
import assert from 'node:assert/strict'
import { decode, draw } from './inference.js'

function sample(){
  return {id:'t1', index:2, z:77, size:4, foreground:3,
    gray:[0,1,2,3].map(k=>btoa(String.fromCharCode(...Array.from({length:16},(_,i)=>i+20*k)))),
    mask:btoa(String.fromCharCode(0x81,0x01))}
}
function canvas(){
  return {getContext(){return {
    createImageData:(x,y)=>({data:new Uint8ClampedArray(x*y*4)}),
    putImageData:img=>{this.data=img.data}
  }}}
}
test('高位优先解码，保持层号和前景计数',()=>{
  const f=decode(sample(),'t1',2,4)
  assert.equal(f.z,77)
  assert.deepEqual([...f.mask],[1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1])
})
test('拒绝旧任务、错层、截断数据和计数异常',()=>{
  for(const value of [{id:'other'},{index:1},{foreground:99},{mask:''},{gray:[]}]){
    assert.throws(()=>decode({...sample(),...value},'t1',2,4))
  }
})
test('四通道切换和透明度不会改变背景或前景位置',()=>{
  const f=decode(sample(),'t1',2,4),view=canvas()
  for(let ch=0;ch<4;ch++){
    for(const alpha of [0,65,100]){
      draw(view,f,ch,alpha)
      for(let i=0;i<16;i++){
        const rgb=[...view.data.slice(4*i,4*i+3)]
        const v=i+20*ch
        if(!f.mask[i] || !alpha)assert.deepEqual(rgb,[v,v,v])
        else if(alpha===100)assert.deepEqual(rgb,[255,172,65])
        else assert.ok(rgb[0]>rgb[1] && rgb[1]>rgb[2])
      }
    }
  }
})
