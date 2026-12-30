import test from 'node:test'
import assert from 'node:assert/strict'
import {createImage, defaultWindow, distance, toVoi, unpack, validateFiles} from './series.js'

// 本组只测库的灰度表和坐标变换，在 Node 中无需浏览器绘图。
globalThis.window = globalThis
globalThis.document = {createElement: () => ({})}
const cs = (await import('cornerstone-core')).default
const frame = {
  columns:2, rows:2, signed:true, slope:2, intercept:-100, spacing:[0.5, 2],
  minimum:-50, maximum:200, low:-200, high:300, width:401, center:0.5,
}
const series = {low:-200, high:300, slices:[frame]}

test('解码有符号的原始灰度值，拒绝截断数据', () => {
  const text = JSON.stringify({series:[series]})
  const data = new TextEncoder().encode(text.padEnd(text.length + text.length%2))
  const buf = new ArrayBuffer(4 + data.length + 8)
  new DataView(buf).setUint32(0, data.length, true)
  new Uint8Array(buf, 4, data.length).set(data)
  new Int16Array(buf, 4 + data.length).set([-50, 0, 50, 200])
  const slice = unpack(buf).series[0].slices[0]
  assert.deepEqual([...slice.pixels], [-50, 0, 50, 200])
  assert.throws(() => unpack(buf.slice(0, -2)))
})

test('Cornerstone 灰度表应用斜率、截距、窗宽窗位与反色', () => {
  const image = createImage({...frame, pixels:new Int16Array(4)}, 'test', defaultWindow(series, frame))
  const lut = (width,center,invert=false) => {
    const v = toVoi({width,center})
    return cs.generateLut(image,v.windowWidth,v.windowCenter,invert).slice()
  }
  const original = lut(401,0.5)
  assert.deepEqual([original[0],original[100],original[200]], [0,128,255])
  assert.equal(lut(401,100.5)[100],64)
  assert.equal(lut(801,0.5)[200],191)
  assert.equal(lut(401,0.5,true)[0],255)
})

test('像素坐标经过缩放和平移后可逆', () => {
  const image = createImage({...frame, pixels:new Int16Array(4)}, 'test', frame)
  const canvas = {width:720, height:640}, element = new EventTarget()
  const viewport = cs.getDefaultViewport(canvas, image)
  cs.addEnabledElement({canvas,element,viewport,image})
  const p = {x:1.3,y:0.6}
  const a = cs.pixelToCanvas(element,p)
  viewport.translation = {x:5, y:-7}
  viewport.scale *= 2
  const b = cs.pixelToCanvas(element,p)
  assert.notDeepEqual(a,b)
  const back = cs.canvasToPixel(element,b)
  assert.ok(Math.abs(p.x-back.x)<1e-8 && Math.abs(p.y-back.y)<1e-8)
  cs.getEnabledElements().pop()
})

test('测距区分行、列间距，缺失时显示像素', () => {
  const a = {x:1,y:0}, b = {x:4,y:4}
  assert.equal(distance(a,b,[0.5,2]),'6.3 mm')
  assert.equal(distance(a,b,null),'5.0 px')
})

test('无窗值时按序列灰度范围设窗', () => {
  assert.deepEqual(defaultWindow(series,{}),{width:501,center:50.5})
})

test('导入前限制空文件、文件数量和体积', () => {
  assert.throws(()=>validateFiles([{size:0}]))
  assert.throws(()=>validateFiles(Array(513).fill({size:5})))
  assert.throws(()=>validateFiles([{size:17*1024*1024}]))
  validateFiles([{size:2000}])
})
