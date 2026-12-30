// 通过 Java 请求模型服务。所有层号均按当前任务的局部索引寻址。
export const root = '/api/inference'

export async function request(path, options = {}) {
  const res = await fetch(root + path, { cache: 'no-store', ...options })
  if (res.status === 404 && path === '/brats') {
    throw new Error('当前服务尚不支持独立 NIfTI 分割。请用 step8.cmd 重启，或选择预处理后的 NPZ / NPY。')
  }
  if (res.ok && path.endsWith('/mask')) return res.blob()
  const body = await res.json().catch(() => null)
  if (!res.ok || !body) {
    const detail = body?.message || body?.detail
    throw new Error(typeof detail === 'string' ? detail : '请求失败，请确认已启动第 6 步服务。')
  }
  return body
}

// 一起校验任务编号、切片序号和前景数，不把旧任务的识别结果盖到新影像上。
export function decode(frame, id, index, size) {
  if (frame.id !== id || frame.index !== index || frame.size !== size || frame.gray.length !== 4) {
    throw new Error('返回的任务或图像尺寸不匹配。')
  }
  const gray = frame.gray.map(s => atob(s))
  const bits = atob(frame.mask), n = size ** 2
  if (gray.some(s => s.length !== n) || bits.length !== Math.ceil(n/8)) {
    throw new Error('图像或掩码字节数不正确。')
  }
  const mask = new Uint8Array(n)
  let count = 0
  for (let i = 0; i < n; i++) {
    mask[i] = (bits.charCodeAt(i >> 3) >> (7 - (i & 7))) & 1
    count += mask[i]
  }
  if (count !== frame.foreground) throw new Error('掩码像素数核对失败。')
  return { ...frame, gray, mask }
}

// 差异图只表示两个模型预测的位置关系，不与人工标注进行比较。
export const subregions = [
  {id:1,key:'NCR',name:'坏死核心',rgb:[97,180,255]},
  {id:2,key:'ED',name:'水肿或浸润区',rgb:[70,215,162]},
  {id:3,key:'ET',name:'增强肿瘤',rgb:[255,116,88]}
]
export function draw(canvas, frame, channel, opacity, view='primary', compareSeg=false, shown=null) {
  canvas.width = canvas.height = frame.size
  const ctx = canvas.getContext('2d')
  const image = ctx.createImageData(frame.size, frame.size)
  const gray = frame.gray[channel]
  const orange = [255, 172, 65], blue = [80, 176, 255], mint = [59, 229, 178]
  const mask = view==='2d' ? frame.mask2d : frame.mask
  const compare = view==='difference'
  const types=frame.labels && (compareSeg ? frame.referenceLabels : frame.labels)
  if (frame.labels && !types) throw Error('分区标注不可用')
  const palette=types && [null,...subregions.map(r=>shown?.[r.key]===false ? null : r.rgb)]
  const text = typeof gray === 'string'
  for (let i = 0; i < gray.length; i++) {
    const value = text ? gray.charCodeAt(i) : gray[i]
    const other = !types && (compareSeg ? frame.seg[i] : compare && frame.mask2d[i])
    const color = types ? palette[types[i]] : other ? (mask[i] ? mint : blue) : mask[i] ? orange : null
    const alpha = color ? opacity / 100 : 0
    for (let k = 0; k < 3; k++) image.data[i*4+k] = value*(1-alpha) + (color ? color[k]*alpha : 0)
    image.data[i*4+3] = 255
  }
  ctx.putImageData(image, 0, 0)
}
