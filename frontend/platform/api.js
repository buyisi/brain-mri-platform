// 浏览器只访问同源 Java API。历史阅片使用单次只读请求，不需要活跃的推理任务。
export const labels = { VIEWABLE:'可阅片', EMPTY:'待上传', QUEUED:'排队中', RUNNING:'分割中', COMPLETED:'已完成', FAILED:'失败' }
export const pending = state => state === 'QUEUED' || state === 'RUNNING'
export const number = n => Number(n).toLocaleString('zh-CN')
export const score = n => n == null ? '—' : Number(n).toFixed(4)
export const date = value => new Date(value).toLocaleString('sv-SE', {hour12:false}).slice(0, 16)
export const scanURL = (id, scan) => '/cases/' + id + '/scans/' + scan

export async function api(path, method='GET', body, signal) {
  const options = {method, signal, cache:'no-store'}
  if (body instanceof FormData) options.body = body
  else if (body != null) {
    const binary = body instanceof Blob
    options.body = binary ? body : JSON.stringify(body)
    options.headers = {'Content-Type':binary ? 'application/octet-stream' : 'application/json'}
  }
  let res
  try {
    res = await fetch('/api'+path, options)
  } catch (e) {
    if (signal?.aborted) throw e
    throw new Error('无法连接本机服务，请检查平台启动窗口。')
  }
  if (res.status===404 && path==='/dicom/studies')
    throw new Error('当前服务未提供 DICOM 存档，请关闭旧启动窗口，用 step8.cmd 重新启动后再导入。')
  if (res.ok && path.endsWith('/preview')) return res.arrayBuffer()
  const data = await res.json().catch(() => null)
  if (!res.ok || data == null) throw new Error(data?.message || '请求失败，请检查服务后重试。')
  return data
}

export async function sendScan(id, file, mode="2d") {
  const endpoint = file instanceof FormData ? '/brats' : file ? '/scans' : (mode==='2d' ? '/demo' : '/demo?mode='+encodeURIComponent(mode))
  const task = await api('/cases/'+id+endpoint, 'POST', file)
  return '#viewer/'+id+'/'+task.scan_id
}

// 逐层的四张灰度图通过 subarray 共享内存。只为当前层展开预测掩码。
export function decodePreview(buffer, report) {
  const error = () => { throw new Error('影像、掩码和报告不匹配，请重新加载检查。') }
  if (buffer.byteLength < 4) error()
  const start = 4 + new DataView(buffer).getUint32(0, true)
  if (start > 16384 || start > buffer.byteLength) error()
  const {size,z,counts,threshold,pair,measurements,comparison,multiclass} = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,4,start-4)))
  const n = size*size
  if (comparison && (!Array.isArray(comparison.counts) || comparison.counts.length !== z?.length ||
      comparison.counts.some(v => !Number.isInteger(v) || v<0 || v>n) ||
      [comparison.dice,comparison.iou].some(v => v!==undefined && (!Number.isFinite(v) || v<0 || v>1)))) error()
  if (multiclass) {
    const {reference,regions:r}=multiclass
    if (comparison || !['available','binary','invalid','absent'].includes(reference) ||
        ['NCR','ED','ET','TC'].some(k=>!Number.isInteger(r?.[k]?.voxels) || r[k].voxels<0 ||
          (reference==='available' && !(r[k].state==='empty' || (r[k].state==='scored' &&
           Number.isFinite(r[k].dice) && r[k].dice>=0 && r[k].dice<=1)))) ||
        r.NCR.voxels+r.ET.voxels!==r.TC.voxels || r.TC.voxels+r.ED.voxels!==report.foreground) error()
  }
  const seg = comparison?.seg_counts
  const common = comparison?.common
  for (const list of [seg,common]) {
    if (list !== undefined && (!Array.isArray(list) || list.length !== z?.length ||
        list.some(v => !Number.isInteger(v) || v<0 || v>n))) error()
  }
  const planes=multiclass ? (multiclass.reference==='available' ? 5 : 3) : comparison ? (seg ? 3 : 2) : 1
  if (size !== 224 || !Array.isArray(z) || !z.length || z.length > 192 ||
      !Array.isArray(counts) || counts.length !== z.length || z.length !== report.total ||
      z.some((v,i) => !Number.isInteger(v) || v<0 || (i>0 && v<=z[i-1])) ||
      counts.some(v => !Number.isInteger(v) || v<0 || v>n) ||
      counts.reduce((sum,c) => sum+c,0) !== report.foreground ||
      counts.filter(Boolean).length !== report.positive_slices ||
      threshold !== report.threshold || buffer.byteLength !== start + z.length*n*(4+planes/8)) error()
  if (common?.some((v,i)=>v>Math.min(counts[i],comparison.counts[i]))) error()
  if (comparison?.measurements && comparison.measurements.volume_ml !== comparison.counts.reduce((a,b)=>a+b,0)/1000) error()
  const peak = z.indexOf(report.peak_z)
  if (peak < 0 || counts[peak] !== report.peak_pixels || counts[peak] !== Math.max(...counts)) error()
  const pixels = new Uint8Array(buffer,start)
  function frame(index) {
    const gray = [0,1,2,3].map(c => {
      const offset = (index*4+c)*n
      return pixels.subarray(offset,offset+n)
    })
    function unpack(block, expected) {
      const mask = new Uint8Array(n)
      const offset = z.length*4*n + (block*z.length+index)*n/8
      let count = 0
      for (let i=0; i<n; i++) {
        mask[i] = (pixels[offset+(i>>3)] >> (7-(i&7))) & 1
        count += mask[i]
      }
      if (expected !== undefined && count !== expected) error()
      return mask
    }
    const current = {size,gray,mask:unpack(0,counts[index])}
    if (comparison) current.mask2d = unpack(1,comparison.counts[index])
    if (seg) current.seg = unpack(2,seg[index])
    if (multiclass) {
      function labels(block,check) {
        const lo=unpack(block),hi=unpack(block+1)
        for(let i=0;i<n;i++){
          lo[i]|=hi[i]<<1
          if(check && Boolean(lo[i])!==Boolean(current.mask[i])) error()
        }
        return lo
      }
      current.labels=labels(1,true)
      if (multiclass.reference==='available') current.referenceLabels=labels(3,false)
    }
    return current
  }
  return {z,counts,peak,frame,pair,measurements,comparison,multiclass}
}
