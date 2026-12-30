// 传输格式与 imaging/dicom_reader.py 对应。切片共享响应缓冲区，不再拷贝一份像素。
export function unpack(buffer) {
  if (buffer.byteLength < 4) throw Error('影像响应不完整。')
  const length = new DataView(buffer).getUint32(0, true)
  let offset = 4 + length
  if (offset > buffer.byteLength || offset % 2) throw Error('无法识别影像索引。请重启新版后端。')
  const result = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)))
  for (const series of result.series) {
    for (const frame of series.slices) {
      const ArrayType = frame.signed ? Int16Array : Uint16Array
      const count = frame.rows * frame.columns
      frame.pixels = new ArrayType(buffer, offset, count)
      offset += count * 2
    }
    series.low = Math.min(...series.slices.map(s => s.low))
    series.high = Math.max(...series.slices.map(s => s.high))
  }
  if (offset !== buffer.byteLength) throw Error('影像数据长度与索引不符。')
  return result
}

export function validateFiles(files) {
  if (!files.length || files.length > 512) throw Error('请一次选择 1 至 512 张切片。')
  if (files.some(f => f.size > 16 * 1024 ** 2 || !f.size)) throw Error('单个文件必须非空且不超过 16 MiB。')
  if (files.reduce((total, f) => total + f.size, 0) >= 128 * 1024 ** 2) {
    throw Error('整次上传需小于 128 MiB，请分序列导入。')
  }
}

export async function requestStudy(files, signal) {
  let body
  if (files) {
    validateFiles(files)
    body = new FormData()
    // 避免把本地文件名中的身份信息传给服务器。
    files.forEach((file, index) => body.append('files', file, index + '.dcm'))
  }
  const response = await fetch(files ? '/api/dicom/open' : '/api/dicom/teaching', {
    method: files ? 'POST' : 'GET', body, signal, cache: 'no-store',
  })
  if (!response.ok) {
    const reason = await response.json().catch(() => null)
    if (response.status === 404 && !files) throw Error('本机没有准备公开教学片，请返回阅片页选择自己的 DICOM 检查。')
    if (response.status === 404) throw Error('当前 Java 后端未提供阅片接口，请关闭旧启动窗口并重新启动。')
    throw Error(reason?.message || '读取失败，请检查 Java 后端和上传大小。')
  }
  return unpack(await response.arrayBuffer())
}

// 优先使用文件中第一对窗值。缺失时以整个序列的灰度范围设窗，避免翻层忽明忽暗。
export function defaultWindow(series, frame, full = false) {
  if (!full && frame.width >= 1 && Number.isFinite(frame.center)) {
    return { width: frame.width, center: frame.center }
  }
  return { width: series.high - series.low + 1, center: (series.high + series.low + 1) / 2 }
}

// Cornerstone 的线性函数使用 (x - c) / w + 0.5，按 DICOM LINEAR 约定修正。
export function toVoi({width, center}) {
  return { windowWidth: Math.max(0.000001, width - 1), windowCenter: center - 0.5 }
}

export function createImage(frame, id, window) {
  return {
    imageId: id,
    getPixelData: () => frame.pixels,
    width: frame.columns, columns: frame.columns, height: frame.rows, rows: frame.rows,
    minPixelValue: frame.minimum, maxPixelValue: frame.maximum,
    slope: frame.slope, intercept: frame.intercept, invert: frame.invert,
    rowPixelSpacing: frame.spacing?.[0] ?? 1, columnPixelSpacing: frame.spacing?.[1] ?? 1,
    sizeInBytes: frame.pixels.byteLength, color: false, ...toVoi(window),
  }
}

// PixelSpacing 的第一个量对应行间距，即屏幕 y 轴。缺少标定时只报告像素。
export function distance(start, end, spacing) {
  const [dy, dx] = spacing ?? [1, 1]
  const length = Math.hypot((end.x - start.x) * dx, (end.y - start.y) * dy)
  return length.toFixed(1) + (spacing ? ' mm' : ' px')
}
