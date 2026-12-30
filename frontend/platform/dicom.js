// 只读取文件标志。文件夹、患者姓名和本地路径不会用作上传文件名。
export async function selectDicom(input) {
  const files = []
  let bytes = 0, skipped = 0
  for (const file of input) {
    if (/(?:^|\/)__MACOSX\//i.test(file.webkitRelativePath || '') ||
        /^(?:\._.*|\.DS_Store|Thumbs\.db|desktop\.ini|DICOMDIR)$|\.(?:png|jpe?g|gif|bmp|sql|xml|txt|pdf|json|csv|db|html?)$/i.test(file.name)) {
      skipped++
      continue
    }
    if (/\.(?:np[yz]|nii(?:\.gz)?|zip|rar|7z)$/i.test(file.name))
      throw Error('请先解压并选择同一次检查的原始 MRI DICOM 文件。')
    if (!file.size || file.size > 16*1024**2) throw Error('每个影像文件须非空且不超过 16 MiB。')
    bytes += file.size
    files.push(file)
    if (files.length>2048 || bytes >= 512*1024**2) throw Error('一次最多导入 2048 张，整次请求须小于 512 MiB。')
  }
  if (!files.length) throw Error('未选到 DICOM 影像。请检查文件夹是否只有缩略图或目录文件。')
  for (let i=0; i<files.length; i+=16) {
    const magic = await Promise.all(files.slice(i,i+16).map(f=>f.slice(128,132).text()))
    if (magic.some(s=>s!=='DICM')) throw Error('发现缺少标准 DICOM 文件头的文件，请检查选择范围。')
  }
  return {files,bytes,skipped}
}

export async function seriesPixels(base, n, stack, signal) {
  const response = await fetch('/api'+base+'/'+n,{cache:'no-store',signal})
  if (!response.ok) throw Error('序列读取失败，请检查本机存档。')
  const raw = await response.arrayBuffer()
  let offset = 0
  const slices = stack.slices.map(s=>{
    const Typed = s.signed ? Int16Array : Uint16Array
    const pixels = new Typed(raw,offset,s.rows*s.columns)
    offset += pixels.byteLength
    return {...s,pixels}
  })
  if (offset!==raw.byteLength) throw Error('序列与切片索引不匹配。')
  return {...stack,slices,low:Math.min(...slices.map(s=>s.low)),high:Math.max(...slices.map(s=>s.high))}
}
