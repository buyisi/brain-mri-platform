import { validateFiles } from '../viewer/series.js'

// 部分 GLI 下载包把标准文件名用作子目录，实际文件名为 00000057_brain_t1.nii。
// 同时核对检查、子目录、序列后缀和内部编号，只在请求中恢复标准文件名。
function gliVolumes(files) {
  const modalities = { t1:'t1n', t1ce:'t1c', t2:'t2w', flair:'t2f', seg:'seg' }
  let nestedId
  return files.map(file => {
    const inner = /^(\d+)_brain_(t1|t1ce|t2|flair|seg)\.nii(\.gz)?$/i.exec(file.name)
    if (!inner) return file
    const path = (file.webkitRelativePath || '').split('/')
    const folder = /^(brats-gli-\d+-\d+)-(t1n|t1c|t2w|t2f|seg)\.nii(?:\.gz)?$/i.exec(path.at(-2))
    if (!folder || path.at(-3)?.toLowerCase() !== folder[1].toLowerCase() ||
        folder[2].toLowerCase() !== modalities[inner[2].toLowerCase()] ||
        (nestedId && nestedId !== inner[1])) {
      throw Error('无法核对序列或检查编号，请选择包含四个序列子目录的同一次 BraTS GLI 检查。')
    }
    nestedId = inner[1]
    return new File([file], folder[1]+'-'+folder[2]+'.nii'+(inner[3] || ''))
  })
}

// 只接受一个患者的一个时间点。文件选择顺序不参与模态映射。
export function identify(input) {
  let files = Array.from(input).filter(f => !/^(?:\.DS_Store|Thumbs\.db|desktop\.ini)$/i.test(f.name))
  if (!files.length || files.some(f=>!f.size)) throw Error('请重新选择非空的影像文件。')
  if (files.some(f=>/\.nii(?:\.gz)?$/i.test(f.name))) {
    if (files.length > 5) throw Error('请选择一次 BraTS GLI 检查的四个序列，可另含一份 seg 标注。')
    files = gliVolumes(files)
    const tags = new Set()
    let study
    for (const file of files) {
      const m = /^(brats-gli-\d+-\d+)-(t1n|t1c|t2w|t2f|seg)\.nii(?:\.gz)?$/i.exec(file.name)
      if (!m) throw Error('请只选择一个 BraTS 2023 GLI 检查目录，保留原文件名。')
      if (study && m[1].toLowerCase() !== study.toLowerCase()) throw Error('选中了不同患者或不同时间点，请只选一个检查文件夹。')
      study = m[1]
      const tag = m[2].toLowerCase()
      if (tags.has(tag)) throw Error('重复的 '+tag+' 文件。每种模态只选一份。')
      tags.add(tag)
    }
    const missing = ['t1n','t1c','t2w','t2f'].filter(tag=>!tags.has(tag))
    if (missing.length) throw Error('缺少 '+missing.join('、')+'。请选同一次检查的四个模态，seg 标注选填。')
    if (files.some(f=>f.size>64*1024**2) || files.reduce((n,f)=>n+f.size,0)>=192*1024**2)
      throw Error('每个 NIfTI 文件最多 64 MiB，整组须小于 192 MiB。')
    const hasSeg=tags.has('seg')
    return {kind:'brats',files,title:study,hasSeg,detail:hasSeg
      ? '四序列齐全 · 已识别 seg 参考标注，校验通过后自动计算分割指标'
      : '四序列齐全 · 未检测到 seg，仍可分割，无法与参考标注对照'}
  }
  if (files.some(f=>/\.np[yz]$/i.test(f.name))) {
    if (files.length!==1 || files[0].size>48*1024**2) throw Error('一次选择一份 NPZ 或 NPY，最大 48 MiB。')
    return {kind:'array',files,title:files[0].name,detail:'已预处理数组 · '+(files[0].size/1024**2).toFixed(2)+' MiB'}
  }
  if (files.some(f=>/\.[^.]+$/.test(f.name) && !/\.(?:dcm|dicom|ima|\d+)$/i.test(f.name)))
    throw Error('支持 BraTS GLI 的 .nii / .nii.gz、DICOM 序列、NPZ 或 NPY，请分开选择。')
  validateFiles(files)
  return {kind:'dicom',files,title:'DICOM · '+files.length+' 个文件',detail:'仅阅片、调窗和测距，不提交 AI'}
}

// 扩展名仅作分流提示，提交前检查文件标志，解码器还会校验实际内容。
export async function verifySelection({kind,files}) {
  for (const f of files) {
    const bytes = new Uint8Array(await f.slice(0,352).arrayBuffer())
    const at = (offset,magic) => magic.every((v,i)=>bytes[offset+i]===v)
    if (kind==='dicom' && !at(128,[68,73,67,77])) throw Error('未找到标准 DICOM 文件头，请选择未压缩的单帧灰度文件。')
    if (kind==='array' && !(/\.npy$/i.test(f.name)?at(0,[147,78,85,77,80,89]):at(0,[80,75,3,4])))
      throw Error('文件头与数组类型不一致，请选择有效的 NPZ 或 NPY。')
    if (kind==='brats' && !(/\.gz$/i.test(f.name)?at(0,[31,139]):at(344,[110,43,49,0])))
      throw Error('文件头与 NIfTI-1 文件名不一致，请检查是否完整解压。')
  }
}
