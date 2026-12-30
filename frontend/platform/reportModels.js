// 每份报告、层定位、测量和三维请求只使用一个来源。严禁从主报告补齐缺失的 2D 分数。
export const sum = counts => counts.reduce((total,n) => total+n,0)

export function reportModels(report, volume) {
  const dual = volume?.comparison
  const primary = {
    variant:'primary', label:volume?.multiclass || report.model?.startsWith('BraTS 多类别') ? '多类别分割' :
      dual || report.model?.startsWith('2.5D') ? '2.5D' : '2D',
    report, volume, measurements:volume?.measurements
  }
  if (!dual) return {primary}
  const {counts,measurements,common,reference_state,reference_source,reference_voxels,overlap_voxels,
         dice,iou,precision,recall} = dual
  const peakPixels = Math.max(...counts)
  const peak = peakPixels ? counts.indexOf(peakPixels) : Math.floor(counts.length/2)
  const {case_id,scan_id,total,threshold} = report
  const two = {
    variant:'2d', label:'2D', measurements,
    volume:{...volume,counts,peak,measurements},
    report:{
      case_id,scan_id,total,threshold,model:'2D U-Net',
      foreground:sum(counts),positive_slices:counts.filter(Boolean).length,
      peak_pixels:peakPixels,peak_z:volume.z[peak],reference_source,
      reference_state:reference_state ?? (Number.isFinite(dice) && Number.isFinite(iou) ? 'scored' : 'absent'),
      reference_voxels,overlap_voxels,dice,iou,precision,recall
    }
  }
  const shared = common ? sum(common) : null
  const regions = shared===null ? null : {
    Only2D:two.report.foreground-shared,Only25D:report.foreground-shared,Overlap:shared
  }
  const union = counts.map((n,i)=>n+volume.counts[i]-(common?.[i]??0))
  const difference = {
    variant:'difference',label:'差异',volume:{...volume,counts:union,regions},
    report:{case_id,scan_id,foreground:sum(union)}
  }
  return {primary,two,difference,regions}
}

export function locationText(model) {
  if (!model.report.foreground) return '未检出预测区域'
  const m=model.measurements
  const layers=model.volume.z.filter((_,i)=>model.volume.counts[i])
  const [a,b]=m?.z_range ?? [layers[0],layers.at(-1)]
  return (m?.side ? m.side+' · ' : '')+'第 '+(a===b ? a+1 : (a+1)+'–'+(b+1))+' 层'
}
