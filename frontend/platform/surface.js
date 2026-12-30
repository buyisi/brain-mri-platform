import * as THREE from 'three'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

function release(scene) {
  scene.traverse(obj=>{
    obj.geometry?.dispose()
    obj.material?.dispose()
  })
}

export async function parseModel(bytes,report,volume,variant='primary') {
  if (bytes.byteLength > 20000000 || !volume.pair) throw Error('模型不可用')
  const {scene} = await new GLTFLoader().parseAsync(bytes,'')
  const meta = scene.userData
  const brain = scene.getObjectByName('Brain'), tumor = scene.getObjectByName('Tumor')
  const difference=variant==='difference'
  const multi=volume.multiclass?.regions
  const expected=multi ? Object.fromEntries(['NCR','ED','ET'].map(key=>[key,multi[key].voxels])) :
    difference ? volume.regions : {Tumor:report.foreground}
  // 新版缓存同时核对来源与体素数，旧的独立报告仅允许加载主模型。
  const regions=[]
  const mismatch=!expected || Object.entries(expected).some(([name,count])=>{
    const obj=scene.getObjectByName(name)
    if (obj) regions.push(obj)
    return !!count !== !!obj?.isMesh || (meta.variant != null && meta.voxel_counts?.[name]!==count)
  })
  if (mismatch || (meta.variant ?? 'primary')!==variant ||
      scene.children.length!==regions.length+1 || meta.case_id !== report.case_id || meta.scan_id !== report.scan_id || meta.pair !== volume.pair ||
      meta.grid_xyz?.join() !== '240,240,155' || meta.z_index?.join() !== volume.z.join() ||
      meta.y_origin !== -.077 || meta.y_step !== .001 || !brain?.isMesh ||
      (!multi && !difference && Boolean(tumor?.isMesh) !== Boolean(report.foreground))) {
    release(scene)
    throw Error('模型与检查不一致')
  }
  return {scene,brain,tumor,regions,meta}
}

export function pickedSlice(y,meta,volume) {
  const z = (y-meta.y_origin)/meta.y_step
  let best = -1
  volume.z.forEach((level,i)=>{
    if (volume.counts[i] && (best < 0 || Math.abs(level-z)<Math.abs(volume.z[best]-z))) best=i
  })
  return best
}

export async function mountModel(canvas,bytes,report,volume,choose,signal,variant='primary',sync) {
  const {scene,brain,regions,meta} = await parseModel(bytes,report,volume,variant)
  if (signal.aborted) { release(scene); return }
  let renderer,controls,observer,timeout,receive
  function dispose() {
    clearTimeout(timeout)
    sync?.listeners.delete(receive)
    observer?.disconnect()
    controls?.dispose()
    release(scene)
    renderer?.dispose()
  }
  signal.addEventListener('abort',dispose,{once:true})
  renderer = new THREE.WebGLRenderer({canvas,antialias:true,alpha:true})
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1,2))
  const camera = new THREE.PerspectiveCamera(36,1,.002,4)
  const light = new THREE.DirectionalLight(0xfff6ee,2.35)
  light.position.set(-.35,1,1.25)
  const rim = new THREE.DirectionalLight(0xb1d7ff,1.85)
  rim.position.set(1,.35,-.8)
  scene.add(new THREE.HemisphereLight(0xe3f2ff,0x8ba3c4,1.05),light,rim)
  // 轮廓稍亮，中央保持通透，避免双面叠加掩盖肿瘤边界。
  brain.material.depthWrite=false
  brain.material.side=THREE.FrontSide
  brain.material.onBeforeCompile=shader=>{
    shader.fragmentShader=shader.fragmentShader.replace('#include <opaque_fragment>',`
      float edge = 1.0 - clamp(abs(dot(normalize(normal),normalize(vViewPosition))),0.0,1.0);
      diffuseColor.a *= 0.62 + 1.65 * edge * edge;
      #include <opaque_fragment>
    `)
  }
  for (const part of regions) {
    part.material.side=THREE.FrontSide
    part.material.emissive.copy(part.material.color)
    part.material.emissiveIntensity=.085
  }
  const bounds = new THREE.Box3().setFromObject(brain)
  const center = bounds.getCenter(new THREE.Vector3())
  camera.position.copy(center).add(new THREE.Vector3(.145,.09,.255))
  controls = new OrbitControls(camera,canvas)
  controls.target.copy(center)
  controls.minDistance=.12
  controls.maxDistance=1.15
  controls.update()

  const plane = new THREE.Mesh(new THREE.PlaneGeometry(.214,.224),new THREE.MeshBasicMaterial({
    color:0x5af7ed,transparent:true,opacity:.34,side:THREE.DoubleSide,depthWrite:false
  }))
  plane.rotation.x=-Math.PI/2
  plane.add(new THREE.LineSegments(new THREE.EdgesGeometry(plane.geometry),new THREE.LineBasicMaterial({color:0x8ffffa})))
  plane.visible=false
  plane.renderOrder=2
  scene.add(plane)
  // 只在视角、尺寸或标记改变时绘制，静止时不占用动画循环。
  const render=()=>renderer.render(scene,camera)
  function resize() {
    const w=canvas.clientWidth, h=canvas.clientHeight
    if (!w || !h) return
    camera.aspect=w/h
    camera.zoom=Math.min(1,camera.aspect)
    camera.updateProjectionMatrix()
    renderer.setSize(w,h,false)
    render()
  }
  // 传递相机与旋转中心。两侧仍按各自画布的宽高比投影。
  let receiving=false
  receive=pose=>{
    receiving=true
    camera.position.fromArray(pose.position)
    controls.target.fromArray(pose.target)
    controls.update()
    receiving=false
    render()
  }
  controls.addEventListener('change',()=>{
    if (receiving) return
    render()
    if (!sync) return
    sync.pose={position:camera.position.toArray(),target:controls.target.toArray()}
    for (const listener of sync.listeners) if (listener!==receive) listener(sync.pose)
  })
  if (sync) {
    sync.listeners.add(receive)
    if (sync.pose) receive(sync.pose)
  }
  observer=new ResizeObserver(resize)
  observer.observe(canvas)
  resize()
  let down
  const ray = new THREE.Raycaster()
  canvas.addEventListener('pointerdown',e=>{
    down=e.isPrimary && e.button===0 ? [e.clientX,e.clientY] : null
  },{signal})
  canvas.addEventListener('pointerup',e=>{
    if (!down || !regions.length || Math.hypot(e.clientX-down[0],e.clientY-down[1])>4) return
    const rect=canvas.getBoundingClientRect()
    ray.setFromCamera({x:(e.clientX-rect.left)*2/rect.width-1,y:1-(e.clientY-rect.top)*2/rect.height},camera)
    const hit=ray.intersectObjects(regions.filter(r=>r.visible),false)[0]
    if (hit) {
      const index=pickedSlice(hit.point.y,meta,volume)
      if (index>=0) choose(index)
    }
  },{signal})
  return {
    show(showBrain,showTumor,overlap=true,shown=null) {
      brain.visible=showBrain
      for (const part of regions) part.visible=showTumor && shown?.[part.name]!==false && (part.name!=='Overlap' || overlap)
      render()
    },
    flash(z) {
      clearTimeout(timeout)
      plane.position.y=meta.y_origin+z*meta.y_step
      plane.visible=true
      render()
      timeout=setTimeout(()=>{ plane.visible=false; render() },850)
    }
  }
}
