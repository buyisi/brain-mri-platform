// 两个 Vue 入口共用的最小渲染器，记录组件输出和 Canvas 的 RGBA 像素。
const {createRenderer}=require('vue')

function node(tag,text=''){
  return Object.assign(new EventTarget(),{
    tag,text,children:[],props:{},style:{},getRootNode(){return global.document},
    getContext(){return {
      createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
      putImageData:img=>{this.pixels=img.data}
    }}
  })
}
function remove(n){
  if(n.parent)n.parent.children=n.parent.children.filter(child=>child!==n)
}
const renderer=createRenderer({
  createElement:tag=>node(tag),createText:t=>node('#',t),createComment:t=>node('!',t),
  setText:(n,t)=>n.text=t,setElementText:(n,t)=>{n.text=t;n.children=[]},
  insert:(n,p,a)=>{remove(n);n.parent=p;const i=p.children.indexOf(a);p.children.splice(i<0?p.children.length:i,0,n)},
  patchProp:(n,k,o,v)=>n.props[k]=v,remove,parentNode:n=>n.parent,
  nextSibling:n=>n.parent?.children[n.parent.children.indexOf(n)+1],setScopeId(){},
  insertStaticContent:(t,p)=>{const n=node('static',t);n.parent=p;p.children.push(n);return[n,n]},
})
module.exports={node,renderer}
