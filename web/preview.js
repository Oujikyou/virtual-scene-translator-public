/* Image selection and preview rendering; no model or UE calls. */
globalThis.ContourPreview = (() => {
const SVG='http://www.w3.org/2000/svg';
const depthColors={foreground:'#f39b36',midground:'#37b8ac',background:'#7187ee'},depthNames={foreground:'前景',midground:'中景',background:'远景'};
function svgElement(tag,attributes){const element=document.createElementNS(SVG,tag);for(const [key,value] of Object.entries(attributes))element.setAttribute(key,String(value));return element;}
function bindImageInput({input,picker,target=document,canSelect,onFile}){
  picker.addEventListener('click',()=>{if(canSelect())input.click();});
  input.addEventListener('change',()=>{const file=input.files?.[0];if(file&&canSelect())onFile(file,'选择');});
  target.addEventListener('paste',event=>{
    const item=Array.from(event.clipboardData?.items||[]).find(item=>item.kind==='file'&&item.type.startsWith('image/'));
    const file=item?.getAsFile();if(!file)return;
    event.preventDefault();if(!canSelect())return;
    input.value='';onFile(file,'粘贴');
  });
}
function draw(group,analysis,imageSize){
  group.replaceChildren();if(!analysis)return;
  const [width,height]=imageSize,toPoint=point=>[point[0]*width/1000,point[1]*height/1000];
  function label(text,x,y,color){const node=svgElement('text',{x:Math.min(Math.max(x,8),width*.85),y:Math.min(Math.max(y,height*.035),height-8),fill:color,'font-size':width/65,'font-family':'Segoe UI,Microsoft YaHei,sans-serif','paint-order':'stroke',stroke:'#172720','stroke-width':width/500,'stroke-linejoin':'round'});node.textContent=text;group.append(node);}
  analysis.regions.forEach((region,index)=>{const color=depthColors[region.depth]||'#315b43',points=(region.boundary||region.points).map(toPoint),line=svgElement(region.boundary?'polyline':'polygon',{points:points.map(point=>point.join(',')).join(' '),fill:'none',stroke:color,'stroke-width':3,'stroke-linejoin':'round','stroke-dasharray':region.source==='boundary_draft'?'7 4':'none','vector-effect':'non-scaling-stroke'}),title=svgElement('title',{});title.textContent=region.label+' · '+depthNames[region.depth];line.append(title);group.append(line);const first=points[0];label((index+1)+' '+region.label,first[0]+width*.008,first[1]-height*.012,color);});
  if(analysis.person_bbox){const [left,top,right,bottom]=analysis.person_bbox,[x,y]=toPoint([left,top]),[x2,y2]=toPoint([right,bottom]);group.append(svgElement('rect',{x,y,width:x2-x,height:y2-y,fill:'none',stroke:'#da68b8','stroke-width':2,'stroke-dasharray':'6 4','vector-effect':'non-scaling-stroke'}));label('人物',x,y-height*.012,'#da68b8');}
}
function pngData(value){
  return typeof value==='string'&&value.length<=24*1024*1024&&value.startsWith('iVBORw0KGgo')&&/^[A-Za-z0-9+/]+={0,2}$/.test(value)?'data:image/png;base64,'+value:'';
}
function evidenceImage(panel,node,value){
  const url=pngData(value);panel.hidden=!url;
  if(url){if(node.src!==url)node.src=url;}else node.removeAttribute('src');
  return Boolean(url);
}
function renderEvidence(view,inventory,evidence){
  const categories={tree:'树木',vegetation:'植被',water:'水面',bridge:'桥梁',path:'路径',stairs:'台阶',cliff:'岩壁',building:'建筑',creature:'生物',light:'光源',opening:'开口',ground:'地面',other:'其他'};
  const poses={standing:'站立',seated:'坐姿',other:'其他姿态'};
  const entities=Array.isArray(inventory?.entities)?inventory.entities.filter(item=>item&&typeof item.label==='string').slice(0,10):[];
  const summary=typeof inventory?.summary==='string'?inventory.summary:'';
  const weather=typeof inventory?.weather==='string'&&inventory.weather?'天气：'+inventory.weather:'';
  const person=poses[inventory?.person?.pose]?'人物参考：'+poses[inventory.person.pose]:'';
  view.inventorySummary.textContent=[summary,weather,person].filter(Boolean).join(' · ');
  view.inventoryList.replaceChildren();
  for(const item of entities){const row=document.createElement('li');row.textContent=[item.label,depthNames[item.depth]||'',categories[item.category]||'',item.category==='water'?'薄 Cube 水面':item.solid===false||item.category==='opening'?'不填实':''].filter(Boolean).join(' · ');view.inventoryList.append(row);}
  const hasInventory=Boolean(entities.length||summary||weather||person);view.inventoryPanel.hidden=!hasInventory;
  const hasSketch=evidenceImage(view.sketchPanel,view.sketchImage,evidence?.sketch_png_base64);
  const hasDepth=evidenceImage(view.depthPanel,view.depthImage,evidence?.depth_png_base64);
  view.imagesPanel.hidden=!hasSketch&&!hasDepth;
  view.heading.textContent=hasInventory?'对象清单'+(entities.length?' · '+entities.length+' 项':'')+(hasSketch||hasDepth?'与分析证据':''):'分析证据';
  view.note.textContent=hasDepth?'结构素描用于边界参考；相对深度仅辅助判断前后关系，不是真实距离。':hasSketch?'结构素描仅作边界参考，请对照原图检查。':'对象清单由图片分析得到，请对照原图检查。';
  view.panel.hidden=!hasInventory&&!hasSketch&&!hasDepth;if(view.panel.hidden)view.panel.open=false;
  return {hasInventory,hasSketch,hasDepth};
}
return Object.freeze({draw,bindImageInput,renderEvidence});
})();
