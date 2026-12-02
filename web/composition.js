/* Composition preview and copy; no model, HTTP or UE dependencies. */
globalThis.CompositionUI = (() => {
  const SVG='http://www.w3.org/2000/svg';
  const colors={foreground:'#f39b36',midground:'#37b8ac',background:'#7187ee'};
  const roles={visual_center:'视觉中心',frame:'框景',guide:'引导线',passage:'通路',support:'承托面',mass:'大体块',negative_space:'开口'};
  function node(tag,attrs,text){const item=document.createElementNS(SVG,tag);for(const [key,value] of Object.entries(attrs))item.setAttribute(key,String(value));if(text)item.textContent=text;return item;}
  function draw(target,skeleton,size,projection=null,report=null){
    target.replaceChildren();if(!skeleton)return;
    const [width,height]=size,toPoint=p=>[p[0]*width/1000,p[1]*height/1000],points=values=>values.map(toPoint).map(p=>p.join(',')).join(' ');
    if(projection){for(const item of projection){if(item.outline?.length>=3)target.append(node('polygon',{points:points(item.outline),fill:'none',stroke:'#bac5d0','stroke-width':1,'vector-effect':'non-scaling-stroke'}));}return;}
    const sources=new Map((report?.groups||[]).map(item=>[item.id,item.source]));
    for(const group of skeleton.groups||[]){
      const draft=sources.get(group.id)==='model_draft';
      const color=colors[group.depth]||'#bac5d0';
      const paths=report?.partition?.display_paths;
      for(const outline of paths?(paths[group.id]||[]):[group.outline]){
        const line=node(paths?'polyline':'polygon',{points:points(outline),fill:'none',stroke:color,'stroke-width':3,'stroke-dasharray':draft?'4 5':group.category==='opening'?'8 5':'none','stroke-linejoin':'round','vector-effect':'non-scaling-stroke'});
        line.append(node('title',{},group.id+' · '+(roles[group.role]||group.role)));target.append(line);
      }
      if(group.spine?.length>=2)target.append(node('polyline',{points:points(group.spine),fill:'none',stroke:color,'stroke-width':4,'stroke-linecap':'round','stroke-linejoin':'round','vector-effect':'non-scaling-stroke'}));
      const [x,y]=toPoint(group.outline[0]);target.append(node('text',{x:Math.max(8,Math.min(width*.88,x+6)),y:Math.max(20,Math.min(height-8,y-8)),fill:color,'font-size':width/65,'paint-order':'stroke',stroke:'#172720','stroke-width':2},group.id+' · '+(roles[group.role]||group.role)+(draft?'（草稿）':'')));
    }
    if(skeleton.focus){const [cx,cy]=toPoint(skeleton.focus);target.append(node('circle',{cx,cy,r:12,fill:'none',stroke:'#e9d45c','stroke-width':3,'vector-effect':'non-scaling-stroke'}));}
  }
  function summary(skeleton,scene,mode,projection=false,report=null){
    const groups=skeleton.groups||[],names=Array.from(new Set(groups.map(item=>roles[item.role]).filter(Boolean)));
    if(!scene)return '构图骨架 · '+groups.length+' 组 · 骨架已完成，空间转换失败。可保存线稿并审核构图，当前不能在 UE 生成。 '+skeleton.summary;
    const evidence=report?.partition?'快速分区 · '+report.partition.output_groups+' 个结构区域；显示主要明暗边线，辅助闭合边隐藏。':report?'图像边界已确认 '+report.refined_groups+'/'+groups.length+' 组；标注“草稿”的虚线仍为模型估计。':'';
    return '构图骨架 · '+groups.length+' 组 · '+names.join('、')+'。'+mode+'：'+(scene?.objects?.length||0)+' 个体块。'+evidence+(projection?'当前显示规则生成体块的投影，用于比较大线条；这是估算的空间。':'线条概括大轮廓和引导线，黄色圆圈是视觉中心。')+' '+skeleton.summary;
  }
  return Object.freeze({draw,summary});
})();
