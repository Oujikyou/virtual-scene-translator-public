
const $=id=>document.getElementById(id),SVG='http://www.w3.org/2000/svg';
const depthColors={foreground:'#f39b36',midground:'#37b8ac',background:'#7187ee'},depthNames={foreground:'前景',midground:'中景',background:'远景'};
const analysisModeNames={fine:'精细',medium:'平衡',coarse:'快速'};
let imageData='',imageSize=[1000,562.5],lastScene=null,lastAnalysis=null,analysisId='',pollTimer=null,previewUrl='',aiReady=false,ueReady=false,jobBusy=false,aiTimer=null,currentStage='idle',viewMode='overlay';
let loggedJob=null,lastLogId=0,lastAIMessage='',lastUEMessage='',clockTimer=null,clockStart=null,clockSeconds=0,clockStage='等待操作',editVersion=0,submittedVersion=null,activeJob='',sourceChanged=false,imageLoadVersion=0,selectedFileVersion=0,submissionUnknown=false;
let analysisTiming=null,analysisEstimates=null;
let connectionLost=false,reconnectDelay=1500,toolClosed=false;
let ueRefresh=null;
let localReady=false,distilledReady=false,compositionReady=false,distilledAutoSelected=false,codexReady=false,codexStatus='missing',companyConfigReady=false,companySaveBusy=false,companyDraftChanged=false,lastCodexMessage='';
let lastComposition=null,lastProjection=null,compositionScene=null,lastCompositionMode='medium',compositionStatus='',distilledStatus='';
let lastContourReport=null;
const companyFieldsEdited={base_url:false,model:false};
const evidenceView={panel:$('analysis-evidence'),heading:$('evidence-heading'),inventoryPanel:$('evidence-inventory'),inventorySummary:$('inventory-summary'),inventoryList:$('inventory-list'),imagesPanel:$('evidence-images'),sketchPanel:$('sketch-evidence'),sketchImage:$('sketch-evidence-image'),depthPanel:$('depth-evidence'),depthImage:$('depth-evidence-image'),note:$('evidence-note')};
async function refreshSession(){token=await ContourApi.refreshSession();}
async function api(path,data){return ContourApi.request(path,data,{sessionToken:token,updateSession:value=>{token=value;}});}
function reconnect(){if(toolClosed)return;if(!connectionLost){connectionLost=true;report('工具连接暂时中断，正在自动重连；不会重复提交任务。');}setBusy(true);clockStage='正在重新连接工具';renderClock();clearTimeout(pollTimer);pollTimer=setTimeout(poll,reconnectDelay);reconnectDelay=Math.min(10000,reconnectDelay*2);}
function show(message){$('status').textContent=message;}
function log(message,level='info',time=new Date().toLocaleTimeString('zh-CN',{hour12:false})){
  const output=$('log'),atBottom=output.scrollHeight-output.scrollTop-output.clientHeight<35;$('log-empty')?.remove();
  const entry=document.createElement('div'),stamp=document.createElement('span'),body=document.createElement('span');entry.className='log-entry '+(level==='error'?'error':level==='warning'?'warning':'info');stamp.className='log-time';body.className='log-message';stamp.textContent=time;body.textContent=message;entry.append(stamp,body);output.append(entry);while(output.children.length>200)output.firstElementChild.remove();if(atBottom)output.scrollTop=output.scrollHeight;
}
function report(message,level='error'){show(message);log(message,level);}
function renderServerLogs(state){const job=state.job_id||'';if(loggedJob!==job){loggedJob=job;lastLogId=0;}for(const entry of state.logs||[]){if(Number(entry.id)>lastLogId){log(entry.message,entry.level,entry.time);lastLogId=Number(entry.id);}}}
function duration(seconds){return ContourTiming.duration(seconds);}
function renderAnalysisTiming(){
  const panel=$('analysis-progress');panel.hidden=!analysisTiming;if(!analysisTiming)return null;
  const timing=analysisTiming,elapsed=clockStart===null?clockSeconds:Math.max(0,(Date.now()-clockStart)/1000),{total,remaining,overdue,percent}=ContourTiming.estimate(timing,elapsed);
  panel.classList.toggle('failed',timing.status==='failed');
  const estimateNotes={history:'根据本机同类任务的成功记录估算。',output_rate:'根据当前输出速度动态估算，剩余输出量仍是估计。',stage:'根据已完成阶段修正剩余时间。',extended:'当前速度低于预期，已延长剩余时间。',initial:'首次采用较保守的耗时估算，输出后会动态修正。'};
  $('analysis-estimate-note').textContent=(estimateNotes[timing.estimate_source]||estimateNotes.initial)+'不设总时间上限。';
  if(timing.status==='analyzed'){$('analysis-stage').textContent='分析完成';$('analysis-countdown').textContent='已完成';$('analysis-bar').value=100;$('analysis-percent').textContent='已完成 · 请检查轮廓';return null;}
  if(timing.status==='failed'){$('analysis-stage').textContent='分析失败';$('analysis-countdown').textContent='已停止';$('analysis-bar').value=Math.min(95,Number(timing.estimated_progress)||0);$('analysis-percent').textContent='分析未完成，请查看下方错误日志。';return null;}
  $('analysis-stage').textContent=timing.stage_label||'正在分析图片';$('analysis-countdown').textContent=overdue?'已超过预计时间':'预估剩余 '+duration(remaining);$('analysis-bar').value=percent;
  $('analysis-percent').textContent=overdue?'超过预计时间，仍在处理…（预估进度 '+Math.floor(percent)+'%）':'预估进度 '+Math.floor(percent)+'%';
  return {remaining,overdue};
}
function beginAnalysisTiming(){const provider=$('analysis-provider').value,mode=provider==='codex'?'codex':['distilled','composition'].includes(provider)?provider+($('cpu').checked?'_cpu':'_auto'):$('cpu').checked?'cpu':'auto',total=Number(analysisEstimates?.[mode]?.[$('coarseness').value])||(provider==='composition'?($('cpu').checked?600:300):provider==='distilled'?($('cpu').checked?1800:900):600);analysisTiming={estimated_total_seconds:total,remaining_seconds:total,estimated_progress:0,stage_label:'正在提交分析',estimate_source:'initial',status:'analyzing',receivedAt:Date.now()};}
function updateAnalysisTiming(state){
  if(state.status==='analyzing'){const previous=analysisTiming||{},total=Number(state.timing?.estimated_total_seconds||previous.estimated_total_seconds)||90;analysisTiming={...previous,remaining_seconds:Math.max(0,total-(state.elapsed_seconds||0)),...(state.timing||{}),estimated_total_seconds:total,status:'analyzing',receivedAt:Date.now()};}
  else if(state.status==='analyzed')analysisTiming={...(analysisTiming||{}),...(state.timing||{}),status:'analyzed',receivedAt:Date.now()};
  else if(['failed','recovering'].includes(state.status)&&(state.timing?.stage==='failed'||analysisTiming?.status==='analyzing'))analysisTiming={...(analysisTiming||{}),...(state.timing||{}),status:'failed',receivedAt:Date.now()};
  else if(state.status==='idle'&&analysisTiming?.status==='analyzing')analysisTiming=null;
}
function renderClock(){const seconds=clockStart===null?clockSeconds:Math.max(0,Math.floor((Date.now()-clockStart)/1000)),timing=renderAnalysisTiming();$('elapsed').textContent=(timing?(timing.overdue?'分析超过预计时间':'预估剩余 '+duration(timing.remaining)):clockStage)+(clockStart!==null||clockSeconds>0?' · 已用 '+seconds+' 秒':'');}
function startClock(stage,seconds){clockStage=stage;if(Number.isFinite(seconds)){clockStart=Date.now()-seconds*1000;}else if(clockStart===null){clockStart=Date.now();}if(clockTimer===null)clockTimer=setInterval(renderClock,1000);renderClock();}
function stopClock(stage,seconds){clockSeconds=Number.isFinite(seconds)?Math.max(0,Math.floor(seconds)):clockStart===null?clockSeconds:Math.max(0,Math.floor((Date.now()-clockStart)/1000));clockStart=null;clearInterval(clockTimer);clockTimer=null;clockStage=stage;renderClock();}
function setBusy(value){jobBusy=value;const blocked=value||companySaveBusy||toolClosed;for(const id of ['image','image-picker','instruction','coarseness','analysis-provider','cpu','folder','company-base-url','company-model','company-api-key','company-remember','company-save'])$(id).disabled=blocked;$('codex-refresh').disabled=blocked;$('analyze').disabled=blocked||!aiReady||!imageData;$('generate').disabled=blocked||!analysisId||!ueReady;$('analyze').textContent=currentStage==='recovering'?'正在恢复…':currentStage==='analyzing'?'分析中…':'分析图片';$('generate').textContent=currentStage==='unconfirmed'?'等待结果确认':currentStage==='generating'?'生成中…':'在引擎中生成';$('generate-hint').textContent=!analysisId?'先分析图片，检查线稿后再生成。':!ueReady?'线稿已就绪，连接 UE 后可以生成。':'使用当前线稿生成白模，无需再次分析图片。';}
function renderProvider(){const provider=$('analysis-provider').value,codex=provider==='codex';$('cpu-option').hidden=codex;$('local-service').hidden=codex;$('codex-service').hidden=!codex;$('distillation-status').hidden=!['distilled','composition'].includes(provider);$('distillation-status').textContent=provider==='composition'?compositionStatus||'尚未安装构图模型。':distilledStatus||'尚未安装蒸馏模型。';$('processing-note').textContent=codex?'公司 API · UE5':provider==='composition'?'本地构图模型 · UE5':provider==='distilled'?'本地蒸馏试验 · UE5':'本机处理 · UE5';$('privacy-note').textContent=codex?'参考图和要求发送到配置的公司网关，使用公司额度。':'图片与指令仅在本机处理。';$('analysis-mode-description').textContent=provider==='composition'?'三档共用一次模型分析。快速：按大明暗与长边线拆分结构区域，隐藏辅助闭合边；平衡、精细：沿用原骨架展开。切档复用图片与分区缓存，无需重新调用模型。':'精细：保留完整体块方案；平衡：生成紧凑体块；快速：生成少量主块。旧版蒸馏模型的平衡与快速仍为试验模式。';aiReady=codex?companyConfigReady:provider==='composition'?localReady&&compositionReady:provider==='distilled'?localReady&&distilledReady:localReady;setBusy(jobBusy);}
function setView(mode){if(mode==='projection'&&!lastProjection)return;viewMode=mode;for(const name of ['original','overlay','lines','projection'])$('view-'+name).setAttribute('aria-pressed',String(mode===name));$('reference-image').style.display=mode==='lines'?'none':'';$('contours').style.display=mode==='original'?'none':'';drawAnalysis();}
function drawAnalysis(){if(lastComposition){CompositionUI.draw($('contours'),lastComposition,imageSize,viewMode==='projection'?lastProjection:null,lastContourReport);$('analysis-summary').textContent=CompositionUI.summary(lastComposition,compositionScene,analysisModeNames[$('coarseness').value]||'平衡',viewMode==='projection',lastContourReport);}else ContourPreview.draw($('contours'),lastAnalysis,imageSize);}
function showImage(url,size){
  const version=++imageLoadVersion;$('reference-image').setAttribute('href',url);$('drawing').style.display='block';$('image-empty').style.display='none';
  function dimensions(value){imageSize=value;$('drawing').setAttribute('viewBox','0 0 '+value.join(' '));$('reference-image').setAttribute('width',value[0]);$('reference-image').setAttribute('height',value[1]);drawAnalysis();}
  if(size?.length===2&&size.every(number=>Number.isFinite(number)&&number>0)){dimensions(size);return;}
  const image=new Image();image.onload=()=>{if(version===imageLoadVersion)dimensions([image.naturalWidth,image.naturalHeight]);};image.src=url;
}
function clearAnalysis(){lastAnalysis=null;lastComposition=null;lastProjection=null;compositionScene=null;$('view-projection').hidden=true;analysisId='';lastScene=null;analysisTiming=null;renderAnalysisTiming();ContourPreview.renderEvidence(evidenceView,null,null);$('contours').replaceChildren();$('download-analysis').style.display='none';$('download').style.display='none';$('analysis-summary').textContent='图片或分析设置已更改，请重新分析轮廓。';setBusy(jobBusy);}
function invalidateAnalysis(){editVersion++;sourceChanged=true;activeJob='';submittedVersion=null;clearAnalysis();}
function renderStateEvidence(state){const ownJob=activeJob===state.job_id&&submittedVersion===editVersion,restore=!sourceChanged&&!activeJob,sameAnalysis=analysisId&&state.analysis_id===analysisId;if(ownJob||restore||sameAnalysis)ContourPreview.renderEvidence(evidenceView,state.inventory,state.evidence);}
function applyAnalysis(state){
  const partial=state.status==='failed'&&!state.analysis_id&&!state.plan&&state.composition_skeleton;
  if(!state.analysis||(!state.analysis_id&&!partial))return;const ownJob=activeJob===state.job_id&&submittedVersion===editVersion,restore=!sourceChanged&&!analysisId&&!activeJob;
  if(partial){if(!ownJob&&!restore)return;}
  else{if(state.analysis_id!==analysisId&&!ownJob&&!restore)return;if(state.analysis_id===analysisId){if(lastComposition&&state.status==='failed'&&state.analysis_settings?.coarseness){$('coarseness').value=state.analysis_settings.coarseness;drawAnalysis();}return;}}
  analysisId=state.analysis_id||'';lastScene=null;lastAnalysis=state.analysis;lastComposition=state.composition_skeleton||null;lastProjection=state.composition_projection||null;compositionScene=lastComposition?state.plan?.scene:null;lastCompositionMode=state.analysis_settings?.coarseness||'medium';$('view-projection').hidden=!lastProjection;
  if(partial)$('download').style.display='none';
  lastContourReport=state.composition_fit?.contour_refinement||null;
  if(restore&&state.image_base64){imageData=state.image_base64;const mime=imageData.startsWith('/9j/')?'image/jpeg':'image/png';showImage('data:'+mime+';base64,'+imageData,state.image_size);const settings=state.analysis_settings;$('analysis-provider').value=['codex','distilled','composition'].includes(settings?.analysis_provider)?settings.analysis_provider:'local';if(settings){$('instruction').value=settings.instruction||'';$('coarseness').value=Object.hasOwn(analysisModeNames,settings.coarseness)?settings.coarseness:'medium';$('cpu').checked=settings.compute_mode!=='auto';}renderProvider();}
  else if(state.image_size){imageSize=state.image_size;$('drawing').setAttribute('viewBox','0 0 '+imageSize.join(' '));$('reference-image').setAttribute('width',imageSize[0]);$('reference-image').setAttribute('height',imageSize[1]);}
  drawAnalysis();setView('overlay');$('download-analysis').style.display='inline-block';const counts={foreground:0,midground:0,background:0};for(const region of lastAnalysis.regions)counts[region.depth]++;const drafts=lastAnalysis.regions.filter(r=>r.source==='boundary_draft').length;$('analysis-summary').textContent='已提取 '+lastAnalysis.regions.length+' 个大结构：前景 '+counts.foreground+'、中景 '+counts.midground+'、远景 '+counts.background+'。'+(drafts?'含 '+drafts+' 个边界草稿（虚线），请重点确认。':'')+(lastAnalysis.person_bbox?'已标记人物参考框。':'未识别到人物参考框，三维尺度将使用默认估算。')+' 请对照原图检查主边界和前后关系。';
  if(state.analysis_settings?.analysis_provider==='distilled'&&state.plan)$('analysis-summary').textContent='蒸馏模型 · '+(analysisModeNames[state.analysis_settings.coarseness]||'平衡')+'模式：'+state.plan.scene.objects.length+' 个体块。显示最多16个体块投影框，非实测轮廓；前中后颜色按生成距离估算。请检查空间关系。';
  if(lastComposition)drawAnalysis();
}
function renderUE(connection){
  ueReady=connection.ready;if(connection.connectCommand!==null)$('connect-code').textContent=connection.connectCommand;
  if(connection.message!==lastUEMessage){log(connection.message,ueReady?'info':'warning');lastUEMessage=connection.message;}
  $('connection').textContent=connection.message;$('setup').open=connection.setupOpen;setBusy(jobBusy);
}
async function refreshUE(){
  if(toolClosed)return false;if(ueRefresh)return ueRefresh;
  $('refresh').disabled=true;
  ueRefresh=ContourUE.refresh(api,renderUE);
  try{return await ueRefresh;}finally{ueRefresh=null;$('refresh').disabled=toolClosed;}
}
async function refresh(){
  if(toolClosed)return false;
  clearTimeout(aiTimer);$('codex-refresh').disabled=true;let refreshed=false;
  try{
    const env=await api('/api/environment'),ai=env.ai||{},codex=env.codex||{},company=env.company_api||{},distilled=env.distillation||{},composition=env.composition||{};refreshed=true;analysisEstimates=env.analysis_estimates||analysisEstimates;
    distilledReady=distilled.status==='ready';compositionReady=composition.status==='ready';distilledStatus=distilled.message||'尚未安装蒸馏模型。';compositionStatus=composition.message||'尚未安装构图模型。';if((compositionReady||distilledReady)&&!distilledAutoSelected&&!sourceChanged&&!activeJob){$('analysis-provider').value=compositionReady?'composition':'distilled';distilledAutoSelected=true;}
    localReady=ai.status==='ready';const aiMessage=ai.message||'本地图片分析尚未就绪。';$('ai-status').textContent=aiMessage;if(aiMessage!==lastAIMessage){log(aiMessage,ai.status==='failed'?'error':'info');lastAIMessage=aiMessage;}$('prepare').style.display=ai.status==='failed'?'inline-block':'none';$('prepare').disabled=jobBusy||ai.status==='preparing';
    if(!companyFieldsEdited.base_url)$('company-base-url').value=company.base_url||'';if(!companyFieldsEdited.model)$('company-model').value=company.model||'gpt-6.1-sol';
    codexStatus=codex.status||'missing';codexReady=codexStatus==='ready';companyConfigReady=codexReady&&Boolean(company.key_configured&&company.base_url&&company.model)&&!companyDraftChanged;const codexMessage=companyDraftChanged?'配置已修改，请先应用 API 配置。':!company.key_configured?'请填写公司 Key 并应用 API 配置。':companyConfigReady?'Key 已配置，已使用当前本机配置。':'Key 已配置。'+(codex.message||'公司 API 尚未就绪。');$('codex-status').textContent=codexMessage;if(codexMessage!==lastCodexMessage){log(codexMessage,codexStatus==='failed'?'error':companyConfigReady?'info':'warning');lastCodexMessage=codexMessage;}
    renderProvider();if(!toolClosed&&$('analysis-provider').value!=='codex'&&ai.status==='preparing')aiTimer=setTimeout(refresh,800);
  }catch(error){refreshed=false;reconnect();}finally{$('codex-refresh').disabled=toolClosed||jobBusy||companySaveBusy;}await refreshUE();return refreshed;
}
function loadImageFile(file,source){
  if(file.size>12*1024*1024){report('图片超过 12 MB，请选择较小截图。');return;}if(!['image/png','image/jpeg'].includes(file.type)){report('目前只支持 PNG 和 JPEG 图片。');return;}
  invalidateAnalysis();const version=++selectedFileVersion;imageData='';imageLoadVersion++;$('drawing').style.display='none';$('image-empty').style.display='block';if(previewUrl){URL.revokeObjectURL(previewUrl);previewUrl='';}setBusy(jobBusy);
  const name=file.name||'粘贴的截图';$('image-name').textContent='正在读取：'+name;log('已'+source+'图片 '+name+'，正在读取…');previewUrl=URL.createObjectURL(file);showImage(previewUrl);const reader=new FileReader();reader.onload=()=>{if(version!==selectedFileVersion)return;imageData=String(reader.result).split(',')[1];$('image-name').textContent=name+' · '+(file.size/1024/1024).toFixed(2)+' MB';log('图片读取完成（'+(file.size/1024/1024).toFixed(2)+' MB），可以分析。');setBusy(jobBusy);};reader.onerror=()=>{if(version===selectedFileVersion){$('image-name').textContent='图片读取失败';report('图片读取失败。');}};reader.readAsDataURL(file);
}
ContourPreview.bindImageInput({input:$('image'),picker:$('image-picker'),canSelect:()=>!jobBusy&&!companySaveBusy&&!toolClosed,onFile:loadImageFile});
$('instruction').addEventListener('input',invalidateAnalysis);$('cpu').addEventListener('change',invalidateAnalysis);
$('coarseness').addEventListener('change',async()=>{
  if(!lastComposition||!analysisId||$('analysis-provider').value!=='composition'){invalidateAnalysis();return;}
  const previousId=analysisId;currentStage='analyzing';setBusy(true);submittedVersion=editVersion;clockSeconds=0;clockStart=null;analysisTiming=null;startClock('正在转换体块');log('复用构图骨架，仅调整体块细分…');
  try{const result=await api('/api/composition/convert',{analysis_id:previousId,coarseness:$('coarseness').value});activeJob=result.job_id;await poll();}catch(error){if(error.rejected){$('coarseness').value=lastCompositionMode;drawAnalysis();currentStage='idle';stopClock('转换失败');setBusy(false);report(error.message);}else await submissionFailure(error,'转换');}
});
$('analysis-provider').addEventListener('change',async()=>{invalidateAnalysis();renderProvider();await refresh();});
function editCompanyConfig(field){if(field)companyFieldsEdited[field]=true;companyDraftChanged=true;companyConfigReady=false;$('codex-status').textContent='配置已修改，请先应用 API 配置。';renderProvider();}
$('company-base-url').addEventListener('input',()=>editCompanyConfig('base_url'));$('company-model').addEventListener('input',()=>editCompanyConfig('model'));$('company-api-key').addEventListener('input',()=>editCompanyConfig());$('company-remember').addEventListener('change',()=>editCompanyConfig());
for(const mode of ['original','overlay','lines','projection'])$('view-'+mode).addEventListener('click',()=>setView(mode));
async function poll(){
  clearTimeout(pollTimer);
  if(toolClosed)return;
  try{const state=await api('/api/state'),previousStage=currentStage;if(connectionLost){await refreshSession();if(!await refresh())return;connectionLost=false;reconnectDelay=1500;log('工具连接已恢复，已更新会话并查询任务状态。');}renderServerLogs(state);show(state.message);currentStage=state.status;updateAnalysisTiming(state);if(state.status==='idle'&&analysisId){clearAnalysis();log('工具已重启，原分析结果已失效；图片与填写内容已保留，请手动分析。','warning');}if((!sourceChanged&&!activeJob||submissionUnknown)&&['analyzing','generating'].includes(state.status)){activeJob=state.job_id;submittedVersion=editVersion;}if(submissionUnknown&&state.analysis&&state.image_base64===imageData){activeJob=state.job_id;submittedVersion=editVersion;}submissionUnknown=false;applyAnalysis(state);applyImportedPlan(state);renderStateEvidence(state);if(state.scene&&state.analysis_id===analysisId){lastScene=state.scene;$('download').style.display='inline-block';}const running=['analyzing','generating'].includes(state.status),recovering=state.status==='recovering';setBusy(running||recovering||state.status==='unconfirmed');$('check').style.display=state.status==='unconfirmed'?'inline-block':'none';if(running){startClock(state.status==='analyzing'?'正在分析图片':'正在 UE 中生成',state.elapsed_seconds);pollTimer=setTimeout(poll,700);}else if(recovering){stopClock('正在恢复本地引擎',state.elapsed_seconds);pollTimer=setTimeout(poll,700);}else{stopClock({analyzed:'分析完成',succeeded:'生成完成',failed:'任务失败',unconfirmed:'结果待确认',idle:'等待操作'}[state.status]||'任务结束',state.elapsed_seconds);if(previousStage==='recovering'&&state.status==='failed')await refresh();else if(ContourUE.shouldRefresh(previousStage,state.status))await refreshUE();}}
  catch(error){reconnect();}
}
async function submissionFailure(error,stage){report(stage+'请求'+(error.rejected?'失败：':'结果未确认：')+error.message);if(error.rejected){if(stage==='分析'&&analysisTiming)analysisTiming.status='failed';currentStage='idle';stopClock('提交失败');setBusy(false);}else{submissionUnknown=true;log('正在查询工具状态，请勿重复点击。','warning');await poll();}}
$('analyze').addEventListener('click',async()=>{
  if(!imageData){report('请先选择图片并等待读取完成。');return;}if(!$('instruction').value.trim()){report('请输入分析要求。');return;}if(!aiReady){report('图片分析能力尚未就绪，请查看上方状态。');return;}
  clearAnalysis();beginAnalysisTiming();currentStage='analyzing';setBusy(true);submittedVersion=editVersion;clockSeconds=0;clockStart=null;startClock('正在提交分析');show('正在发送图片和分析要求…');log('已点击分析图片，正在发送图片和分析要求…');
  try{const result=await api('/api/analyze',{image_base64:imageData,instruction:$('instruction').value,coarseness:$('coarseness').value,analysis_provider:$('analysis-provider').value,compute_mode:$('analysis-provider').value!=='codex'&&$('cpu').checked?'cpu':'auto'});activeJob=result.job_id;log('分析请求已接受，任务 '+result.job_id.slice(0,8)+' 已启动。');await poll();}catch(error){await submissionFailure(error,'分析');}
});
$('generate').addEventListener('click',async()=>{
  if(!analysisId){report('请先分析图片并检查轮廓线稿。');return;}if(!ueReady){report('请先连接 UE 并打开目标关卡。');return;}
  currentStage='generating';setBusy(true);lastScene=null;$('download').style.display='none';clockSeconds=0;clockStart=null;startClock('正在提交生成');show('正在使用当前轮廓生成白模…');log('已点击在引擎中生成，使用当前分析结果…');
  try{const result=await api('/api/generate',{analysis_id:analysisId,folder_path:$('folder').value});activeJob=result.job_id;log('生成请求已接受，任务 '+result.job_id.slice(0,8)+' 已启动。');await poll();}catch(error){await submissionFailure(error,'生成');}
});
$('prepare').addEventListener('click',async()=>{$('prepare').disabled=true;log('已请求启动本地引擎…');try{await api('/api/prepare',{});await refresh();}catch(error){$('ai-status').textContent=error.message;log(error.message,'error');$('prepare').disabled=false;}});
$('company-save').addEventListener('click',async()=>{
  if(jobBusy||toolClosed||companySaveBusy)return;const config={base_url:$('company-base-url').value.trim(),model:$('company-model').value.trim(),remember:$('company-remember').checked},apiKey=$('company-api-key').value.trim();if(!config.base_url||!config.model){report('请填写公司 API 地址和模型。','warning');return;}if(apiKey)config.api_key=apiKey;
  companySaveBusy=true;setBusy(jobBusy);try{await api('/api/company/config',config);$('company-api-key').value='';companyFieldsEdited.base_url=false;companyFieldsEdited.model=false;companyDraftChanged=false;$('codex-status').textContent='已使用当前本机配置。';log('公司 API 配置已应用。');await refresh();}catch(error){const message=apiKey?String(error.message).split(apiKey).join('[已隐藏]'):error.message;$('codex-status').textContent=message;log(message,'error');}finally{companySaveBusy=false;setBusy(jobBusy);}
});
$('codex-refresh').addEventListener('click',()=>refresh());
$('quit').addEventListener('click',async()=>{try{await api('/api/shutdown',{});toolClosed=true;clearTimeout(aiTimer);clearTimeout(pollTimer);analysisTiming=null;stopClock('工具已关闭');currentStage='idle';setBusy(true);$('analyze').textContent='工具已关闭';$('generate').textContent='工具已关闭';$('quit').disabled=true;report('工具已关闭，可以关闭此页面。','info');}catch(error){report(error.message);}});
$('check').addEventListener('click',async()=>{log('正在查询已提交任务…');try{await api('/api/check',{});await poll();}catch(error){report(error.message);}});
function downloadJSON(data,name){if(!data)return;const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('download').addEventListener('click',()=>downloadJSON(lastScene,'blockout-scene.json'));$('download-analysis').addEventListener('click',()=>downloadJSON(lastComposition||lastAnalysis,lastComposition?'composition-skeleton.json':'silhouette-analysis.json'));
$('refresh').addEventListener('click',()=>refreshUE());$('copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('connect-code').textContent);$('copy').textContent='已复制';log('UE 连接命令已复制。');}catch{report('请手动复制上方 UE 连接命令。','warning');}});
function applyImportedPlan(state){
  if(!state.plan||state.analysis||!state.analysis_id)return;
  const ownJob=activeJob===state.job_id&&submittedVersion===editVersion,restore=!sourceChanged&&!activeJob,same=analysisId===state.analysis_id;
  if(!ownJob&&!restore&&!same)return;
  analysisId=state.analysis_id;lastScene=state.plan.scene;lastAnalysis=null;lastComposition=null;lastProjection=null;compositionScene=null;$('view-projection').hidden=true;
  $('download').style.display='inline-block';$('download-analysis').style.display='none';
  $('contours').replaceChildren();$('drawing').style.display='none';$('image-empty').style.display='block';
  $('analysis-summary').textContent='已导入完整场景方案：'+lastScene.objects.length+' 个体块，参考身高 '+state.plan.reference_height_cm+' cm。来源：'+state.plan.source+'。';
  $('instruction').value=state.plan.instruction;setBusy(jobBusy);
}
SceneTranslationUI.bind({api,element:$,download:downloadJSON,busy:()=>jobBusy||toolClosed||companySaveBusy,report,
  imported:async jobId=>{sourceChanged=false;activeJob=jobId;submittedVersion=editVersion;analysisId='';analysisTiming=null;await poll();log('完整场景方案已导入，检查后可生成。');}});
if(location.protocol!=='file:'){setView('overlay');refresh().then(poll);globalThis.addEventListener?.('focus',()=>{if(!jobBusy&&!toolClosed)refreshUE();});}
