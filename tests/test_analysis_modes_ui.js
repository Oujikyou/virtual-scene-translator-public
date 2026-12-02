// Check analysis mode controls without starting a model or contacting UE.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'app.html'), 'utf8');
const select = html.match(/<select id="coarseness"[^>]*>(.*?)<\/select>/s)[1];
const options = [...select.matchAll(/<option value="([^"]+)"([^>]*)>(.*?)<\/option>/g)];
assert.deepEqual(options.map(option => [option[1], option[3]]), [
  ['fine', '精细'], ['medium', '平衡'], ['coarse', '快速'],
]);
const defaultMode = options.find(option => option[2].includes('selected'))[1];
assert.equal(defaultMode, 'fine');
assert(html.includes('精细：保留完整体块方案；平衡：生成紧凑体块；快速：生成少量主块。'));

class Node {
  constructor() {
    this.events = {}; this.style = {}; this.children = []; this.value = ''; this.textContent = '';
    this.scrollHeight = this.scrollTop = this.clientHeight = 0; this.classList = {toggle() {}};
  }
  addEventListener(name, callback) {this.events[name] = callback;}
  setAttribute(name,value) {this.attributes??={};this.attributes[name]=String(value);}
  createElementNS() {return new Node();}
  remove() {}
  append(...children) {this.children.push(...children);}
  replaceChildren(...children) {this.children = children;}
}
const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Node()]));
nodes.get('coarseness').value = defaultMode;
nodes.get('instruction').value = 'Synthetic reference instruction';
const calls = [];
const context = vm.createContext({
  console, Date, token: 'synthetic', location: {protocol: 'file:'},
  document: {getElementById: id => nodes.get(id), createElement: () => new Node(),createElementNS: () => new Node()},
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
  ContourPreview: {bindImageInput() {}, draw() {}, renderEvidence() {}},
  SceneTranslationUI: {bind() {}},
  fixtureRequest: async (route, data) => {
    calls.push({route, data: JSON.parse(JSON.stringify(data))});
    return {job_id: 'synthetic-job'};
  },
});
for (const filename of ['composition.js', 'timing.js', 'ui.js']) {
  vm.runInContext(fs.readFileSync(path.join(root, 'web', filename), 'utf8'), context);
}
const run = code => vm.runInContext(code, context);

(async () => {
  run("localReady=true;distilledReady=true;compositionReady=true;companyConfigReady=true;imageData='synthetic';api=fixtureRequest;poll=async()=>{}");
  for (const provider of ['local', 'distilled', 'composition', 'codex']) {
    nodes.get('analysis-provider').value = provider;
    run('setBusy(false);renderProvider()');
    assert.equal(nodes.get('coarseness').disabled, false, provider + ' permits choosing a mode');
  }
  run('setBusy(true)');
  assert.equal(nodes.get('coarseness').disabled, true, 'running jobs still lock their settings');
  run('setBusy(false);companySaveBusy=true;setBusy(false)');
  assert.equal(nodes.get('coarseness').disabled, true, 'saving configuration still locks settings');
  run('companySaveBusy=false;setBusy(false)');

  for (const [mode, label] of [['coarse', '快速'], ['medium', '平衡'], ['fine', '精细']]) {
    context.fixtureState = {
      analysis_id: 'restored-' + mode, analysis: {regions: []}, image_base64: 'synthetic', image_size: [1000, 600],
      analysis_settings: {coarseness: mode, analysis_provider: 'distilled', instruction: 'Synthetic restored instruction', compute_mode: 'auto'},
      plan: {scene: {objects: [{}, {}]}},
    };
    run("analysisId='';sourceChanged=false;activeJob='';applyAnalysis(fixtureState)");
    assert.equal(nodes.get('coarseness').value, mode, 'restoring saved modes preserves API values');
    assert(nodes.get('analysis-summary').textContent.includes(label + '模式：2 个体块'));
    assert.equal(nodes.get('coarseness').disabled, false);
  }
  delete context.fixtureState.analysis_settings.coarseness;
  run("analysisId='';sourceChanged=false;activeJob='';applyAnalysis(fixtureState)");
  assert.equal(nodes.get('coarseness').value, 'medium', 'missing saved mode uses the recommended default');

  nodes.get('coarseness').value = 'coarse';
  nodes.get('coarseness').events.change();
  assert.equal(run('analysisId'), '', 'changing mode invalidates the previous analysis');
  for (const provider of ['local', 'distilled', 'composition', 'codex']) {
    nodes.get('analysis-provider').value = provider;
    for (const mode of ['fine', 'medium', 'coarse']) {
      nodes.get('coarseness').value = mode;
      run('setBusy(false);renderProvider()');
      await nodes.get('analyze').events.click();
      const submitted = calls.at(-1);
      assert.equal(submitted.route, '/api/analyze');
      assert.equal(submitted.data.coarseness, mode, 'the API keeps its existing mode enum');
      assert.equal(submitted.data.analysis_provider, provider);
    }
  }
  nodes.get('analysis-provider').value='composition';
  run("analysisId='cached';lastComposition={groups:[{id:'path',depth:'foreground',role:'passage',outline:[[0,0],[500,500],[1000,0]],spine:[[0,0],[500,500]]}],focus:[500,500],summary:'Synthetic passage'};lastProjection=[];compositionScene={objects:[{},{}]};sourceChanged=false;activeJob='';lastCompositionMode='medium'");
  nodes.get('coarseness').value='coarse';
  await nodes.get('coarseness').events.change();
  assert.equal(calls.at(-1).route,'/api/composition/convert','cached mode change does not request image inference');
  assert.equal(calls.at(-1).data.analysis_id,'cached');
  assert.equal(run('analysisId'),'cached','cached scene remains while conversion is pending');
  run("drawAnalysis();setView('projection')");
  assert(nodes.get('analysis-summary').textContent.includes('投影'));
  context.failedConversion={analysis_id:'cached',analysis:{regions:[]},status:'failed',analysis_settings:{coarseness:'medium'}};
  run('applyAnalysis(failedConversion)');
  assert.equal(nodes.get('coarseness').value,'medium','failed conversion restores the accepted mode');
  context.contourReport={version:1,refined_groups:0,total_groups:1,groups:[{id:'path',source:'model_draft'}]};
  run("lastContourReport=contourReport;setView('overlay')");
  assert.equal(nodes.get('contours').children[0].attributes['stroke-dasharray'],'4 5');
  assert(nodes.get('analysis-summary').textContent.includes('草稿'));
  context.contourReport.groups[0].source='pixel';context.contourReport.refined_groups=1;
  run('drawAnalysis()');
  assert.equal(nodes.get('contours').children[0].attributes['stroke-dasharray'],'none');
  assert(nodes.get('analysis-summary').textContent.includes('已确认 1/1'));
  context.contourReport.partition={output_groups:1,display_paths:{path:[[[0,0],[500,500]]]}};
  run('drawAnalysis()');
  assert.equal(nodes.get('contours').children[0].attributes.points,'0,0 500,300');
  assert(nodes.get('analysis-summary').textContent.includes('快速分区'));
  delete context.contourReport.partition;
  context.partialState={status:'failed',job_id:'partial',analysis_id:null,plan:null,analysis:{regions:[]},
    composition_skeleton:JSON.parse(run('JSON.stringify(lastComposition)')),image_size:[1000,600],
    analysis_settings:{analysis_provider:'composition',coarseness:'medium'}};
  run("clearAnalysis();sourceChanged=false;activeJob='';applyAnalysis(partialState);setBusy(false)");
  assert.equal(run('analysisId'),'','a partial skeleton never authorizes generation');
  assert.equal(run('lastComposition.groups.length'),1,'a legal failed-stage skeleton remains visible');
  assert.equal(nodes.get('generate').disabled,true);
  assert.equal(nodes.get('view-projection').hidden,true);
  assert.equal(nodes.get('download-analysis').style.display,'inline-block');
  assert.equal(nodes.get('download').style.display,'none');
  assert(nodes.get('analysis-summary').textContent.includes('空间转换失败'));
  run("clearAnalysis();activeJob='different';submittedVersion=editVersion;applyAnalysis(partialState)");
  assert.equal(run('lastComposition'),null,'an older partial result cannot replace the current image');
  context.partialState.composition_skeleton=null;
  run("activeJob='';applyAnalysis(partialState)");
  assert.equal(run('lastComposition'),null,'invalid model output is not presented as a valid skeleton');
  console.log('analysis_modes_ui_checks_passed');
})().catch(error => {console.error(error); process.exitCode = 1;});
