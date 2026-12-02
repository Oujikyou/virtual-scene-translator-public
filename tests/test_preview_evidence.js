// Verify actual preview/UI scripts with a strict DOM; no browser or API calls.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a7uoAAAAASUVORK5CYII=';

class Node {
  constructor(tag = 'div') { this.tag = tag; this.children = []; this.attributes = {}; this.events = {}; this.style = {}; this.hidden = false; this.open = false; this.value = ''; this.textContent = ''; this.scrollHeight = this.scrollTop = this.clientHeight = 0; this.classList = {toggle() {}}; }
  set innerHTML(value) { throw Error('User content must not become HTML'); }
  addEventListener(name, callback) { this.events[name] = callback; }
  setAttribute(name, value) { this.attributes[name] = value; }
  removeAttribute(name) { delete this.attributes[name]; if (name === 'src') this.src = undefined; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
}
const html = fs.readFileSync(path.join(root, 'app.html'), 'utf8');
const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Node()]));
nodes.get('analysis-provider').value = 'local';
nodes.get('coarseness').value = 'coarse';
const context = vm.createContext({
  console, Date, URL, Blob, AbortSignal, token: 'a'.repeat(48),
  location: {protocol: 'file:'},
  document: {getElementById: id => nodes.get(id) || null, createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag), addEventListener() {}},
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
  fetch() { throw Error('Tests must not call an API'); },
});
for (const filename of ['api.js', 'preview.js', 'timing.js', 'translation.js', 'ui.js']) vm.runInContext(fs.readFileSync(path.join(root, 'web', filename), 'utf8'), context);
const run = code => vm.runInContext(code, context);
const entity = {id:'gap',label:'<img src=x onerror=alert(1)>',category:'opening',depth:'midground',solid:false};
const inventory = {summary:'桥下通道',weather:'雪',person:{pose:'standing'},entities:[entity]};
context.inventoryFixture = inventory;
context.evidenceFixture = {sketch_png_base64:png,depth_png_base64:png,source:'tone_depth',metric:false};

run('ContourPreview.renderEvidence(evidenceView,null,null)');
assert.equal(nodes.get('analysis-evidence').hidden, true);
run('ContourPreview.renderEvidence(evidenceView,inventoryFixture,evidenceFixture)');
assert.equal(nodes.get('analysis-evidence').hidden, false);
assert.equal(nodes.get('evidence-inventory').hidden, false);
assert.equal(nodes.get('depth-evidence').hidden, false);
assert.equal(nodes.get('sketch-evidence').hidden, false);
assert(nodes.get('inventory-list').children[0].textContent.includes(entity.label), 'labels remain literal text');
assert(nodes.get('inventory-list').children[0].textContent.includes('不填实'), 'negative space stays explicit');
assert(nodes.get('evidence-note').textContent.includes('不是真实距离'));
assert.equal(nodes.get('depth-evidence-image').src, 'data:image/png;base64,' + png);

context.evidenceFixture = {sketch_png_base64:png,source:'tone'};
run('ContourPreview.renderEvidence(evidenceView,null,evidenceFixture)');
assert.equal(nodes.get('depth-evidence').hidden, true);
assert.equal(nodes.get('depth-evidence-image').src, undefined, 'old depth image is removed');
assert(!nodes.get('evidence-note').textContent.includes('相对深度'), 'tone-only result cannot claim a depth image');
for (const invalid of ['https://example.org/image.png', 'data:image/svg+xml;base64,AAAA', '<img>', 'iVBORw0KGgo<script>']) {
  context.evidenceFixture = {sketch_png_base64:invalid};
  run('ContourPreview.renderEvidence(evidenceView,null,evidenceFixture)');
  assert.equal(nodes.get('analysis-evidence').hidden, true, 'unsupported image data is hidden');
}

context.stateFixture = {job_id:'current',status:'analyzing',inventory,evidence:{sketch_png_base64:png}};
run("activeJob='current';submittedVersion=editVersion;sourceChanged=true;renderStateEvidence(stateFixture)");
assert.equal(nodes.get('analysis-evidence').hidden, false, 'partial job evidence appears before final contours');
run("stateFixture.status='analyzed';renderStateEvidence(stateFixture)");
assert.equal(nodes.get('analysis-evidence').hidden, false, 'completed evidence is retained');
run('invalidateAnalysis();renderStateEvidence(stateFixture)');
assert.equal(nodes.get('analysis-evidence').hidden, true, 'edited input rejects old-job evidence');
run("activeJob='other';submittedVersion=editVersion;renderStateEvidence(stateFixture)");
assert.equal(nodes.get('analysis-evidence').hidden, true, 'unrelated job cannot populate evidence');
run("activeJob='current';renderStateEvidence({job_id:'current'})");
assert.equal(nodes.get('analysis-evidence').hidden, true, 'legacy/cloud fields safely stay hidden');

context.analysisFixture = {regions:[{label:'岩壁',depth:'foreground',points:[[100,100],[300,100],[300,500]]}],person_bbox:null};
run('ContourPreview.draw(document.getElementById("contours"),analysisFixture,[1000,600])');
assert.equal(nodes.get('contours').children[0].tag, 'polygon', 'original contour renderer remains intact');
console.log('preview_evidence_checks_passed');

// A previous imported plan cannot overwrite a subsequently edited image input.
context.planState = {analysis_id:'imported-plan', job_id:'imported-job', plan:{source:'teacher', reference_height_cm:200, instruction:'synthetic plan', scene:{version:1, objects:[{id:'synthetic'}]}}};
run("sourceChanged=true;activeJob='';analysisId='';applyImportedPlan(planState)");
assert.equal(run('analysisId'), '');
run("sourceChanged=false;activeJob='';applyImportedPlan(planState)");
assert.equal(run('analysisId'), 'imported-plan');
assert(nodes.get('analysis-summary').textContent.includes('200 cm'));
console.log('translation_ui_checks_passed');
