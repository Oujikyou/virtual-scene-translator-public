// Verify UE refresh uses its own endpoint and never starts an analysis or generation.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');

class Node {
  constructor(tag = 'div') {this.tag = tag; this.children = []; this.events = {}; this.style = {}; this.value = ''; this.textContent = ''; this.scrollHeight = this.scrollTop = this.clientHeight = 0; this.classList = {toggle() {}};}
  addEventListener(name, callback) {this.events[name] = callback;}
  setAttribute() {}
  removeAttribute() {}
  remove() {}
  append(...children) {this.children.push(...children);}
  replaceChildren(...children) {this.children = children;}
}
const html = fs.readFileSync(path.join(root, 'app.html'), 'utf8');
assert(html.includes('src="web/ue.js"'));
const nodes = new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(match => [match[1], new Node()]));
nodes.get('analysis-provider').value = 'local';
nodes.get('coarseness').value = 'coarse';
const calls = [];
let response = {ue: {ok: true, ready: true, world: '/Game/Synthetic', busy: false, play_mode: false}, connect_command: 'synthetic connection command'};
const context = vm.createContext({
  console, Date, URL, Blob, AbortSignal, token: 'a'.repeat(48), location: {protocol: 'file:'},
  document: {getElementById: id => nodes.get(id) || null, createElement: tag => new Node(tag), createElementNS: (_, tag) => new Node(tag), addEventListener() {}},
  setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
  fetch() {throw Error('Tests must not make network requests');},
  fixtureRequest: async (route, data) => {calls.push({route, data}); if (response instanceof Error) throw response; return response;},
});
for (const filename of ['api.js', 'preview.js', 'timing.js', 'ue.js', 'translation.js', 'ui.js']) {
  vm.runInContext(fs.readFileSync(path.join(root, 'web', filename), 'utf8'), context);
}
const run = code => vm.runInContext(code, context);

(async () => {
  const offline=run("ContourUE.state({ue_error_code:'bridge_not_running',ue_error:'generic connection error'})");
  assert(offline.message.includes('重启 UE 后需重新执行'));
  assert.equal(offline.setupOpen,true);
  const playing=run("ContourUE.state({ue:{ok:false,world:null,ready:false,play_mode:true}})");
  assert(playing.message.includes('停止 Play'));
  assert.equal(playing.setupOpen,false,'Play mode asks to exit Play instead of rerunning connection setup');
  run("api=fixtureRequest;analysisId='cached';localReady=false;aiReady=false;setBusy(false)");
  assert.equal(await nodes.get('refresh').events.click(), true);
  assert.deepEqual(calls, [{route: '/api/ue', data: undefined}], 'UE button only reads UE status');
  assert.equal(run('localReady'), false);
  assert.equal(run('aiReady'), false);
  assert.equal(nodes.get('generate').disabled, false, 'AI being offline does not block a cached plan');
  assert.equal(nodes.get('connect-code').textContent, 'synthetic connection command');
  assert(nodes.get('connection').textContent.includes('/Game/Synthetic'));

  calls.length = 0;
  response = Error('Synthetic bridge disconnected');
  run('localReady=true;aiReady=true;setBusy(false)');
  assert.equal(await run('refreshUE()'), false);
  assert.equal(run('localReady'), true, 'UE failure leaves AI readiness unchanged');
  assert.equal(run('aiReady'), true);
  assert.equal(run('jobBusy'), false, 'UE failure does not start global reconnect or mark a job running');
  assert.equal(nodes.get('generate').disabled, true);
  assert(nodes.get('connection').textContent.includes('Synthetic bridge disconnected'));
  assert.equal(nodes.get('refresh').disabled, false);

  assert.equal(run("ContourUE.shouldRefresh('analyzing','analyzed')"), true);
  assert.equal(run("ContourUE.shouldRefresh('generating','succeeded')"), true);
  assert.equal(run("ContourUE.shouldRefresh('analyzing','analyzing')"), false);
  assert.equal(run("ContourUE.shouldRefresh('idle','analyzed')"), false);

  const state = {status: 'analyzed', analysis_id: 'cached', elapsed_seconds: 15, message: 'Synthetic completed analysis'};
  calls.length = 0;
  context.fixtureRequest = async (route, data) => {
    calls.push({route, data});
    if (route === '/api/state') return state;
    if (route === '/api/ue') return {ue: {ok: true, ready: true, world: '/Game/Recovered'}, connect_command: 'synthetic'};
    throw Error('Unexpected endpoint: ' + route);
  };
  run("api=fixtureRequest;currentStage='analyzing';setBusy(true)");
  await run('poll()');
  assert.deepEqual(calls.map(item => item.route), ['/api/state', '/api/ue'], 'completing analysis refreshes UE without another analysis or AI environment request');
  assert.equal(nodes.get('generate').disabled, false);
  assert(nodes.get('connection').textContent.includes('/Game/Recovered'));
  console.log('ue_connection_checks_passed');
})().catch(error => {console.error(error); process.exitCode = 1;});
