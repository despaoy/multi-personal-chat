import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve, dirname } from 'node:path';
import test from 'node:test';
import { runInNewContext } from 'node:vm';
import ts from 'typescript';

// Real React hooks/components, controlled HTTP. Optional isolated renderer installation
// keeps production dependencies unchanged (see CHARACTER_SOURCE_UPDATE_UI.md).
const testRequire = createRequire(process.env.CHARACTER_UI_TEST_MODULES || import.meta.url);
const React = testRequire('react');
const { create, act } = testRequire('react-test-renderer');
globalThis.IS_REACT_ACT_ENVIRONMENT = true;
const root = resolve(import.meta.dirname, '../..');
test('the reminder worker shows generic text and only opens the inbox', async () => {
  const listeners = {};
  const notifications = [];
  const destinations = [];
  const self = {
    addEventListener: (type, handler) => { listeners[type] = handler; },
    registration: { showNotification: async (title, options) => notifications.push({ title, ...options }) },
    clients: { openWindow: async url => destinations.push(url) },
    location: { origin: 'https://chat.example.invalid' },
  };
  runInNewContext(readFileSync(resolve(root, 'public/character-push-worker.js'), 'utf8'), { self, URL });
  const pending = [];
  const waitUntil = promise => pending.push(promise);
  const tag = 'a'.repeat(32);
  listeners.push({ data: { json: () => ({ tag: 'invalid' }) }, waitUntil });
  listeners.push({ data: { json: () => ({ tag, body: 'private', url: 'https://wrong.example.invalid' }) }, waitUntil });
  await Promise.all(pending);
  assert.deepEqual(notifications, [{
    title: '有一条角色消息', body: '打开应用查看消息。', tag: 'character-' + tag, renotify: false,
  }]);
  let closed = 0;
  const click = tag => listeners.notificationclick({ notification: { tag, close: () => closed++ }, waitUntil });
  click('other-app');
  click(notifications[0].tag);
  await Promise.all(pending);
  assert.equal(closed, 1);
  assert.deepEqual(destinations, ['https://chat.example.invalid/chat']);
});

const doc = (id, content = id) => ({ id, title: id, content });
const settings = { name: '旅人', persona: '人物', greeting: '你好', scenario: '', relationships: '', examples: [], reference_text: '' };
const character = { id: 'copy', revision: 1, settings_revision: 1, settings, source_character_id: 'author', source_revision: 1 };
const basePlan = () => ({ available: true, revision: 1, source_revision: 2, publication_id: 'pub2', local_corpus_id: 'local1',
  baseline_publication_id: 'pub1', changes: {}, current_sources: [doc('a', '本地'), doc('b', '本地b')],
  incoming_sources: [doc('a', '作者')], sources: [doc('a', '作者')], source_merge: { status: 'conflict', reason: 'explicit_resolution_required',
    actions: [], conflicts: [{ id: 'a', kind: 'both_modified' }, { id: 'b', kind: 'local_modify_author_delete' }], merged_sources: [] } });
const text = value => typeof value === 'string' ? value : Array.isArray(value) ? value.map(text).join('') : value?.children ? text(value.children) : '';
const buttons = renderer => renderer.root.findAllByType('button');
const button = (renderer, label) => {
  const found = buttons(renderer).find(b => text(b).includes(label));
  assert.ok(found, `button missing: ${label}`); return found;
};
const click = async (renderer, label) => { const b = button(renderer, label); assert.ok(!b.props.disabled, `${label} disabled`); await act(async () => b.props.onClick?.()); };
const change = async (node, value) => act(async () => node.props.onChange({ target: { value } }));
test('conversation candidates only schedule after an explicit confirmation', async () => {
  const start = Math.floor(Date.now() / 60_000) * 60;
  const candidate = { source_turn_id: 'source', topic: '明天我有面试', kind: 'event', suggested_at: start + 86400 };
  const policy = { revision: 1, enabled: true, cadence_hours: 48, timezone: 'UTC', quiet_start: null, quiet_end: null, inactivity_hours: null };
  const jobs = [];
  const load = loader({
    getCharacterProactive: async () => ({ available: true, policy, jobs: [] }),
    getCharacterProactiveCandidates: async () => ({ candidates: [candidate] }),
    scheduleCharacterProactive: async (id, job) => jobs.push({ id, ...job }),
  });
  let renderer;
  try {
    const { ProactivePanel } = load('src/components/chat/ProactivePanel.tsx');
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session' })); });
    await click(renderer, '从最近对话查找候选');
    await click(renderer, '使用这句话');
    assert.equal(jobs.length, 0);
    const topic = renderer.root.findAllByType('input').find(input => input.props.readOnly);
    assert.equal(topic.props.value, candidate.topic);
    const form = renderer.root.findAllByType('form').find(item => text(item).includes('安排应用内消息'));
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].source_turn_id, 'source');
    assert.equal(jobs[0].due_at, candidate.suggested_at);
    assert.equal(jobs[0].topic, candidate.topic);
  } finally {
    if (renderer) await act(async () => renderer.unmount());
  }
});

test('manual scheduling refreshes matching suggestions without resubmitting if the refresh fails', async () => {
  const topic = '我11月25日参加面试';
  const jobs = [];
  const { ProactivePanel } = loader({
    getCharacterProactive: async () => ({ available: true, policy: { enabled: true, revision: 1 }, jobs: [...jobs] }),
    getCharacterProactiveCandidates: async () => {
      if (jobs.length) throw new Error('offline');
      return { candidates: [{ source_turn_id: 'one', kind: 'event', topic }] };
    },
    scheduleCharacterProactive: async (_, job) => jobs.push({ ...job, id: 'one', status: 'pending' }),
  })('src/components/chat/ProactivePanel.tsx');
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session' })); });
    await click(renderer, '从最近对话查找候选');
    const form = renderer.root.findAllByType('form').find(item => text(item).includes('安排应用内消息'));
    await change(form.findByType('select'), 'event');
    await change(form.findByProps({ maxLength: 300 }), topic);
    await change(form.findByProps({ type: 'datetime-local' }), '2030-11-26T10:00');
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.equal(jobs.length, 1);
    assert.match(text(renderer.root), /消息已安排，候选刷新失败/);
    assert.match(text(renderer.root), /待发送：我11月25日参加面试/);
    assert.doesNotMatch(text(renderer.root), /使用这句话/);
  } finally { if (renderer) await unmount(renderer); }
});

for (const outcome of ['saved', 'delayed', 'conflict']) test(`outreach reconciles a lost policy response: ${outcome}`, async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const policy = { revision: 1, enabled: true, cadence_hours: 24, timezone: 'UTC',
    quiet_start: null, quiet_end: null, inactivity_hours: null };
  let reads = 0, writes = 0;
  const { ProactivePanel } = loader({
    getCharacterProactive: async () => {
      if (++reads === 2 && outcome === 'delayed') throw new TypeError('offline');
      return { policy: { ...policy }, jobs: policy.enabled ? [{ id: 'one', status: 'pending', topic: '茶会' }] : [] };
    },
    saveCharacterProactive: async (_, draft) => {
      writes++;
      if (outcome === 'conflict') {
        Object.assign(policy, { revision: 2, cadence_hours: 72 });
        throw new ErrorClass(409);
      }
      Object.assign(policy, draft, { revision: 2 });
      throw new TypeError('response lost');
    },
  })('src/components/chat/ProactivePanel.tsx');
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session' })); });
    const form = renderer.root.findAllByType('form')[0];
    await act(async () => form.findAllByType('input')[0].props.onChange({ target: { checked: false } }));
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.equal(reads, 2);
    if (outcome === 'delayed') {
      assert.match(text(renderer.root), /暂时无法核实/);
      await change(form.findByProps({ min: 24 }), '48');
      await act(async () => t.mock.timers.tick(30000));
      assert.equal(form.findByProps({ min: 24 }).props.value, 48);
      assert.match(text(renderer.root), /修改尚未保存。当前未开启主动联系/);
    } else if (outcome === 'conflict') {
      assert.match(text(renderer.root), /设置已在别处更新.*72 小时/);
    } else {
      assert.doesNotMatch(text(renderer.root), /修改尚未保存|设置已在别处更新/);
    }
    assert.equal(writes, 1);
    assert.equal(text(renderer.root).includes('待发送：茶会'), outcome === 'conflict');
    assert.equal(button(renderer, '保存主动联系设置').props.disabled, outcome === 'conflict');
  } finally { if (renderer) await unmount(renderer); }
});

test('outreach polls update open fiction history and distinguish the saved cadence from edits', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const policy = { revision: 1, enabled: true, cadence_hours: 24, timezone: 'UTC',
    quiet_start: null, quiet_end: null, inactivity_hours: null };
  const jobs = [];
  const { ProactivePanel } = loader({
    getCharacterProactive: async () => ({ available: true, policy: { ...policy }, jobs: [...jobs] }),
    getCharacterFictionHistory: async () => ({ entries: [], next_before: null }),
  })('src/components/chat/ProactivePanel.tsx');
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session' })); });
    await click(renderer, '载入剧情记录');
    assert.match(text(renderer.root), /暂无已送达/);
    const cadence = () => renderer.root.findAllByType('input').find(input => input.props.min === 24);
    await change(cadence(), '48');
    Object.assign(policy, { revision: 2, cadence_hours: 72 });
    jobs.push({ kind: 'fiction', status: 'sent', id: 'first', content: '折纸鸢', sent_at: 100 });
    const poll = () => act(async () => t.mock.timers.tick(30000));
    await poll();
    assert.doesNotMatch(text(renderer.root), /暂无已送达/);
    assert.equal(cadence().props.value, 48);
    assert.match(text(renderer.root), /设置已在别处更新.*间隔至少 72 小时/);
    jobs.unshift({ kind: 'fiction', status: 'sent', id: 'second', content: '放纸鸢', sent_at: 200 });
    await poll();
    await poll();
    const entries = renderer.root.findByType('ol').findAllByType('p').map(text);
    assert.deepEqual(entries, ['放纸鸢', '折纸鸢']);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('fiction history opens and loads older entries while outreach is off', async () => {
  const reads = [];
  const policy = { revision: 2, enabled: false, cadence_hours: 48, timezone: 'UTC', quiet_start: null, quiet_end: null, inactivity_hours: null };
  const load = loader({
    getCharacterProactive: async () => ({ available: true, policy, jobs: [] }),
    getCharacterFictionHistory: async (id, before) => {
      reads.push({ id, before });
      return before
        ? { entries: [{ id: 'old', content: '较早的剧情', sent_at: 100 }], next_before: null }
        : { entries: [{ id: 'current', content: '最近的剧情', sent_at: 200 }], next_before: 'current' };
    },
  });
  let renderer;
  try {
    const { ProactivePanel } = load('src/components/chat/ProactivePanel.tsx');
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session' })); });
    await click(renderer, '载入剧情记录');
    await click(renderer, '加载更早记录');
    assert.deepEqual(reads, [{ id: 'session', before: undefined }, { id: 'session', before: 'current' }]);
    assert.ok(text(renderer.root.findByType('ol')).includes('最近的剧情'));
    assert.ok(text(renderer.root.findByType('ol')).includes('较早的剧情'));
    assert.equal(buttons(renderer).some(item => text(item).includes('加载更早记录')), false);
  } finally {
    if (renderer) await act(async () => renderer.unmount());
  }
});

function loader(api) {
  const cache = new Map();
  function load(file) {
    const path = resolve(root, file);
    if (cache.has(path)) return cache.get(path);
    const source = readFileSync(path, 'utf8');
    const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true } }).outputText;
    const loadedModule = { exports: {} }; cache.set(path, loadedModule.exports);
    const req = id => {
      if (id === 'react' || id === 'react/jsx-runtime') return testRequire(id);
      if (id === '@/lib/api' && api) return {
        api: {
          getCharacterProactiveInbox: async () => ({ messages: [] }),
          getCharacterBrowserPush: async () => ({ public_key: null, subscription_ids: [] }),
          ...api,
        }, ApiRequestError: ErrorClass,
      };
      if (id.startsWith('@/components/ui/')) {
        const tag = id.endsWith('button') ? 'button' : id.endsWith('input') ? 'input' : 'label';
        const name = tag[0].toUpperCase() + tag.slice(1);
        return { [name]: props => { const hostProps = { ...props }; delete hostProps.asChild; return React.createElement(tag, hostProps); } };
      }
      if (id === 'next/link') return { __esModule: true, default: props => React.createElement('a', props) };
      if (id.includes('/layout/')) return { AppLayout: ({ children }) => children, AuthGuard: ({ children }) => children };
      const location = id.startsWith('@/') ? resolve(root, 'src', id.slice(2)) : resolve(dirname(path), id);
      for (const suffix of ['.tsx', '.ts']) {
        try { return load(location + suffix); } catch (error) { if (error.code !== 'ENOENT') throw error; }
      }
      throw new Error(`Unexpected require ${id}`);
    };
    new Function('require', 'module', 'exports', compiled)(req, loadedModule, loadedModule.exports);
    cache.set(path, loadedModule.exports); return loadedModule.exports;
  }
  return load;
}
class ErrorClass extends Error { constructor(status) { super(`HTTP ${status}`); this.status = status; } }
function harness(overrides = {}) {
  const calls = { get: 0, preview: [], confirm: [], save: 0, publish: 0 };
  const api = {
    getCharacterSourceUpdate: async () => { calls.get++; return structuredClone(basePlan()); },
    previewCharacterSourceUpdate: async (_id, request) => {
      calls.preview.push(structuredClone(request));
      return { ...request, preview_id: 'exact', baseline_publication_id: 'pub1', settings, sources: [doc('a', '本地')],
        source_merge: { status: 'ready', actions: [], conflicts: [], resolved_conflicts: [{ id: 'a', choice: 'local' }, { id: 'b', choice: 'author' }] } };
    },
    confirmCharacterSourceUpdate: async (_id, preview) => { calls.confirm.push(preview); return { ...character, revision: 2 }; },
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterSources: async () => ({ corpora: [{ id: 'edition', created_at: '2026-11-19', index_status: 'completed', index_attempt: 1 }] }),
    getCharacterSources: async () => ({ sources: [doc('a')] }),
    publishCharacterSources: async (_id, _revision, sources) => { calls.publish++; return { id: 'new', index_status: 'completed', created_at: '2026-11-19', sources }; },
    saveLibraryCharacter: async () => { calls.save++; return { ...character, revision: 2 }; },
    ...overrides,
  };
  return { api, calls, load: loader(api) };
}
async function panel(h = harness()) {
  let locked = false, begins = 0, imported = 0;
  const Component = h.load('src/components/chat/CharacterSourceUpdatePanel.tsx').CharacterSourceUpdatePanel;
  let renderer;
  await act(async () => { renderer = create(React.createElement(Component, { character, disabled: false,
    begin: () => { begins++; if (locked) return false; locked = true; return true; }, end: () => { locked = false; },
    onImported: async () => { imported++; } })); });
  return { ...h, renderer, locked: () => locked, begins: () => begins, imported: () => imported };
}
async function choices(renderer) {
  const radios = renderer.root.findAllByType('input').filter(n => n.props.type === 'radio');
  assert.equal(radios.length, 4);
  await act(async () => radios[0].props.onChange());
  await act(async () => radios[3].props.onChange());
}
async function unmount(renderer) { await act(async () => renderer.unmount()); }

test('inherited citations keep their own source edition even when titles and lines match', async () => {
  const { ChatTranscript } = loader()('src/components/chat/ChatTranscript.tsx');
  const turn = (id, excerpt) => ({ id, evidence: { sources: [
    { id, title: '夜航.txt', excerpt, line_start: 3, line_end: 3 },
  ] } });
  const history = [turn('legacy', '红绳'), { ...turn('older', '青铜钥匙'), source_corpus_id: '11111111aaaa' }];
  let renderer;
  try {
    await act(async () => {
      renderer = create(React.createElement(ChatTranscript, {
        session: { character: { settings }, baseline: { history }, source_corpus_id: '22222222bbbb' },
        turns: [turn('current', '白鸽')], turnMemories: new Map(),
      }));
    });
    const citations = renderer.root.findAllByType('details').filter(node => text(node).startsWith('本条回答的资料出处')).map(text);
    assert.equal(citations.length, 3);
    assert.doesNotMatch(citations[0], /资料版本/);
    assert.match(citations[1], /资料版本 11111111.*第 3 行.*青铜钥匙/);
    assert.match(citations[2], /资料版本 22222222.*第 3 行.*白鸽/);
  } finally { if (renderer) await unmount(renderer); }
});

test('chat distinguishes withdrawn editions, empty searches and older unavailable results', async () => {
  const { ChatTranscript } = loader()('src/components/chat/ChatTranscript.tsx');
  const turn = reason => ({ id: reason, evidence: { retrieval_status: 'character_abstention', reason } });
  let renderer;
  try {
    await act(async () => {
      renderer = create(React.createElement(ChatTranscript, {
        session: { character: { settings }, baseline: { history: [turn('source_version_revoked')] } },
        turns: ['no_matching_original_sources', 'retrieval_unavailable', 'unknown'].map(turn),
        turnMemories: new Map(),
      }));
    });
    assert.match(text(renderer.root.findByType('details')), /已撤销.*未读取/);
    const articles = renderer.root.findAllByType('article').map(text);
    assert.match(articles[0], /没找到匹配的原文/);
    assert.match(articles[1], /未能读取原作资料/);
    assert.match(articles[2], /未取得足够的资料依据/);
  } finally { if (renderer) await unmount(renderer); }
});

test('chat citations locate unique quotes only within complete saved passages', async () => {
  const { ChatTranscript } = loader()('src/components/chat/ChatTranscript.tsx');
  const source = {
    id: 'chapter', title: '夜航', excerpt: '船靠岸了。\n\n灯亮了。\n风停了。\n灯亮了。',
    line_start: 20, line_end: 24, truncated: false,
    answer_excerpt: '靠岸', evidence_quote: '船靠岸了。',
    additional_claims: [
      { answer_excerpt: '风停', evidence_quote: '灯亮了。\n风停了。' },
      { answer_excerpt: '开灯', evidence_quote: '灯亮了。' },
    ],
  };
  const turns = [{}, { truncated: true }, { line_end: 23 }, { line_start: null }].map((overrides, i) =>
    ({ id: String(i), evidence: { sources: [{ ...source, ...overrides }] } }));
  let renderer;
  try {
    await act(async () => {
      renderer = create(React.createElement(ChatTranscript, {
        session: { character: { settings }, baseline: { history: [] } }, turns, turnMemories: new Map(),
      }));
    });
    const sections = renderer.root.findAllByType('section');
    assert.equal(sections.length, turns.length);
    const labels = section => section.findAllByType('dt').map(text).filter(label => label.startsWith('对应原文'));
    assert.deepEqual(labels(sections[0]), ['对应原文（第 20 行）', '对应原文（第 22—23 行）', '对应原文']);
    for (const section of sections.slice(1)) assert.deepEqual(labels(section), Array(3).fill('对应原文'));
  } finally { if (renderer) await unmount(renderer); }
});

test('turn counts reflect current extractions without grouping private copies or manual notes by position', () => {
  const { memoriesByTurn, turnMemoryLabel } = loader({})('src/components/chat/MemoryList.tsx');
  const record = { source_session_id: 'here', source_turn_id: 'turn', source_request_id: 'request',
    origin: 'conversation', status: 'pending' };
  const confirmed = { ...record, status: 'confirmed', origin: 'user' };
  const memories = [record, confirmed, { ...record, source_session_id: 'elsewhere' },
    { ...record, origin: 'shared' }, { ...confirmed, source_request_id: undefined }];
  const byTurn = memoriesByTurn({ id: 'here', state: { memories } });
  assert.deepEqual(byTurn.get('turn'), [record, confirmed]);
  assert.equal(turnMemoryLabel(byTurn.get('turn')), '本轮记忆 · 已确认 1 条 · 待确认 1 条');
});

test('habit filtering includes verified and proposed habits without repeating grounded qualifiers', async () => {
  const { MemoryList } = loader({})('src/components/chat/MemoryList.tsx');
  const base = { origin: 'conversation', status: 'pending', fact_kind: 'other_user_fact' };
  const memories = [
    { ...base, id: 'coffee', status: 'confirmed', memory_key: 'fact_habit_喝_咖啡', content: '用户平时不喝咖啡' },
    { ...base, id: 'food', evidence: '我平时只吃素食。', qualifiers: { frequency: '我平时只吃素食' },
      content: '用户明确提到：我平时只吃素食。（frequency=我平时只吃素食）' },
    { ...base, id: 'tea', evidence: '今天不喝茶，晚上要早睡。', qualifiers: { time: '今天不喝茶', condition: '晚上要早睡' },
      content: '用户明确提到：今天不喝茶，晚上要早睡。（time=今天不喝茶；condition=晚上要早睡）' },
    { ...base, id: 'note', origin: 'user', memory_key: 'fact_habit_喝_茶', evidence: '我平时喝茶',
      content: '手写标注（time=周日）', qualifiers: { time: '周日' } },
  ];
  let renderer;
  await act(async () => { renderer = create(React.createElement(MemoryList, { memories }, () => null)); });
  const rows = () => renderer.root.findAllByType('li').map(text);
  assert.equal(rows()[2], '待确认 · 对话提取用户明确提到：今天不喝茶，晚上要早睡。');
  assert.match(rows()[3], /手写标注（time=周日）/);
  await act(async () => renderer.root.findByProps({ type: 'checkbox' }).props.onChange({ target: { checked: true } }));
  assert.deepEqual(rows(), ['已确认 · 对话提取 · 习惯用户平时不喝咖啡', '待确认 · 对话提取 · 习惯用户明确提到：我平时只吃素食。']);
  await unmount(renderer);
});

test('event excerpts distinguish two records without relabeling corrected or shared text', async () => {
  const { MemoryList } = loader({})('src/components/chat/MemoryList.tsx');
  const evidence = '包在“星砂柜”。下周再来。';
  const record = { fact_kind: 'shared_event', origin: 'conversation', status: 'pending', evidence,
    content: '用户原话事件记录：' + JSON.stringify(evidence) };
  const memories = [
    { ...record, id: 'bag', memory_key: 'event_星砂柜' },
    { ...record, id: 'visit', memory_key: 'event_下周再来' },
    { ...record, id: 'edit', memory_key: 'event_下周再来', origin: 'user', status: 'confirmed', content: '不确定下周再来。' },
    { ...record, id: 'copy', memory_key: 'event_旧主题', origin: 'shared', status: 'confirmed', evidence: undefined },
  ];
  let renderer;
  try {
    await act(async () => {
      renderer = create(React.createElement(MemoryList, { memories }, memory => memory.id));
    });
    const rows = renderer.root.findAllByType('li');
    assert.deepEqual(rows.map(row => row.findAllByType('strong').map(text)),
      [['原文片段「星砂柜」'], ['原文片段「下周再来」'], [], []]);
    assert.ok(rows.every((row, i) => text(row).includes(memories[i].content)));
    assert.ok(text(rows[3]).includes('共享带入'));
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('retry progress stays connected across the previous attempt ending before admission', async () => {
  const original = globalThis.EventSource;
  let stream, renderer;
  globalThis.EventSource = function EventSource() {
    stream = new EventTarget();
    stream.close = function close() { this.closed = true; };
    return stream;
  };
  const { GenerationDraft } = loader({})('src/components/chat/GenerationDraft.tsx');
  const emit = (attempt, status, draft_text) => act(async () => {
    const data = JSON.stringify({ request_id: 'same', attempt, status, draft_text });
    stream.dispatchEvent(new MessageEvent('generation', { data }));
  });
  try {
    await act(async () => {
      renderer = create(React.createElement(GenerationDraft, { sessionId: 'room', requestId: 'same', previousAttempt: 1 }));
    });
    await emit(1, 'failed', '上次草稿');
    assert.ok(!stream.closed);
    await act(async () => stream.onerror());
    assert.doesNotMatch(text(renderer.root), /停止|上次草稿|中断/);
    await emit(2, 'running', '本次草稿');
    assert.match(text(renderer.root), /本次草稿/);
    await emit(2, 'completed');
    assert.equal(stream.closed, true);
    assert.doesNotMatch(text(renderer.root), /本次草稿/);
    assert.match(text(renderer.root), /已保存/);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.EventSource = original;
  }
});

test('chat distinguishes a prior failure, a new explained failure and a committed edit after a timeout', async () => {
  const body = { request_id: 'original', revision: 4, message: '上一次编辑', replace_turn_id: 'turn' };
  const generation = { status: 'failed', request_id: body.request_id, attempt: 1, error_code: 'local_model_required', body };
  const snapshot = { session: { id: 'room', revision: 4 }, turns: [{ id: 'turn' }], generation };
  const submissions = [];
  const timeout = new Error('send timed out');
  const { useCharacterChatGeneration } = loader({
    sendCharacterChat: async (id, message) => {
      submissions.push([id, structuredClone(message)]);
      throw timeout;
    },
  })('src/hooks/useCharacterChatGeneration.ts');
  let chat, renderer, sharedRefreshes = 0;
  function Probe() {
    chat = useCharacterChatGeneration(snapshot, { paused: false, onPoll: assert.fail, onReplaced: () => { sharedRefreshes++; } });
    return null;
  }
  const send = () => chat.send({
    reload: async () => {
      if (submissions.length === 1) return snapshot;
      if (submissions.length === 2) return { ...snapshot, generation: { ...generation, attempt: 2 } };
      return { ...snapshot, turns: [{ request_id: 'original' }] };
    },
    refreshSessions: async () => assert.fail('Recovery already loaded the committed turn'),
  });
  try {
    await act(async () => { renderer = create(React.createElement(Probe)); });
    await act(async () => chat.restoreDraft('room', body));
    assert.equal(chat.editing, 'turn');
    await act(async () => assert.rejects(send, error => error === timeout));
    assert.equal(chat.draft, body.message);
    await act(send);
    assert.equal(chat.draft, body.message);
    assert.equal(chat.polling, false);
    await act(send);
    assert.deepEqual(submissions, [['room', body], ['room', body], ['room', body]]);
    assert.equal(chat.draft, '');
    assert.equal(chat.editing, undefined);
    assert.equal(sharedRefreshes, 1);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

for (const refresh of ['poll', 'manual']) test(`a saved reply survives failed reads and unlocks on ${refresh} refresh`, async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const session = { id: 'room', revision: 4 };
  const turns = [];
  const { useCharacterChatGeneration } = loader({
    sendCharacterChat: async (_, body) => { turns.push(body); return body; },
    getCharacterChat: async () => ({ session: { ...session, revision: 5 }, turns }),
  })('src/hooks/useCharacterChatGeneration.ts');
  let chat, renderer, applySnapshot;
  function Probe() {
    const [snapshot, onPoll] = React.useState({ session, turns: [{ id: 'turn' }] });
    applySnapshot = onPoll;
    chat = useCharacterChatGeneration(snapshot, { paused: false, onPoll });
    return null;
  }
  try {
    await act(async () => { renderer = create(React.createElement(Probe)); });
    await act(async () => chat.resetDraft('换个结尾', 'turn'));
    await act(async () => assert.rejects(chat.send({
      reload: async () => { throw new Error('offline'); },
    }), /回复已保存.*刷新会话/));
    assert.equal(chat.draft, '');
    assert.equal(chat.editing, undefined);
    assert.equal(chat.polling, true);
    await act(async () => chat.setDraft('下一句'));
    assert.equal(chat.canSend, false);
    if (refresh === 'manual') {
      const latest = { session: { ...session, revision: 5 }, turns };
      await act(async () => {
        chat.reconcileDraft(latest);
        applySnapshot(latest);
      });
    } else {
      await act(async () => t.mock.timers.tick(1500));
    }
    assert.equal(chat.polling, false);
    assert.equal(chat.generating, false);
    assert.equal(chat.draft, '下一句');
    assert.equal(chat.canSend, true);
    assert.equal(turns.length, 1);

    await act(async () => assert.rejects(chat.send({
      reload: async () => ({ session: { ...session, revision: 6 }, turns }),
      refreshSessions: async () => { throw new TypeError('Failed to fetch'); },
    }), /回复已保存.*会话列表刷新失败.*无需重发/));
    assert.equal(chat.draft, '');
    assert.equal(chat.polling, false);
    assert.equal(turns.length, 2);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

function chatRefs(getRenderer) {
  return { createNodeMock: element => element.props.id === 'chat-message' ? {
    get value() { return getRenderer().root.findByProps({ id: 'chat-message' }).props.value; },
    focus() {},
  } : null };
}

test('retraction clears only removed edit targets, even when the session list fails to refresh', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => true };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  let turns = ['红茶', '花茶', '绿茶'].map(id => ({ id, message: id, reply: '好' }));
  let fail = false;
  let concurrent = false;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => {
      if (!turns.length) throw new Error('列表刷新失败');
      return { sessions: [session] };
    },
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async () => {
      if (turns.length === 2 || concurrent) throw new Error('会话刷新失败');
      return { session: { ...session }, turns };
    },
    retractCharacterChat: async (_, id) => {
      if (fail) throw new Error('撤回失败');
      turns = turns.slice(0, turns.findIndex(turn => turn.id === id));
      session.revision += concurrent ? 2 : 1;
      return { ...session };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    const retract = index => act(async () => buttons(renderer).filter(b => text(b) === '从此处撤回')[index].props.onClick());
    await change(input(), '下一句');
    await retract(2);
    assert.equal(input().props.value, '下一句');
    assert.doesNotMatch(text(renderer.root), /绿茶/);
    assert.match(text(renderer.root), /已撤回.*会话刷新失败/);
    globalThis.window.confirm = () => false;
    await click(renderer, '编辑');
    assert.equal(input().props.value, '下一句');
    assert.doesNotMatch(text(renderer.root), /编辑消息并替换后续走向/);
    globalThis.window.confirm = () => true;
    await click(renderer, '编辑');
    await change(input(), '改成乌龙');
    let warning;
    globalThis.window.confirm = message => { warning = message; return true; };
    await retract(1);
    assert.doesNotMatch(warning, /未保存的改动/);
    assert.equal(input().props.value, '改成乌龙');
    globalThis.window.confirm = message => { warning = message; return false; };
    await retract(0);
    assert.match(warning, /未保存的改动将丢失/);
    assert.equal(input().props.value, '改成乌龙');
    assert.equal(turns.length, 1);
    globalThis.window.confirm = () => true;
    fail = true;
    await retract(0);
    assert.equal(input().props.value, '改成乌龙');
    assert.match(text(renderer.root), /编辑消息并替换后续走向/);
    fail = false;
    await retract(0);
    assert.match(text(renderer.root), /列表刷新失败/);
    assert.equal(input().props.value, '');
    assert.doesNotMatch(text(renderer.root), /编辑消息并替换后续走向/);
    turns = ['乌龙', '白茶', '普洱'].map(id => ({ id, message: id, reply: '好' }));
    session.revision += turns.length;
    await click(renderer, '刷新会话');
    await change(input(), '下一壶');
    concurrent = true;
    await retract(0);
    assert.match(text(renderer.root), /已撤回，暂时无法读取最新会话/);
    assert.doesNotMatch(text(renderer.root), /白茶|从此处撤回/);
    assert.equal(button(renderer, '发送').props.disabled, true);
    concurrent = false;
    await click(renderer, '刷新会话');
    assert.equal(input().props.value, '下一壶');
    assert.equal(button(renderer, '发送').props.disabled, false);
    assert.doesNotMatch(text(renderer.root), /编辑消息并替换后续走向/);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('manual refresh reconciles restored edits without resending or losing the next draft', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  const body = { request_id: 'edit', revision: 4, message: '改成桂花茶', replace_turn_id: 'old' };
  let snapshot = { session, turns: [{ id: 'old', message: '红茶', reply: '好' }],
    generation: { status: 'failed', request_id: 'edit', body } };
  const sent = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async () => snapshot,
    sendCharacterChat: async (_, message) => { sent.push(message); },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    await click(renderer, '恢复到输入框');
    assert.equal(input().props.value, body.message);
    await change(input(), '下一句');
    snapshot = { session: { ...session, revision: 5 }, turns: [{ id: 'new', request_id: 'edit', message: body.message, reply: '好' }] };
    await click(renderer, '刷新会话');
    assert.equal(input().props.value, '下一句');
    assert.doesNotMatch(text(renderer.root), /编辑消息并替换后续走向/);
    await click(renderer, '编辑');
    await change(input(), '还没发出的改写');
    snapshot = { session: { ...session, revision: 6 }, turns: [] };
    await click(renderer, '刷新会话');
    assert.equal(input().props.value, '还没发出的改写');
    assert.match(text(renderer.root), /原消息已撤回或被替换/);
    assert.equal(buttons(renderer).find(button => text(button) === '保存并继续').props.disabled, true);
    await click(renderer, '取消编辑');
    assert.equal(input().props.value, '');
    assert.equal(sent.length, 0);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('reloading a queued retry hides stale failure and polls through admission without resending', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  const queued = { session, turns: [], generation_queued: true,
    generation: { status: 'failed', request_id: 'retry', body: { message: '红茶' } } };
  const responses = [queued, queued, { session, turns: [], generation: { status: 'running', lease_until: 100 } },
    { session: { ...session, revision: 5 }, turns: [{ id: 'new', message: '红茶', reply: '茶已泡好' }] }];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async () => responses.shift(),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    const send = () => buttons(renderer).find(button => text(button) === '发送');
    await change(input(), '下一句');
    assert.match(text(renderer.root), /正在排队/);
    assert.doesNotMatch(text(renderer.root), /恢复到输入框|上次生成未完成/);
    assert.equal(send().props.disabled, true);
    for (const delay of [1500, 3000]) await act(async () => t.mock.timers.tick(delay));
    assert.match(text(renderer.root), /正在等待正式回复/);
    await act(async () => t.mock.timers.tick(3000));
    assert.match(text(renderer.root), /茶已泡好/);
    assert.equal(input().props.value, '下一句');
    assert.equal(send().props.disabled, false);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('a delayed refresh cannot reopen a chat removed by proactive polling', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  const snapshot = { session, turns: [{ id: 'turn', message: '原消息', reply: '原回复' }] };
  let reads = 0;
  let release;
  let removed = false;
  let releaseShares;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: removed ? [] : [session] }),
    listSharedChatMemories: () => new Promise(resolve => { releaseShares = resolve; }),
    getCharacterProactive: async () => {
      // A second immediate 404 on remount would hide the stale snapshot again.
      if (removed) throw new Error('连接中断');
      if (release) {
        removed = true;
        throw new ErrorClass(404);
      }
      return { policy: { enabled: false, revision: 0 }, jobs: [] };
    },
    getCharacterChat: async () => ++reads === 1 ? snapshot : new Promise(resolve => { release = () => resolve(snapshot); }),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    assert.match(text(renderer.root), /原回复/);
    await click(renderer, '刷新会话');
    await act(async () => t.mock.timers.tick(30000));
    assert.match(text(renderer.root), /会话已删除或不可访问/);
    assert.doesNotMatch(text(renderer.root), /原消息|原回复/);
    await act(async () => {
      release();
      releaseShares({ memories: [{ id: 'share', source_session_id: 'room', memory: { content: '过期共享' } }] });
    });
    assert.doesNotMatch(text(renderer.root), /原消息|原回复|过期共享/);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const mode of ['poll', 'refresh', 'restored', 'edit']) test(`missing chat detaches local drafts only: ${mode}`, async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => false };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const other = { ...session, id: 'other', title: '另一间' };
  const turn = { id: 'turn', message: '原消息', reply: '原回复' };
  const body = { message: '服务器保留的消息', revision: 4, request_id: 'failed' };
  let missing = false;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session, other] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async id => {
      if (id === other.id) return { session: other, turns: [] };
      if (missing) throw new ErrorClass(404);
      return { session, turns: [turn], generation_queued: mode === 'poll',
        generation: mode === 'restored' ? { status: 'failed', request_id: body.request_id, body } : undefined };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const field = id => renderer.root.findByProps({ id });
    if (mode === 'restored') {
      await click(renderer, '恢复到输入框');
      await change(field('chat-message'), body.message + '！');
    } else if (mode === 'edit') await click(renderer, '编辑输入');
    else {
      await change(field('creative-input-kind'), 'author');
      await change(field('chat-message'), '来一段雨景');
      await click(renderer, '创建分支');
      await change(field('branch-title'), '另一条路');
      await change(field('chat-hypothesis'), '假如没有下雨');
    }
    missing = true;
    if (mode === 'poll') await act(async () => t.mock.timers.tick(1500));
    else await click(renderer, '刷新会话');
    assert.equal(renderer.root.findAllByProps({ id: 'chat-message' }).length, 0);
    assert.doesNotMatch(JSON.stringify(renderer.toJSON()), /原消息|原回复|服务器保留的消息/);
    const detached = () => renderer.root.findAllByProps({ 'aria-label': '未发送的本机草稿' });
    if (mode === 'restored' || mode === 'edit') return assert.equal(detached().length, 0);
    for (const [label, value] of [['作者指令', '来一段雨景'], ['未保存的分支名称', '另一条路'], ['未保存的剧情前提', '假如没有下雨']]) {
      const field = detached()[0].findByProps({ 'aria-label': label });
      assert.ok(field.props.readOnly);
      assert.equal(field.props.value, value);
    }
    await click(renderer, '另一间');
    assert.equal(detached().length, 1);
    if (mode === 'poll') await click(renderer, '丢弃本机草稿');
    globalThis.window.confirm = () => true;
    await click(renderer, '另一间');
    assert.equal(detached().length, 0);
    assert.equal(field('chat-message').props.value, '');
    assert.equal(field('creative-input-kind').props.value, 'story');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const lost of [true, false]) test(`committed edit invalidates old shares even when offline (lost receipt: ${lost})`, async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const animationFrame = globalThis.requestAnimationFrame;
  const originalEvents = globalThis.EventSource;
  t.after(() => { globalThis.EventSource = originalEvents; });
  globalThis.EventSource = class extends EventTarget { close() {} };
  t.after(() => { globalThis.requestAnimationFrame = animationFrame; });
  globalThis.requestAnimationFrame = () => 0;
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => true };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  const shares = [
    { id: 'keep', source_session_id: 'other', memory: { content: '保留的共享条目' } },
    { id: 'old', source_session_id: 'room', memory: { content: '已失效的共享条目' } },
  ];
  let saved;
  let disconnected = true;
  let refreshes = 0;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => {
      if (!saved) return { memories: shares };
      refreshes++;
      if (!lost) throw new TypeError('offline');
      return { memories: shares.slice(0, 1) };
    },
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    sendCharacterChat: async (_, body) => {
      saved = body;
      if (lost) throw new TypeError('response lost');
    },
    getCharacterChat: async () => {
      if (!saved) return { session, turns: [{ id: 'old', message: '红茶', reply: '好' }] };
      if (disconnected) throw new TypeError('offline');
      return { session: { ...session, revision: 5 }, turns: [{ ...saved, id: 'new', reply: '改写已保存' }] };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    await click(renderer, '编辑');
    await change(renderer.root.findByProps({ id: 'chat-message' }), '乌龙');
    const form = renderer.root.findAllByType('form').find(node => text(node).includes('保存并继续'));
    await act(async () => form.props.onSubmit({ preventDefault() {}, currentTarget: { closest: () => null } }));
    assert.equal(saved.replace_turn_id, 'old');
    assert.match(text(renderer.root), lost ? /暂时无法确认是否保存/ : /共享列表刷新失败/);
    disconnected = false;
    await act(async () => t.mock.timers.tick(1500));
    assert.match(text(renderer.root), /改写已保存/);
    assert.equal(refreshes, 1);
    await click(renderer, '新会话');
    assert.match(text(renderer.root), /保留的共享条目/);
    assert.doesNotMatch(text(renderer.root), /已失效的共享条目/);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('chat retains the draft but only reuses a request while polling confirms the same revision', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const initial = { session: { id: 'room', revision: 4 }, turns: [] };
  const submissions = [];
  let latest = initial;
  const disconnect = async () => { throw new Error('disconnected'); };
  const { useCharacterChatGeneration } = loader({
    sendCharacterChat: async (_, body) => {
      submissions.push(structuredClone(body));
      await disconnect();
    },
    getCharacterChat: async () => latest,
  })('src/hooks/useCharacterChatGeneration.ts');
  let chat, renderer;
  function Probe() {
    const [snapshot, onPoll] = React.useState(initial);
    chat = useCharacterChatGeneration(snapshot, { paused: false, onPoll });
    return null;
  }
  const send = () => act(async () => assert.rejects(chat.send({ reload: disconnect }), /disconnected/));
  try {
    await act(async () => { renderer = create(React.createElement(Probe)); });
    await act(async () => chat.setDraft('还在吗？'));
    await send();
    await act(async () => t.mock.timers.tick(1500));
    await send();
    assert.deepEqual(submissions[1], submissions[0]);

    latest = { session: { id: 'room', revision: 5 }, turns: [{ request_id: 'another' }] };
    await act(async () => t.mock.timers.tick(1500));
    assert.equal(chat.polling, false);
    assert.equal(chat.draft, '还在吗？');
    assert.equal(submissions.length, 2);
    await send();
    assert.equal(submissions[2].revision, 5);
    assert.notEqual(submissions[2].request_id, submissions[0].request_id);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('chat polls after a transient disconnect and ignores a response after changing sessions', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const requests = [];
  const applied = [];
  const onPoll = snapshot => applied.push(snapshot);
  const errors = [];
  const onPollError = message => errors.push(message);
  let finishPoll;
  const held = new Promise(resolve => { finishPoll = resolve; });
  const { useCharacterChatGeneration } = loader({
    getCharacterChat: async id => {
      requests.push(id);
      if (requests.length === 1) throw new Error('disconnected');
      return held;
    },
  })('src/hooks/useCharacterChatGeneration.ts');
  const running = { session: { id: 'room' }, generation: { status: 'running', request_id: 'original' } };
  function Probe({ snapshot }) {
    useCharacterChatGeneration(snapshot, { paused: false, onPoll, onPollError });
    return null;
  }
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(Probe, { snapshot: running })); });
    await act(async () => t.mock.timers.tick(1499));
    assert.deepEqual(requests, []);
    await act(async () => t.mock.timers.tick(1));
    await act(async () => t.mock.timers.tick(2999));
    assert.deepEqual(requests, ['room']);
    assert.equal(errors.length, 1);
    assert.match(errors[0], /自动重试查询/);
    await act(async () => t.mock.timers.tick(1));
    assert.deepEqual(requests, ['room', 'room']);
    await act(async () => renderer.update(React.createElement(Probe, { snapshot: { session: { id: 'other' } } })));
    await act(async () => finishPoll({ ...running, turns: [] }));
    await act(async () => t.mock.timers.tick(5000));
    assert.deepEqual(requests, ['room', 'room']);
    assert.deepEqual(applied, []);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('story review separates inherited events and delivered facts, and locates the original turn', async () => {
  const { CreativeSummaryReview } = loader()('src/components/chat/CreativeSummary.tsx');
  const card = { id: 'messenger', kind: 'character', title: '青竹', enabled: true, track_knowledge: true };
  const parent = { id: 'old', message: '青竹看见蓝旗。', reply: '原价125元，后改50元，再降到25元。📋原价二十五元。十元。最终成交五元。' };
  const local = { id: 'new', input_kind: 'author', message: '秘密指令', reply: '青竹当面告诉旅人地点。' };
  const first = { turn_id: parent.id, role: 'user', quote: parent.message };
  const last = { turn_id: local.id, role: 'assistant', quote: local.reply };
  const segment = { summary: '一段旅程', source_request_id: 'a',
    evidence: [last, first, { ...last, role: 'user', quote: local.message }, { ...first, quote: '失效原文' },
      ...['25元', '50元'].map(quote => ({ ...first, role: 'assistant', quote })),
      { ...first, role: 'assistant', quote: '五元', offset_utf16: parent.reply.lastIndexOf('五元') }],
    knowledge_clues: [{ ...first, setting_id: card.id, method: '目睹' },
      ...['十元。', '最终成交五元。'].map(quote => ({ ...first, role: 'assistant', quote, setting_id: card.id, method: '转述' })),
      { ...last, method: '转述' },
      { ...last, setting_id: 'removed', method: '亲历' }] };
  const namesake = { ...card, id: 'other' };
  const session = { character, baseline: { history: [parent] }, state: { creative: { settings: [namesake, card] }, summaries: [segment] } };
  const jumps = [];
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(CreativeSummaryReview, {
      session, turns: [local], onSource: id => jumps.push(id),
    })); });
    const rows = renderer.root.findAllByType('blockquote');
    assert.equal(rows.length, 7);
    assert.match(text(rows[0]), /分叉前.*剧情输入.*蓝旗.*青竹（设定 2）.*目睹/);
    assert.match(text(rows[1]), /分叉前.*剧情回复.*50元/);
    assert.match(text(rows[2]), /分叉前.*剧情回复.*25元/);
    assert.match(text(rows[3]), /分叉前.*剧情回复.*十元。.*青竹.*转述/);
    assert.match(text(rows[4]), /分叉前.*剧情回复.*五元。.*青竹.*转述/);
    assert.match(text(rows[5]), /分叉前.*剧情回复.*五元/);
    assert.match(text(rows[6]), /本分支.*剧情回复.*地点.*旅人.*转述/);
    assert.doesNotMatch(text(renderer.root), /亲历|秘密指令|失效原文|messenger/);
    for (const row of rows) await act(async () => row.findByType('button').props.onClick());
    assert.deepEqual(jumps, ['old', 'old', 'old', 'old', 'old', 'old', 'new']);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('cast knowledge follows the saved card, never a matching name or edited draft', async () => {
  const { CreativeSettings } = loader()('src/components/chat/CreativeSettings.tsx');
  const card = { id: 'a', kind: 'character', title: '青竹', content: '司书', enabled: true, locked: false, track_knowledge: true };
  const saved = { mode: 'roleplay', temperature: 0.85, sources: 'off', settings: [card] };
  const knowledge = [
    { setting_id: 'a', turn_id: 'first', role: 'assistant', method: '目睹', quote: '她见过蓝图。' },
    { setting_id: 'b', turn_id: 'other', role: 'user', method: '转述', quote: '只在另一张卡。' },
  ];
  let renderer, draft, source;
  const view = (item = card) => React.createElement(CreativeSettings, {
    saved, knowledge, value: { ...saved, settings: [item] }, disabled: false,
    onSource: id => { source = id; }, onChange: config => { draft = config.settings[0]; },
  });
  const tracking = () => renderer.root.findAllByType('label').find(l => text(l).includes('参与人物记忆')).findByType('input');
  try {
    await act(async () => { renderer = create(view()); });
    assert.match(text(renderer.root), /目睹.*她见过蓝图/);
    assert.doesNotMatch(text(renderer.root), /只在另一张卡/);
    await click(renderer, '查看原文');
    assert.equal(source, 'first');
    await act(async () => tracking().props.onChange({ target: { checked: false } }));
    assert.ok(!('track_knowledge' in draft));
    await act(async () => renderer.update(view(draft)));
    assert.doesNotMatch(text(renderer.root), /她见过蓝图/);
    await act(async () => tracking().props.onChange({ target: { checked: true } }));
    assert.deepEqual(draft, card);
    await act(async () => renderer.update(view(draft)));
    await change(renderer.root.findByProps({ value: 'character' }), 'world');
    assert.ok(!('track_knowledge' in draft));
    for (const patch of [{ id: 'b' }, { title: '小满' }, { content: '船长' }, { enabled: false }]) {
      await act(async () => renderer.update(view({ ...card, ...patch })));
      assert.doesNotMatch(text(renderer.root), /查看原文|她见过蓝图|只在另一张卡/);
    }
    assert.equal(tracking().props.disabled, true);
    await act(async () => renderer.update(view({ ...card, locked: true })));
    assert.equal(tracking().props.disabled, true);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('independent creation excludes personal data and a failed settings save blocks sending and switching', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat'), history: { replaceState() {} } };
  let session, request;
  const updates = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    listCharacterChats: async () => ({ sessions: session ? [session] : [] }),
    getCharacterChat: async () => ({ session, turns: [] }),
    createCharacterChat: async body => {
      request = body;
      session = { id: 'creative-room', character_id: character.id, character, title: body.title, revision: 1,
        mode: 'branch', hypothesis: body.hypothesis, baseline: { history: [] },
        state: { relationship: { stage: 'stranger' }, memories: [], creative: body.creative } };
      return session;
    },
    updateCreativeSettings: async (id, revision, creative) => {
      updates.push({ id, revision, creative });
      if (updates.length === 1) throw new Error('保存失败');
      session = { ...session, revision: revision + 1, state: { ...session.state, creative } };
      return session;
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const field = id => renderer.root.findByProps({ id });
    const submit = label => act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes(label)).props.onSubmit({ preventDefault() {} }));
    await change(field('chat-source'), 'creative');
    assert.equal(button(renderer, '开始创作').props.disabled, true);
    await change(field('creative-premise'), ' 夜航 ');
    await submit('开始创作');
    assert.equal(request.hypothesis, '夜航');
    assert.deepEqual(request.creative, { mode: 'roleplay', sources: 'explicit', temperature: 0.85, settings: [] });
    for (const key of ['source_session_id', 'source_turn_id', 'shared_memory_ids']) assert.ok(!(key in request));
    await change(field('chat-message'), '继续航行');
    const temperature = () => renderer.root.findByProps({ type: 'range' });
    await change(temperature(), '1.2');
    await submit('保存创作设置');
    assert.equal(temperature().props.value, 1.2);
    assert.equal(button(renderer, '新会话').props.disabled, true);
    assert.equal(field('chat-message').props.disabled, true);
    await submit('保存创作设置');
    assert.deepEqual(updates[0], { id: session.id, revision: 1, creative: { ...request.creative, temperature: 1.2 } });
    assert.deepEqual(updates[1], updates[0]);
    assert.equal(field('chat-message').props.value, '继续航行');
    assert.equal(field('chat-message').props.disabled, false);
    await click(renderer, '新会话');
    assert.equal(field('chat-source').props.value, '');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const kind of ['story', 'discussion', 'settings']) test(`a delayed summary conflict preserves stale edits (${kind})`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', mode: 'branch', revision: 4,
    baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  let rejectSummary;
  const held = new Promise((_, reject) => { rejectSummary = reject; });
  const old = { id: 'old', input_kind: 'story', message: '描写茶馆', reply: '雨声。' };
  const next = { id: 'new', input_kind: kind === 'settings' ? 'story' : kind, message: '描述教室', reply: '书声。' };
  let current = old;
  const writes = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session: { ...session, revision: current === old ? 4 : 5 }, turns: [current],
      creative_summary: { status: 'ready', pending_turns: 1 } }),
    summarizeCreativeChat: () => held,
    reviseCharacterReply: async (...args) => writes.push(args),
    updateCreativeSettings: async (...args) => writes.push(args),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    await act(async () => { button(renderer, '整理剧情').props.onClick(); });
    const settings = kind === 'settings';
    if (!settings) await click(renderer, '编辑回复');
    const editor = () => renderer.root.findByProps(settings ? { type: 'range' } : { id: 'creative-reply' });
    await change(editor(), settings ? '1.2' : '茶香。');
    current = next;
    await act(async () => { rejectSummary(new ErrorClass(409)); });
    assert.match(text(renderer.root), /书声。/);
    assert.equal(editor().props.value, settings ? 1.2 : '茶香。');
    const save = settings ? '保存创作设置' : '保存回复';
    assert.equal(button(renderer, save).props.disabled, true);
    await act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes(save)).props.onSubmit({ preventDefault() {} }));
    assert.deepEqual(writes, []);
    await click(renderer, settings ? '放弃更改' : '取消编辑回复');
    if (settings) assert.equal(editor().props.value, 0.85);
    assert.equal(button(renderer, '刷新会话').props.disabled, false);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const settings of [true, false]) test(`summary completion keeps the ${settings ? 'settings' : 'reply'} draft for explicit retry`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', mode: 'branch', revision: 4,
    baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const turn = { id: 'old', input_kind: 'story', message: '描写茶馆', reply: '雨声。' };
  const writes = [];
  const save = async revision => { writes.push(revision); throw new ErrorClass(409); };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session: { ...session, revision: writes.length ? 5 : 4 }, turns: [turn],
      enrichment_pending: !writes.length }),
    reviseCharacterReply: (_, __, body) => save(body.revision),
    updateCreativeSettings: (_, revision) => save(revision),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    if (!settings) await click(renderer, '编辑回复');
    const editor = () => renderer.root.findByProps(settings ? { type: 'range' } : { id: 'creative-reply' });
    await change(editor(), settings ? '1.2' : '茶香。');
    const submit = () => act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes(settings ? '保存创作设置' : '保存回复')).props.onSubmit({ preventDefault() {} }));
    await submit();
    assert.deepEqual(writes, [4]);
    assert.equal(editor().props.value, settings ? 1.2 : '茶香。');
    await submit();
    assert.deepEqual(writes, [4, 5]);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('creative ending changes confirm only manual records anchored to this turn before writing', async () => {
  const previous = globalThis.window;
  const prompts = [], writes = [];
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} },
    confirm: message => { prompts.push(message); return false; } };
  const turn = { id: 'last', message: '抬头', input_kind: 'story', reply: '月亮\r\n星光\r海风', replaces_turn_id: 'before', can_restore_reply: true };
  const memory = { id: 'key', content: '共用一把铜钥匙', origin: 'user', status: 'confirmed',
    source_session_id: 'room', source_turn_id: turn.id };
  const session = { id: 'room', character_id: character.id, character, title: '海岛', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: {
      relationship: { stage: 'close', origin: 'user', source_turn_id: turn.id },
      memories: [memory, { ...memory, id: 'other', source_turn_id: 'earlier' }],
      summaries: [{ summary: '海岛月色', source_request_id: 'batch', evidence: [],
        sources: [{ turn_id: 'earlier' }, { turn_id: turn.id }] }],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session, turns: [turn] }),
    reviseCharacterReply: async (_, id, change) => writes.push(change),
    sendCharacterChat: async (_, body) => writes.push(body),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const field = id => renderer.root.findByProps({ id });
    const submit = label => act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes(label)).props.onSubmit({ preventDefault() {} }));
    assert.match(text(renderer.root), /整段剧情摘要及其中的知情线索/);
    await click(renderer, '重新生成');
    await click(renderer, '恢复上一版回复');
    assert.match(prompts[1], /当前回复将保留/);
    await click(renderer, '编辑回复');
    await change(field('creative-reply'), '月亮\n星光\n海风');
    assert.equal(button(renderer, '保存回复').props.disabled, true);
    await submit('保存回复');
    assert.equal(prompts.length, 2);
    await change(field('creative-reply'), '月亮\n星光\n海风\n');
    assert.equal(button(renderer, '保存回复').props.disabled, false);
    await change(field('creative-reply'), '月亮。');
    await submit('保存回复');
    assert.equal(field('creative-reply').props.value, '月亮。');
    await click(renderer, '取消编辑回复');
    await click(renderer, '编辑输入');
    await change(field('chat-message'), '抬头看');
    await submit('保存并继续');
    assert.equal(field('chat-message').props.value, '抬头看');
    assert.equal(prompts.length, 4);
    for (const prompt of prompts) assert.match(prompt, /手动调整的关系.*1 条记忆.*无法恢复/);
    await click(renderer, '从此处撤回');
    assert.match(prompts.pop(), /整段剧情摘要及其中的知情线索/);
    assert.deepEqual(writes, []);
    await click(renderer, '取消编辑');
    globalThis.window.confirm = message => { prompts.push(message); return true; };
    await click(renderer, '恢复上一版回复');
    assert.equal(prompts.length, 5);
    assert.equal(writes[0].restore_turn_id, 'before');
    session.state.relationship.source_turn_id = 'earlier';
    session.state.memories = session.state.memories.slice(1);
    session.state.summaries[0].sources.pop();
    await click(renderer, '刷新会话');
    assert.doesNotMatch(text(renderer.root), /整段剧情摘要及其中的知情线索/);
    // An earlier summary alone must not interrupt an ending edit.
    await change(field('memory-content'), '约在桥头');
    await change(field('relationship-summary'), '一起看过月亮');
    await click(renderer, '编辑回复');
    await change(field('creative-reply'), '满月。');
    await submit('保存回复');
    assert.equal(prompts.length, 5);
    assert.equal(writes[1].reply, '满月。');
    assert.equal(field('memory-content').props.value, '约在桥头');
    assert.equal(field('relationship-summary').props.value, '一起看过月亮');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const action of ['retract', 'correct', 'unchanged']) test(`memory correction checks its original target after ${action}`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => true };
  const memory = { id: 'meeting', content: '七点会面', status: 'confirmed', origin: 'user', source_turn_id: 'last' };
  const session = { id: 'room', character_id: character.id, character, title: '码头', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [memory],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const updated = { ...session, revision: 6, state: { ...session.state,
    memories: [action === 'correct' ? { ...memory, content: '九点会面' } : memory] } };
  const writes = [];
  let changed = false;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => {
      if (changed && action === 'retract') throw new Error('断线');
      return { session: changed ? updated : session, turns: [{ id: 'last', message: '约好时间', reply: '好的。' }],
        creative_summary: { status: 'ready', pending_turns: 1 } };
    },
    retractCharacterChat: async () => {
      changed = true;
      return { ...session, revision: 5, state: { ...session.state, memories: [] } };
    },
    summarizeCreativeChat: async () => { changed = true; return updated; },
    saveCharacterChatMemory: async (...args) => { writes.push(args); },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const editor = () => renderer.root.findByProps({ id: 'memory-content' });
    await click(renderer, '纠正');
    await change(editor(), '八点会面');
    await click(renderer, action === 'retract' ? '从此处撤回' : '整理剧情');
    assert.ok(changed);
    assert.equal(editor().props.value, '八点会面');
    assert.equal(button(renderer, '保存记忆').props.disabled, action !== 'unchanged');
    const form = renderer.root.findAllByType('form').find(node => text(node).includes('保存记忆'));
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.deepEqual(writes, action === 'unchanged' ? [['room', 6, '八点会面', 'meeting', undefined]] : []);
    if (action === 'unchanged') assert.equal(editor().props.value, '');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('memory drafts survive a cancelled target switch and reopening the same correction', async () => {
  const previous = globalThis.window;
  let accept = false;
  const prompts = [];
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} },
    confirm: message => { prompts.push(message); return accept; } };
  const memories = ['七点见', '北门见'].map((content, i) => ({ id: String(i), content, status: 'confirmed', origin: 'user' }));
  const session = { id: 'room', character_id: character.id, character, title: '码头', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories } };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session, turns: [] }),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const editor = () => renderer.root.findByProps({ id: 'memory-content' });
    const edit = i => act(async () => buttons(renderer).filter(node => text(node) === '纠正')[i].props.onClick());
    await change(editor(), '带上雨伞');
    await edit(0);
    assert.equal(editor().props.value, '带上雨伞');
    accept = true;
    await edit(0);
    assert.equal(editor().props.value, memories[0].content);
    await change(editor(), '八点见');
    await edit(0);
    assert.equal(editor().props.value, '八点见');
    assert.equal(prompts.length, 2);
    accept = false;
    await edit(1);
    assert.equal(editor().props.value, '八点见');
    assert.equal(prompts.length, 3);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('saved memory deletion hides stale story evidence during a failed refresh without losing the draft', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => true };
  const turn = { id: 'last', input_kind: 'story', message: '开门', reply: '门开了。' };
  let session = { id: 'room', character_id: character.id, character, title: '海岛', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' },
      memories: [{ id: 'key', content: '共用铜钥匙', origin: 'user', status: 'confirmed' }],
      summaries: [{ summary: '旧的约定', source_request_id: 'a', evidence: [] }],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  let failRead = false;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => {
      if (failRead) throw new Error('会话暂时不可读');
      return { session, turns: [turn] };
    },
    deleteCharacterChatMemory: async () => {
      session = { ...session, revision: 5, state: { ...session.state, memories: [], summaries: [] } };
      failRead = true;
      return session;
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const draft = () => renderer.root.findByProps({ id: 'chat-message' });
    await change(draft(), '下楼');
    assert.match(text(renderer.root), /共用铜钥匙/);
    assert.match(text(renderer.root), /旧的约定/);
    await act(async () => buttons(renderer).find(node => text(node) === '删除').props.onClick());
    assert.match(text(renderer.root), /记忆已更新/);
    assert.doesNotMatch(text(renderer.root), /共用铜钥匙|旧的约定/);
    assert.equal(button(renderer, '发送').props.disabled, true);
    failRead = false;
    await click(renderer, '刷新会话');
    assert.doesNotMatch(text(renderer.root), /共用铜钥匙|旧的约定|记忆已更新/);
    assert.equal(draft().props.value, '下楼');
    assert.equal(button(renderer, '发送').props.disabled, false);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('creative revisions preserve the next draft, retry safely and follow the current input kind', async t => {
  t.mock.timers.enable({ apis: ['setTimeout', 'Date'] });
  const previous = globalThis.window;
  const originalEvents = globalThis.EventSource;
  globalThis.EventSource = class extends EventTarget { close() {} };
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} }, confirm: () => true };
  let session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  let turn = { id: 'old', message: '描写茶馆', input_kind: 'author', reply: '雨声。',
    replaces_turn_id: 'different-input', can_restore_reply: false };
  const updates = [], sent = [];
  let generation;
  let failRead = false;
  const replace = (id, reply, request_id) => {
    session = { ...session, revision: session.revision + 1 };
    turn = { ...turn, id, reply, request_id, replaces_turn_id: turn.id, can_restore_reply: true };
    return turn;
  };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => {
      if (failRead) throw new Error('会话暂时不可读');
      return { session, turns: [turn], generation };
    },
    reviseCharacterReply: async (id, turnId, body) => {
      updates.push({ id, turnId, body });
      if (updates.length === 1) {
        replace('manual', body.reply, body.request_id);
        throw new Error('回执丢失');
      }
      return body.restore_turn_id ? replace('restored', '雨声。', body.request_id) : turn;
    },
    sendCharacterChat: async (_, body) => {
      sent.push(body);
      return replace('generated', '风铃轻响。', body.request_id);
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default), chatRefs(() => renderer)); });
    const field = id => renderer.root.findByProps({ id });
    const save = () => act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes('保存回复')).props.onSubmit({ preventDefault() {} }));
    assert.equal(field('creative-input-kind').findByProps({ value: 'source' }).props.disabled, true);
    assert.doesNotMatch(text(renderer.root), /恢复上一版回复/);
    await change(field('creative-input-kind'), 'discussion');
    await change(field('chat-message'), turn.message);
    globalThis.window.confirm = () => false;
    await click(renderer, '编辑输入');
    assert.equal(field('creative-input-kind').props.value, 'discussion');
    assert.equal(field('creative-input-kind').props.disabled, false);
    globalThis.window.confirm = () => true;
    await click(renderer, '编辑回复');
    await change(field('creative-reply'), '茶香。');
    await save();
    assert.equal(field('creative-reply').props.value, '茶香。');
    failRead = true;
    await save();
    assert.match(text(renderer.root), /回复已保存/);
    assert.doesNotMatch(text(renderer.root), /雨声。|编辑回复|重新生成/);
    failRead = false;
    await click(renderer, '刷新会话');
    assert.match(text(renderer.root), /茶香。/);
    assert.equal(field('chat-message').props.value, '描写茶馆');
    assert.equal(field('creative-input-kind').props.value, 'discussion');
    assert.deepEqual(updates[1], updates[0]);
    assert.ok(updates[0].body.request_id);
    assert.equal(updates[0].turnId, 'old');
    await click(renderer, '恢复上一版回复');
    assert.equal(updates[2].body.restore_turn_id, 'old');
    assert.equal(updates[2].turnId, 'manual');
    failRead = true;
    await click(renderer, '重新生成');
    assert.equal(sent[0].replace_turn_id, 'restored');
    assert.equal(sent[0].input_kind, 'author');
    await act(async () => t.mock.timers.tick(61_000));
    await act(async () => t.mock.timers.tick(3000));
    assert.doesNotMatch(text(renderer.root), /雨声。|编辑回复|重新生成/);
    assert.equal(button(renderer, '发送').props.disabled, true);
    failRead = false;
    await click(renderer, '刷新会话');
    assert.match(text(renderer.root), /风铃轻响。/);
    assert.equal(button(renderer, '发送').props.disabled, false);
    assert.equal(sent.length, 1);
    assert.equal(field('chat-message').props.value, '描写茶馆');
    assert.equal(field('creative-input-kind').props.value, 'discussion');
    // Same text and input kind, but recovering the failed regeneration would replace the ending.
    generation = { status: 'failed', request_id: 'redo', body: {
      request_id: 'redo', revision: session.revision, input_kind: 'author', message: turn.message, replace_turn_id: turn.id } };
    await click(renderer, '刷新会话');
    await change(field('creative-input-kind'), 'author');
    let warning;
    globalThis.window.confirm = message => { warning = message; return false; };
    await click(renderer, '恢复到输入框');
    assert.match(warning, /替换/);
    assert.equal(field('creative-input-kind').props.disabled, false);
    assert.equal(field('chat-message').props.value, turn.message);
    globalThis.window.confirm = () => true;
    await click(renderer, '恢复到输入框');
    assert.equal(button(renderer, '保存并继续').props.disabled, false);
    await click(renderer, '取消编辑');
    turn = { id: 'note', input_kind: 'discussion', message: '开场\r\n节奏如何？', reply: '可以慢一点。' };
    generation = { status: 'failed', request_id: 'retry', body: {
      request_id: 'retry', revision: session.revision, input_kind: 'source', message: '原作中有茶馆吗？' } };
    await click(renderer, '刷新会话');
    assert.doesNotMatch(text(renderer.root), /编辑回复|重新生成|恢复上一版回复/);
    await click(renderer, '编辑输入');
    assert.equal(field('creative-input-kind').props.value, 'discussion');
    assert.equal(button(renderer, '保存并继续').props.disabled, true);
    await change(field('chat-message'), '开场\n节奏如何？ ');
    assert.equal(button(renderer, '保存并继续').props.disabled, true);
    await change(field('chat-message'), '换视角如何？');
    assert.equal(button(renderer, '保存并继续').props.disabled, false);
    await click(renderer, '恢复到输入框');
    assert.equal(field('creative-input-kind').props.value, 'source');
    assert.equal(buttons(renderer).find(node => text(node) === '发送').props.disabled, true);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.EventSource = originalEvents;
    globalThis.window = previous;
  }
});

test('creative downloads only include saved prose and reject stale revisions', async t => {
  const session = { id: 'room', title: '归途', revision: 2, state: { creative: {} },
    baseline: { history: [{ message: '旧对话', reply: '旧回复' }] } };
  const turns = [
    { input_kind: 'story', message: '出发', reply: '开船', evidence: { quote: '资料' } },
    { input_kind: 'author', message: '作者指令', reply: '靠岸' },
    { input_kind: 'discussion', message: '讨论', reply: '未发生' },
    { input_kind: 'source', message: '查询', reply: '原作' },
  ];
  let snapshot = { session, turns };
  const load = loader({ getCharacterChat: async () => snapshot });
  const { CreativeExport } = load('src/components/chat/CreativeExport.tsx');
  const files = [];
  const previous = globalThis.document;
  globalThis.document = { createElement: () => ({ click() {} }) };
  t.mock.method(URL, 'createObjectURL', file => { files.push(file); return 'blob:local'; });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(CreativeExport, { session })); });
    await click(renderer, '下载 TXT');
    assert.equal(await files[0].text(), '归途\n\n出发\n\n开船\n\n靠岸');
    await act(async () => renderer.root.findByType('input').props.onChange({ target: { checked: true } }));
    await click(renderer, '下载 JSON');
    assert.deepEqual(JSON.parse(await files[1].text()), {
      title: '归途', paragraphs: ['旧对话', '旧回复', '出发', '开船', '靠岸'],
    });
    const updated = { ...session, revision: session.revision + 1 };
    snapshot = { session: updated, turns: turns.slice(0, 1) };
    await click(renderer, '下载 TXT');
    assert.equal(files.length, 2);
    assert.match(text(renderer.root), /会话已变化/);

    // The page can receive a retraction while an earlier download response is in flight.
    let finish;
    snapshot = new Promise(resolve => { finish = resolve; });
    await act(async () => { void button(renderer, '下载 JSON').props.onClick(); });
    await act(async () => renderer.update(React.createElement(CreativeExport, { session: updated })));
    await act(async () => finish({ session, turns }));
    assert.equal(files.length, 2);
    assert.match(text(renderer.root), /会话已变化/);
    assert.equal(renderer.root.findByType('input').props.checked, true);
    snapshot = { session: updated, turns: turns.slice(0, 1) };
    await click(renderer, '下载 JSON');
    assert.deepEqual(JSON.parse(await files[2].text()).paragraphs, ['旧对话', '旧回复', '出发', '开船']);
  } finally {
    globalThis.document = previous;
    if (renderer) await unmount(renderer);
  }
});

test('creative summary retries preserve the composer and verified cast clues until the next snapshot', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [
        { id: 'a', kind: 'character', title: '青竹', content: '司书', enabled: true, locked: false, track_knowledge: true },
      ] } } };
  const clue = { setting_id: 'a', turn_id: 'turn', role: 'user', method: '目睹', quote: '青竹看见下雨了。' };
  const requests = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({
      session: requests.length ? { ...session, revision: 6 } : { ...session, state: { ...session.state, cast_knowledge: [clue] } },
      turns: [{ id: 'turn', message: clue.quote, reply: '我有伞。' }],
      creative_summary: { status: 'ready', pending_turns: requests.length ? 0 : 6 },
      enrichment_retryable: requests.length === 0,
    }),
    summarizeCreativeChat: async (id, revision) => {
      requests.push([id, revision]);
      return { ...session, revision: 5, state: { ...session.state, summary_processing: 'pending' } };
    },
    retryChatEnrichment: assert.fail,
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    await change(input(), '一起走吧。');
    assert.match(text(renderer.root), /至少 6 轮待整理/);
    const clues = () => renderer.root.findAllByType('blockquote').map(text);
    assert.deepEqual(clues(), [clue.quote]);
    assert.doesNotMatch(text(renderer.root), /重试后台整理|继续聊天前重试/);
    await click(renderer, '重试剧情整理');
    assert.match(text(renderer.root), /正在整理剧情/);
    assert.deepEqual(clues(), [clue.quote]);
    assert.equal(button(renderer, '整理剧情').props.disabled, true);
    assert.equal(renderer.root.findAllByType('fieldset').find(node => text(node).includes('重新生成')).props.disabled, false);
    assert.equal(button(renderer, '新会话').props.disabled, false);
    assert.equal(buttons(renderer).find(node => text(node) === '发送').props.disabled, false);
    await act(async () => t.mock.timers.tick(500));
    assert.match(text(renderer.root), /0 轮待整理/);
    assert.deepEqual(clues(), []);
    assert.equal(input().props.value, '一起走吧。');
    assert.deepEqual(requests, [['room', 4]]);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('chat navigation confirms only the drafts it would discard, once per action', async () => {
  const previous = globalThis.window;
  const prompts = [], opened = [];
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'),
    history: { replaceState() {} }, confirm: message => { prompts.push(message); return false; } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 1,
    mode: 'branch', source_session_id: 'parent', baseline: { history: [
      { id: 'inherited', character_revision: 1, message: '要下雨吗？', reply: '说不准。' },
    ] },
    state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const parent = { ...session, id: 'parent', title: '渡口', source_session_id: undefined };
  const load = loader({
    getCharacterProactiveInbox: async () => ({ messages: [session, parent].map(item => ({
      session_id: item.id, character_id: item.character_id, content: '提醒', title: item.title, sent_at: 100,
    })) }),
    listCharacterLibrary: async () => ({ characters: [character] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    listCharacterChats: async () => ({ sessions: [session, parent] }),
    getCharacterChat: async id => {
      opened.push(id);
      return { session: id === session.id ? session : parent,
        turns: ['first', 'second'].map(id => ({ id, message: '下雨了', reply: '带上伞。' })) };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const field = id => renderer.root.findByProps({ id });
    const fork = index => act(async () => buttons(renderer).filter(b => text(b).includes('创建分支'))[index].props.onClick());
    await change(field('creative-input-kind'), 'author');
    await change(field('chat-message'), '换个视角');
    await change(field('relationship-summary'), '在渡口相识');
    await change(field('memory-content'), '雨伞在船上');
    await fork(1);
    assert.doesNotMatch(text(renderer.root), /普通假想分支/);
    await fork(0);
    assert.match(text(renderer.root), /普通假想分支.*人物卡和知情线索/);
    await change(field('branch-title'), '雨夜');
    await fork(0);
    await click(renderer, '刷新会话');
    assert.equal(prompts.length, 0);
    await fork(1);
    assert.equal(prompts.length, 1);
    assert.doesNotMatch(prompts[0], /消息草稿|关系草稿|记忆草稿/);
    await change(field('chat-hypothesis'), '假如没有下雨');
    await click(renderer, '渡口');
    await click(renderer, '返回来源会话');
    await change(field('chat-character'), 'other');
    assert.equal(prompts.length, 4);
    for (const prompt of prompts.slice(1)) assert.match(prompt, /分支.*消息草稿|消息草稿.*分支/);
    await act(async () => renderer.root.findAllByType('form').find(node => text(node).includes('保存并进入分支'))
      .props.onSubmit({ preventDefault() {} }));
    assert.equal(prompts.length, 5);
    assert.match(prompts[4], /消息草稿/);
    assert.doesNotMatch(prompts[4], /分支/);
    for (const prompt of prompts.slice(1)) {
      assert.match(prompt, /关系草稿/);
      assert.match(prompt, /记忆草稿/);
      assert.doesNotMatch(prompt, /雨伞在船上|在渡口相识/);
    }
    assert.deepEqual(opened, ['room', 'room']);
    const inbox = renderer.root.findByProps({ 'aria-label': '主动消息收件箱' }).findAllByType('a');
    const follow = async (link, ctrlKey = false) => {
      let prevented = false;
      await act(async () => link.props.onClick({ button: 0, ctrlKey, preventDefault() { prevented = true; } }));
      return prevented;
    };
    assert.equal(await follow(inbox[1], true), false);
    assert.equal(await follow(inbox[0]), true);
    assert.equal(prompts.length, 5);
    assert.equal(await follow(inbox[1]), true);
    assert.equal(prompts.length, 6);
    assert.match(prompts[5], /关系草稿/);
    assert.equal(field('relationship-summary').props.value, '在渡口相识');
    assert.equal(field('memory-content').props.value, '雨伞在船上');
    assert.equal(field('branch-title').props.value, '雨夜');
    assert.equal(field('chat-hypothesis').props.value, '假如没有下雨');
    assert.equal(field('chat-message').props.value, '换个视角');
    assert.equal(field('creative-input-kind').props.value, 'author');
    globalThis.window.confirm = () => true;
    await click(renderer, '渡口');
    assert.equal(opened.at(-1), 'parent');
    assert.equal(field('chat-message').props.value, '');
    assert.equal(field('relationship-summary').props.value, '');
    assert.equal(field('memory-content').props.value, '');
    assert.equal(renderer.root.findAllByProps({ id: 'branch-title' }).length, 0);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('lost creation receipts reuse the request until a new chat or branch is started', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat'), history: { replaceState() {} } };
  const session = { id: 'old', character_id: character.id, character, title: '茶馆', revision: 1,
    mode: 'branch', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [],
      creative: { mode: 'story', sources: 'explicit', temperature: 0.85, settings: [] } } };
  let rejectSummary;
  const held = new Promise((_, reject) => { rejectSummary = reject; });
  const requests = [];
  let revision = 1;
  let conflict = false;
  let turnId = 'turn';
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    getCharacterChat: async () => ({ session: { ...session, revision },
      turns: [{ id: turnId, message: '你好', reply: '好久不见' }],
      creative_summary: { status: 'ready', pending_turns: 1 } }),
    updateCreativeSettings: async (_, current, creative) => {
      assert.equal(current, revision);
      session.state.creative = creative;
      return { ...session, revision: ++revision };
    },
    summarizeCreativeChat: () => held,
    createCharacterChat: async body => {
      requests.push(body);
      if (conflict) throw new ErrorClass(409);
      throw new Error('回执丢失');
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const submit = label => act(async () => {
      const form = renderer.root.findAllByType('form').find(node => text(node).includes(label));
      form.props.onSubmit({ preventDefault() {} });
    });
    await submit('开始聊天');
    await submit('开始聊天');
    assert.ok(requests[0].request_id);
    assert.deepEqual(requests[1], requests[0]);
    await click(renderer, '新会话');
    await submit('开始聊天');
    assert.notEqual(requests[2].request_id, requests[0].request_id);

    await click(renderer, '茶馆');
    await act(async () => { button(renderer, '整理剧情').props.onClick(); });
    const startBranch = async () => {
      await click(renderer, '创建分支');
      await change(renderer.root.findByProps({ id: 'chat-hypothesis' }), '假如没有下雨');
    };
    await startBranch();
    await submit('保存并进入分支');
    await click(renderer, '创建分支');
    assert.equal(renderer.root.findByProps({ id: 'chat-hypothesis' }).props.value, '假如没有下雨');
    revision++;
    await act(async () => { rejectSummary(new ErrorClass(409)); });
    await click(renderer, '刷新会话');
    assert.equal(renderer.root.findByProps({ id: 'chat-hypothesis' }).props.value, '假如没有下雨');
    conflict = true;
    await submit('保存并进入分支');
    assert.equal(requests[3].source_revision, 1);
    assert.equal(requests[3].source_turn_id, 'turn');
    assert.ok(requests[3].request_id);
    assert.deepEqual(requests[4], requests[3]);
    conflict = false;
    await submit('保存并进入分支');
    assert.equal(requests[5].source_revision, 2);
    assert.notEqual(requests[5].request_id, requests[4].request_id);
    await click(renderer, '取消');
    await startBranch();
    await submit('保存并进入分支');
    assert.notEqual(requests[6].request_id, requests[5].request_id);
    await change(renderer.root.findByProps({ type: 'range' }), '1.2');
    await submit('保存创作设置');
    assert.equal(renderer.root.findByProps({ id: 'chat-hypothesis' }).props.value, '假如没有下雨');
    await submit('保存并进入分支');
    assert.deepEqual(requests[7], requests[6]);
    await change(renderer.root.findByProps({ id: 'branch-title' }), '雨夜');
    turnId = 'replacement';
    await click(renderer, '刷新会话');
    assert.match(text(renderer.root), /分支起点已撤回或被替换/);
    assert.equal(renderer.root.findByProps({ id: 'branch-title' }).props.value, '雨夜');
    assert.equal(renderer.root.findByProps({ id: 'chat-hypothesis' }).props.value, '假如没有下雨');
    assert.equal(button(renderer, '保存并进入分支').props.disabled, true);
    await submit('保存并进入分支');
    assert.equal(requests.length, 8);
    globalThis.window.confirm = () => false;
    await click(renderer, '创建分支');
    assert.equal(renderer.root.findByProps({ id: 'branch-title' }).props.value, '雨夜');
    globalThis.window.confirm = () => true;
    await click(renderer, '创建分支');
    assert.equal(renderer.root.findByProps({ id: 'chat-hypothesis' }).props.value, '');
    assert.doesNotMatch(text(renderer.root), /分支起点已撤回或被替换/);
    turnId = 'another';
    await click(renderer, '刷新会话');
    assert.equal(renderer.root.findAllByProps({ id: 'chat-hypothesis' }).length, 0);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('retry after creation only reads the saved session even if details and list fail in turn', async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat'), history: { replaceState() {} } };
  const session = { id: 'saved', character_id: character.id, character, title: '茶馆', revision: 1,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [] } };
  let creates = 0, lists = 0;
  const reads = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    createCharacterChat: async () => { creates++; return session; },
    listCharacterChats: async () => {
      if (++lists === 2) throw new Error('列表断线');
      return { sessions: creates ? [session] : [] };
    },
    getCharacterChat: async id => {
      if (reads.push(id) === 1) throw new Error('详情断线');
      return { session, turns: [] };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    await act(async () => renderer.root.findByType('form').props.onSubmit({ preventDefault() {} }));
    assert.match(text(renderer.root), /会话已创建.*详情断线/);
    assert.doesNotMatch(text(renderer.root), /开始聊天/);
    await click(renderer, '重新打开会话');
    assert.match(text(renderer.root), /会话已创建.*列表断线/);
    assert.ok(renderer.root.findByProps({ id: 'chat-message' }));
    await click(renderer, '刷新会话');
    assert.match(text(renderer.root.findByProps({ 'aria-label': '会话列表' })), /茶馆/);
    assert.deepEqual(reads, ['saved', 'saved', 'saved']);
    assert.equal(creates, 1);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const target of ['keep', 'remove']) test(`deleting a chat only clears its own continuation draft (source: ${target})`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=remove'), history: { replaceState() {} } };
  const source = { id: 'keep', title: '旧旅途', revision: 3, character_id: character.id, mode: 'initial' };
  const remove = { ...source, id: 'remove', title: '待删会话' };
  let deleted = false, submitted;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: deleted ? [] : [remove, source] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session: { ...remove, character, baseline: { history: [] },
      state: { relationship: { stage: 'stranger' }, memories: [] } }, turns: [] }),
    getContinuationPreview: async id => ({
      source_session_id: id, source_revision: 3, character_revision: 2, previous_character_revision: 1,
      changes: {}, relationship: { stage: 'familiar', summary: '旧摘要' }, memories: [],
    }),
    previewCharacterChatDeletion: async () => ({ selected: [remove], related: [] }),
    deleteCharacterChats: async () => { deleted = true; return { deleted_session_ids: [remove.id] }; },
    createCharacterChat: async body => { submitted = body; throw new Error('断线'); },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = id => renderer.root.findByProps({ id });
    const check = async (label, checked = true) => {
      const item = renderer.root.findAllByType('label').find(node => text(node).includes(label));
      await act(async () => item.findByType('input').props.onChange({ target: { checked } }));
    };
    await click(renderer, '新会话');
    await change(input('chat-source'), target);
    await check('修订后带入');
    await change(input('revised-relationship-summary'), '只保留钥匙');
    await check('带入原始对话文字', false);
    await check('确认使用所展示的新设定');
    await check('待删会话');
    await click(renderer, '预览删除范围');
    await click(renderer, '永久删除 1 个会话');
    assert.ok(deleted);
    if (target === remove.id) {
      assert.equal(input('chat-source').props.value, '');
      assert.doesNotMatch(text(renderer.root), /旧摘要|修订后带入/);
      return;
    }
    assert.equal(input('chat-source').props.value, source.id);
    assert.match(text(input('chat-source')), /延续「旧旅途」/);
    assert.equal(input('revised-relationship-summary').props.value, '只保留钥匙');
    await act(async () => renderer.root.findByType('form').props.onSubmit({ preventDefault() {} }));
    assert.equal(submitted.source_session_id, source.id);
    assert.equal(submitted.revised_relationship_summary, '只保留钥匙');
    assert.equal(submitted.inherit_history, false);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('continuation protects revised relationship text across navigation and preview changes', async () => {
  const previous = globalThis.window;
  const prompts = [], submissions = [];
  let discard = false, revision = 3, renderer;
  globalThis.window = { location: new URL('http://test/chat?character=copy'), history: { replaceState() {} },
    confirm(message) { prompts.push(message); return discard; } };
  const source = { id: 'old', title: '旧旅途', revision, character_id: character.id, mode: 'initial' };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [source] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getContinuationPreview: async id => ({
      source_session_id: id, source_revision: revision, character_revision: 2, previous_character_revision: 1,
      changes: {}, relationship: { stage: 'familiar', summary: '原摘要' + revision }, memories: [],
    }),
    createCharacterChat: async body => { submissions.push(body); throw new Error('断线'); },
  });
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = id => renderer.root.findByProps({ id });
    const revised = () => input('revised-relationship-summary');
    const check = async label => {
      const item = renderer.root.findAllByType('label').find(node => text(node).includes(label));
      await act(async () => item.findByType('input').props.onChange({ target: { checked: true } }));
    };
    const submit = () => act(async () => renderer.root.findByType('form').props.onSubmit({ preventDefault() {} }));
    await change(input('chat-source'), source.id);
    await check('修订后带入');
    await change(revised(), '只保留钥匙');
    await click(renderer, '刷新继承预览');
    assert.equal(revised().props.value, '只保留钥匙');
    assert.equal(prompts.length, 0);
    await change(input('chat-source'), '');
    assert.equal(input('chat-source').props.value, source.id);
    await click(renderer, source.title);
    assert.equal(prompts.length, 2);
    assert.equal(revised().props.value, '只保留钥匙');

    await check('保留完整关系');
    await check('确认使用所展示的新设定');
    assert.equal(prompts.length, 2);
    await submit();
    assert.equal(prompts.length, 3);
    assert.equal(submissions.length, 0);
    await check('修订后带入');
    assert.equal(revised().props.value, '只保留钥匙');

    revision++;
    await click(renderer, '刷新继承预览');
    assert.equal(prompts.length, 4);
    for (const message of prompts) assert.doesNotMatch(message, /只保留钥匙/);
    assert.equal(revised().props.value, '只保留钥匙');
    assert.match(text(renderer.root), /原摘要3/);
    await check('确认使用所展示的新设定');
    assert.equal(button(renderer, '开始聊天').props.disabled, true);
    await submit();
    assert.equal(submissions.length, 0);

    discard = true;
    await click(renderer, '刷新继承预览');
    assert.equal(prompts.length, 5);
    assert.equal(revised().props.value, '原摘要4');
    await check('确认使用所展示的新设定');
    await submit();
    assert.equal(submissions[0].source_revision, revision);
    assert.equal(submissions[0].revised_relationship_summary, '原摘要4');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('continuation binds a new source edition only after user selection', async () => {
  const originalWindow = globalThis.window;
  globalThis.window = { location: new URL('https://chat.example.invalid/chat'), history: { replaceState() {} } };
  const source = { id: 'old', character_id: character.id, title: '旧会话', revision: 3, mode: 'initial' };
  const result = {
    id: 'new-session', character, baseline: { history: [] },
    state: { relationship: { stage: 'stranger' }, memories: [] },
  };
  const submissions = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [source] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getContinuationPreview: async () => ({
      source_session_id: source.id, source_revision: source.revision, character_revision: 1, previous_character_revision: 1,
      source_corpus_id: 'old-source', latest_source_corpus: { id: 'new-source', index_status: 'completed', created_at: '2026-11-19' },
      changes: {}, relationship: { stage: 'stranger' }, memories: [],
    }),
    createCharacterChat: async body => {
      submissions.push(body);
      if (submissions.length <= 2) throw new Error('模拟刷新前的失败');
      return result;
    },
    getCharacterChat: async id => ({ session: { ...result, ...source, id }, turns: [] }),
    getCharacterProactive: async () => ({
      available: true, policy: { revision: 0, enabled: false, cadence_hours: 48, timezone: 'UTC', quiet_start: 1320, quiet_end: 480 },
      jobs: [],
    }),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    await change(renderer.root.findByProps({ id: 'chat-source' }), source.id);
    const submit = () => act(async () => renderer.root.findByType('form').props.onSubmit({ preventDefault() {} }));
    await submit();
    assert.equal(submissions[0].source_session_id, 'old');
    assert.equal(submissions[0].source_corpus_id, undefined);
    await submit();
    assert.deepEqual(submissions[1], submissions[0]);
    const option = renderer.root.findAllByType('label').find(node => text(node).includes('在新会话中使用最新资料版本'));
    assert.ok(option);
    assert.equal(option.findByType('input').props.checked, false);
    await act(async () => option.findByType('input').props.onChange({ target: { checked: true } }));
    await submit();
    assert.equal(submissions[2].source_corpus_id, 'new-source');
    assert.ok(submissions[0].request_id);
    assert.notEqual(submissions[2].request_id, submissions[0].request_id);

    // Reopening the same source must read its new revision and discard the prior form.
    source.revision++;
    const list = renderer.root.findByProps({ 'aria-label': '会话列表' });
    await act(async () => list.findByType('button').props.onClick());
    await click(renderer, '延续此会话');
    await submit();
    assert.equal(submissions[3].source_revision, source.revision);
    assert.equal(submissions[3].source_corpus_id, undefined);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = originalWindow;
  }
});

test('idle outreach refresh recovers from an outage and dismisses only a missing session', async t => {
  t.mock.timers.enable({ apis: ['setInterval'] });
  const missing = [];
  let status = 503;
  const { ProactivePanel } = loader({
    getCharacterProactive: async () => {
      if (status !== 200) throw new ErrorClass(status);
      return { available: true, policy: { revision: 0, enabled: false, quiet_start: null, quiet_end: null }, jobs: [] };
    },
  })('src/components/chat/ProactivePanel.tsx');
  let renderer;
  try {
    await act(async () => {
      renderer = create(React.createElement(ProactivePanel, { sessionId: 'idle', onMissing: id => missing.push(id) }));
    });
    assert.equal(text(renderer.root.findByProps({ role: 'alert' })), 'HTTP 503');
    status = 200;
    await act(async () => t.mock.timers.tick(30000));
    assert.equal(renderer.root.findAllByProps({ role: 'alert' }).length, 0);
    assert.deepEqual(missing, []);
    status = 404;
    await act(async () => t.mock.timers.tick(30000));
    assert.deepEqual(missing, ['idle']);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

test('viewing a delivered character message does not request notification permission', async () => {
  const policy = { revision: 2, enabled: false, cadence_hours: 48, timezone: 'UTC', quiet_start: 1320, quiet_end: 480 };
  const load = loader({
    getCharacterProactive: async id => {
      assert.equal(id, 'session-id');
      return { available: true, policy, jobs: [{
        id: 'message', status: 'sent', content: '如果愿意，继续上次的话题。', sent_at: 100, due_at: 99,
      }] };
    },
  });
  let renderer;
  const original = globalThis.Notification;
  globalThis.Notification = { requestPermission: () => assert.fail('Opening a chat must not ask for browser permissions') };
  try {
    const { ProactivePanel } = load('src/components/chat/ProactivePanel.tsx');
    await act(async () => { renderer = create(React.createElement(ProactivePanel, { sessionId: 'session-id' })); });
    assert.ok(renderer.root.findAllByType('p').some(node => text(node) === '如果愿意，继续上次的话题。'));
    assert.equal(renderer.root.findAllByType('form').length, 1);
  } finally {
    if (renderer) await unmount(renderer);
    if (original === undefined) delete globalThis.Notification;
    else globalThis.Notification = original;
  }
});

for (const scenario of ['normal', 'lost responses', 'configuration failure', 'revoked permission request', 'stale policy']) test(`push control enables and disables this device with ${scenario}`, async () => {
  const lost = scenario === 'lost responses';
  let unavailable = false;
  const saved = new Map();
  const originals = Object.getOwnPropertyDescriptors(globalThis);
  const requests = [];
  let focus;
  let subscription = null;
  const device = {
    endpoint: 'https://fcm.googleapis.com/test-device',
    options: { applicationServerKey: Uint8Array.of(1).buffer },
    toJSON() { return { endpoint: this.endpoint, keys: { p256dh: 'public', auth: 'auth' } }; },
  };
  const id = createHash('sha256').update('session\0' + device.endpoint).digest('hex');
  const otherDevice = createHash('sha256').update('session\0other-device').digest('hex');
  const registered = [otherDevice];
  const registration = { pushManager: {
    getSubscription: async () => subscription,
    subscribe: async () => { subscription = device; return subscription; },
  } };
  const setGlobal = (name, value) => Object.defineProperty(globalThis, name, { configurable: true, value });
  setGlobal('window', { isSecureContext: true, PushManager: class {}, Notification: {},
    addEventListener: (_, callback) => { focus = callback; }, removeEventListener: () => { focus = undefined; } });
  setGlobal('localStorage', { getItem: key => saved.get(key), setItem: (key, value) => saved.set(key, value),
    removeItem: key => saved.delete(key) });
  setGlobal('Notification', { permission: 'default', requestPermission: async () => {
    requests.push('permission'); Notification.permission = 'granted'; return 'granted';
  } });
  setGlobal('navigator', { serviceWorker: {
    register: async route => { assert.equal(route, '/character-push-worker.js'); },
    getRegistration: async () => registration,
    ready: Promise.resolve(registration),
  } });
  const load = loader({
    getCharacterBrowserPush: async () => {
      if (unavailable) throw new ErrorClass(503);
      return { public_key: 'AQ', subscription_ids: [...registered] };
    },
    registerCharacterBrowserPush: async (session, body) => {
      requests.push(session);
      assert.equal(body.policy_revision, 1);
      if (scenario === 'stale policy') throw new ErrorClass(409);
      registered.push(id);
      if (lost) throw new TypeError('offline');
      return { id };
    },
    removeCharacterBrowserPush: async (session, id) => {
      requests.push([session, id]);
      registered.splice(registered.indexOf(id), 1);
      if (lost) throw new TypeError('offline');
    },
  });
  let renderer;
  try {
    const { BrowserPushControl } = load('src/components/chat/BrowserPushControl.tsx');
    const waitForControl = async () => {
      // Native Web Crypto can finish after act flushes the initial effects.
      const deadline = Date.now() + 2000;
      while (buttons(renderer)[0].props.disabled && Date.now() < deadline) {
        await act(async () => new Promise(resolve => setTimeout(resolve, 5)));
      }
    };
    const mount = async sessionId => {
      await act(async () => { renderer = create(React.createElement(BrowserPushControl, { sessionId, policyRevision: 1 })); });
      await waitForControl();
    };
    await mount('session');
    assert.deepEqual(requests, []);
    if (scenario === 'revoked permission request') {
      let grant;
      Notification.requestPermission = () => new Promise(resolve => { grant = resolve; });
      await click(renderer, '为此会话开启浏览器提醒');
      for (const policyRevision of [undefined, 3]) {
        await act(async () => renderer.update(React.createElement(BrowserPushControl, { sessionId: 'session', policyRevision })));
      }
      await act(async () => grant('granted'));
      assert.match(text(renderer.root), /主动联系设置已变化/);
      assert.deepEqual(requests, []);
      assert.equal(subscription, null);
      return;
    }
    await click(renderer, '为此会话开启浏览器提醒');
    await waitForControl();
    if (scenario === 'stale policy') {
      assert.match(text(renderer.root), /主动联系设置已变化/);
      assert.equal(saved.size, 0);
      return;
    }
    assert.equal(button(renderer, '关闭此浏览器提醒').props.disabled, false);
    assert.deepEqual(requests, ['permission', 'session']);
    // Losing the local receipt must not hide an active registration, or select another device.
    saved.clear();
    await unmount(renderer);
    await mount('other-session');
    assert.equal(button(renderer, '为此会话开启浏览器提醒').props.disabled, false);
    await unmount(renderer);
    await mount('session');
    assert.equal(button(renderer, '关闭此浏览器提醒').props.disabled, false);
    assert.deepEqual(requests, ['permission', 'session']);
    await act(async () => focus());
    assert.equal(renderer.root.findAllByProps({ role: 'status' }).length, 0);
    subscription = { ...device, endpoint: 'https://fcm.googleapis.com/rotated-device' };
    await unmount(renderer);
    saved.set('character-browser-push:session', id);
    await mount('session');
    assert.equal(button(renderer, '关闭此浏览器提醒').props.disabled, false);
    await act(async () => focus());
    assert.match(text(renderer.root.findByProps({ role: 'status' })), /权限或订阅已失效/);
    subscription = device;
    await act(async () => focus());
    assert.equal(renderer.root.findAllByProps({ role: 'status' }).length, 0);
    Notification.permission = 'denied';
    await act(async () => focus());
    assert.match(text(renderer.root.findByProps({ role: 'status' })), /权限或订阅已失效/);
    if (scenario === 'configuration failure') {
      await unmount(renderer);
      unavailable = true;
      await mount('session');
      assert.match(text(renderer.root.findByProps({ role: 'alert' })), /按本机记录关闭/);
    }
    await click(renderer, '关闭此浏览器提醒');
    assert.equal(button(renderer, '为此会话开启浏览器提醒').props.disabled, unavailable);
    assert.deepEqual(registered, [otherDevice]);
    assert.deepEqual(requests, ['permission', 'session', ['session', id]]);
    assert.equal(saved.size, 0);
  } finally {
    if (renderer) await unmount(renderer);
    for (const name of ['window', 'navigator', 'Notification', 'localStorage']) {
      if (originals[name]) Object.defineProperty(globalThis, name, originals[name]);
      else delete globalThis[name];
    }
  }
});

test('an unavailable chat link never starts a conversation with a substitute character', async () => {
  const originalWindow = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=missing&session=private'), history: { replaceState() {} } };
  const requested = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    getLibraryCharacter: async () => { throw new ErrorClass(404); },
    listCharacterChats: async id => { requested.push(id); return { sessions: [] }; },
    listSharedChatMemories: async () => ({ memories: [] }),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const selector = renderer.root.findByProps({ id: 'chat-character' });
    assert.equal(selector.props.value, '');
    assert.equal(button(renderer, '开始聊天').props.disabled, true);
    assert.deepEqual(requested, []);
    await change(selector, character.id);
    assert.deepEqual(requested, [character.id]);
    assert.equal(button(renderer, '开始聊天').props.disabled, false);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = originalWindow;
  }
});

test('index recovery targets only the bound edition and never retries on a status refresh', async () => {
  const session = { character_id: 'role', character_revision: 1, source_corpus_id: 'bound' };
  const retries = [];
  const pages = [];
  let status = 'failed';
  const load = loader({
    listCharacterSources: async (id, revision, offset) => {
      pages.push([id, revision, offset]);
      return { corpora: offset === 0 ? Array(50).fill({ id: 'other', index_status: 'failed' })
        : [{ id: 'bound', index_status: status, index_attempt: 3 }] };
    },
    retryCharacterSources: async (...args) => {
      retries.push(args);
      return { index_status: 'pending' };
    },
  });
  const { CharacterSourceRetry } = load('src/components/chat/CharacterSourceRetry.tsx');
  let renderer;
  await act(async () => { renderer = create(React.createElement(CharacterSourceRetry, {
    session, failed: true, run: action => action(),
  })); });
  try {
    assert.deepEqual(pages, []);
    await click(renderer, '重试本会话资料索引');
    assert.deepEqual(pages, [['role', 1, 0], ['role', 1, 50]]);
    await click(renderer, '刷新索引状态');
    status = 'completed';
    await click(renderer, '重试本会话资料索引');
    assert.deepEqual(retries, [['role', 'bound', 3]]);
    assert.match(text(renderer.toJSON()), /索引已就绪/);
  } finally { await unmount(renderer); }
});

test('inbox on a different character opens the linked session even outside the first page', async () => {
  const originalWindow = globalThis.window;
  const replaced = [];
  globalThis.window = {
    location: new URL('http://test/chat?character=other-role&session=wanted'),
    history: { replaceState: (_state, _title, url) => {
      replaced.push(url.search);
      globalThis.window.location = new URL(url);
    } },
  };
  const receiving = { ...character, id: 'other-role' };
  const opened = [];
  let deleted = false;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    getLibraryCharacter: async id => {
      assert.equal(id, receiving.id);
      return receiving;
    },
    listCharacterChats: async id => {
      assert.equal(id, receiving.id);
      return { sessions: [{ id: 'listed', character_id: receiving.id, title: '列表里的会话', mode: 'initial',
        revision: 1, character_revision: 1 }] };
    },
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactiveInbox: async () => ({ messages: [{
      session_id: 'wanted', character_id: receiving.id, title: '另一个角色的会话', id: 'message', content: '许久不见', sent_at: 100,
    }] }),
    getCharacterChat: async id => {
      opened.push(id);
      if (deleted) throw new ErrorClass(404);
      return { session: { id, character_id: receiving.id, character: receiving, title: id === 'wanted' ? '已打开的会话' : '列表里的会话', mode: 'initial',
        baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [] } }, turns: [] };
    },
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0, quiet_start: null, quiet_end: null }, jobs: [] }),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    assert.deepEqual(opened, ['wanted']);
    assert.deepEqual(replaced, []);
    assert.ok(renderer.root.findAllByType('h2').some(node => text(node) === '已打开的会话'));
    assert.ok(renderer.root.findAllByType('a').some(node => node.props.href === '/chat?character=other-role&session=wanted'));
    await click(renderer, '列表里的会话');
    assert.deepEqual(opened, ['wanted', 'listed']);
    assert.deepEqual(replaced, ['?character=other-role&session=listed']);
    deleted = true;
    await click(renderer, '刷新会话');
    assert.equal(globalThis.window.location.search, '?character=other-role');
    assert.equal(renderer.root.findAllByProps({ id: 'chat-message' }).length, 0);
    assert.ok(renderer.root.findAllByProps({ role: 'alert' }).some(node => text(node).includes('会话已删除')));
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = originalWindow;
  }
});

test('a delayed chat link cannot replace the session selected while it loads', async () => {
  const previous = globalThis.window;
  globalThis.window = {
    location: new URL('http://test/chat?character=copy&session=linked'),
    history: { replaceState: (_, __, url) => { globalThis.window.location = new URL(url); } },
  };
  const listed = { id: 'listed', title: '手动选择', character_id: character.id, character, revision: 1,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'stranger' }, memories: [] } };
  let finish;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character, { ...character, id: 'other' }] }),
    listCharacterChats: async () => ({ sessions: [listed] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactiveInbox: async () => ({ messages: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async id => {
      if (id === 'linked') await new Promise(resolve => { finish = resolve; });
      return { session: { ...listed, id, title: id }, turns: [] };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    await click(renderer, '手动选择');
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    await change(input(), '只发给手动选择的会话');
    await act(async () => finish());
    assert.equal(globalThis.window.location.searchParams.get('session'), 'listed');
    assert.ok(renderer.root.findAllByType('h2').some(node => text(node) === 'listed'));
    await click(renderer, '手动选择');
    assert.equal(input().props.value, '只发给手动选择的会话');
    await click(renderer, '新会话');
    const title = () => renderer.root.findByProps({ id: 'chat-title' });
    await change(title(), '私人标题');
    globalThis.window.confirm = message => { assert.match(message, /消息草稿/); return true; };
    await change(renderer.root.findByProps({ id: 'chat-character' }), 'other');
    assert.equal(title().props.value, '新的相遇');
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('relationship fields release matching edits and retain a cleared conflicting draft', async () => {
  const { useRelationshipDraft } = loader({})('src/hooks/useRelationshipDraft.ts');
  let draft, renderer;
  function Probe({ summary, tone }) {
    draft = useRelationshipDraft({ stage: 'close', summary, dimensions: { tone } });
    return null;
  }
  const view = (summary, tone) => React.createElement(Probe, { summary, tone });
  try {
    await act(async () => { renderer = create(view('', 'restrained')); });
    await act(async () => { draft.change('summary', '八点'); draft.change('tone', null); });
    await act(async () => renderer.update(view('八点', undefined)));
    await act(async () => renderer.update(view('', 'restrained')));
    assert.equal(draft.summary, '');
    assert.equal(draft.dimensions.tone, 'restrained');
    await act(async () => draft.change('summary', '本页草稿'));
    await act(async () => renderer.update(view('另一页', 'restrained')));
    await act(async () => draft.change('summary', ''));
    assert.equal(draft.summary, '');
    assert.deepEqual(draft.conflicts, ['关系摘要']);
  } finally {
    if (renderer) await unmount(renderer);
  }
});

for (const concurrent of ['九点', '八点', '七点']) test(`relationship draft reconciles a concurrent summary of ${concurrent}`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '车站', revision: 4,
    mode: 'branch', baseline: { history: [] }, state: { memories: [], relationship: {
      stage: 'familiar', summary: '七点', dimensions: { tone: 'restrained' } },
      creative: { mode: 'roleplay', sources: 'explicit', temperature: 0.85, settings: [] } } };
  const newer = { ...session, revision: 6, state: { ...session.state, relationship: {
    stage: 'close', summary: concurrent, dimensions: { tone: 'restrained', initiative: 'wait' } } } };
  let changed = false;
  const writes = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterChat: async () => ({ session: changed ? newer : session, turns: [],
      creative_summary: { status: 'ready', pending_turns: 1 } }),
    summarizeCreativeChat: async () => { changed = true; return newer; },
    updateChatRelationship: async (...args) => { writes.push(args); throw new Error('断线'); },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const field = id => renderer.root.findByProps({ id: 'relationship-' + id });
    const submit = () => act(async () => renderer.root.findAllByType('form')
      .find(node => text(node).includes('保存关系记录')).props.onSubmit({ preventDefault() {} }));
    await change(field('summary'), '八点');
    await change(field('tone'), '');
    await click(renderer, '整理剧情');
    assert.equal(field('stage').props.value, 'close');
    assert.equal(field('summary').props.value, '八点');
    if (concurrent === '九点') {
      assert.equal(button(renderer, '保存关系记录').props.disabled, true);
      await submit();
      assert.deepEqual(writes, []);
      await click(renderer, '冲突项使用最新值');
      assert.equal(field('summary').props.value, '九点');
    }
    await submit();
    assert.deepEqual(writes, [['room', 6, 'close', concurrent === '九点' ? '九点' : '八点', { tone: null, initiative: 'wait' }]]);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const revision of [5, 6]) test(`saved relationship at revision ${revision} survives failed refresh without reviving proposals`, async () => {
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { memories: [],
      relationship: { stage: 'familiar', summary: '同学' },
      relationship_proposal: { id: 'p', stage: 'close', summary: '挚友', evidence: [] } } };
  const writes = [];
  const saved = { ...session, revision, state: { memories: [], relationship: { stage: 'close', summary: '挚友' } } };
  let offline = true;
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async () => {
      if (writes.length && offline) throw new Error('断线');
      if (writes.length) return { session: saved, turns: [] };
      return { session, turns: [], enrichment_retryable: true };
    },
    resolveChatRelationshipProposal: async (...args) => {
      writes.push(args);
      return saved;
    },
    updateChatRelationship: async (...args) => { writes.push(args); throw new Error('保存失败'); },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const input = id => renderer.root.findByProps({ id });
    await change(input('chat-message'), '下一句');
    await click(renderer, '接受建议');
    assert.match(text(renderer.root), /关系已保存/);
    assert.doesNotMatch(text(renderer.root), /接受建议|保留原关系|重试后台整理/);
    if (revision === 6) {
      assert.equal(button(renderer, '发送').props.disabled, true);
      offline = false;
      await click(renderer, '刷新会话');
      assert.equal(button(renderer, '发送').props.disabled, false);
    } else {
      assert.match(text(renderer.root), /断线/);
    }
    assert.equal(input('relationship-summary').props.value, '挚友');
    assert.equal(input('chat-message').props.value, '下一句');
    await change(input('relationship-summary'), '邻居');
    const form = renderer.root.findAllByType('form').find(item => text(item).includes('保存关系记录'));
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.match(text(renderer.root), /保存失败/);
    assert.equal(input('relationship-summary').props.value, '邻居');
    assert.deepEqual(writes.map(args => args.slice(0, 4)), [['room', 4, 'p', true], ['room', revision, 'close', '邻居']]);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

for (const response of ['accepted', 'lost', 'stale', 'rejected']) test(`background retry with ${response} response preserves the draft without requeueing`, async t => {
  const stage = { accepted: 'summary', stale: 'commit', lost: 'PRIVATE-UNKNOWN' }[response];
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const previous = globalThis.window;
  globalThis.window = { location: new URL('http://test/chat?character=copy&session=room'), history: { replaceState() {} } };
  const retries = [];
  let reads = 0;
  const session = { id: 'room', character_id: character.id, character, title: '茶馆', revision: 4,
    mode: 'initial', baseline: { history: [] }, state: { relationship: { stage: 'familiar' }, memories: [] } };
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [session] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactiveInbox: async () => ({ messages: [] }),
    getCharacterProactive: async () => ({ policy: { enabled: false, revision: 0 }, jobs: [] }),
    getCharacterChat: async () => {
      if (retries.length && ++reads === 1) throw new Error('断线');
      const status = retries.length ? 'completed' : 'failed';
      return { session: { ...session, revision: retries.length ? 6 : 4,
        state: { ...session.state, memory_processing: status, relationship_processing: status,
          enrichment_failed_stage: retries.length ? undefined : stage } },
        turns: [{ id: 't', message: '还在吗？', reply: '茶刚泡好。' }], enrichment_retryable: !retries.length };
    },
    retryChatEnrichment: async (id, revision) => {
      retries.push([id, revision]);
      if (response === 'lost') throw new TypeError('offline');
      if (response === 'stale') throw new ErrorClass(409);
      if (response === 'rejected') throw new ErrorClass(403);
      return { queued: true };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const page = () => text(renderer.root);
    const expected = { summary: /「生成对话摘要」时失败，整理结果未写入/, commit: /「写入整理结果」时失败，整理结果未写入/ };
    assert.match(page(), expected[stage] ?? /后台整理失败/);
    for (const id of ['relationship-summary', 'memory-content']) {
      const panel = renderer.root.findAllByType('details').find(node => node.findAllByProps({ id }).length);
      assert.match(text(panel), /保存修改后将无法重试/);
    }
    assert.doesNotMatch(page(), /本轮未能更新关系|本轮未能自动保存记忆|PRIVATE-UNKNOWN/);
    const input = () => renderer.root.findByProps({ id: 'chat-message' });
    await change(input(), '下一句');
    await click(renderer, '重试后台整理');
    if (response === 'rejected') {
      await act(async () => t.mock.timers.tick(3000));
      assert.match(page(), /HTTP 403/);
      assert.equal(reads, 0);
      assert.equal(input().props.value, '下一句');
      return;
    }
    assert.match(page(), { accepted: /正在整理记忆/, lost: /无法确认后台重试是否已受理/, stale: /正在核对最新整理状态/ }[response]);
    await act(async () => t.mock.timers.tick(500));
    assert.match(page(), /暂时无法获取整理进度/);
    assert.equal(button(renderer, '发送').props.disabled, true);
    await act(async () => t.mock.timers.tick(3000));
    assert.equal(input().props.value, '下一句');
    assert.equal(button(renderer, '发送').props.disabled, false);
    assert.equal(reads, 2);
    assert.deepEqual(retries, [['room', 4]]);
    assert.doesNotMatch(page(), /后台整理失败|整理结果未写入|保存修改后将无法重试/);
    assert.equal(renderer.root.findAllByType('article').length, 1);
    assert.match(page(), /茶刚泡好/);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = previous;
  }
});

test('session deletion checks all previewed copies and requires a new selection after a conflict', async () => {
  const originalWindow = globalThis.window;
  globalThis.window = { location: { search: '' } };
  const root = { id: 'original', character_id: character.id, title: '原会话', revision: 3, mode: 'initial' };
  const branch = { ...root, id: 'branch', title: '关联分支', revision: 6, mode: 'branch' };
  const copy = { ...root, id: 'copy', character_id: 'other', title: '跨角色副本', revision: 2 };
  const added = { ...copy, id: 'added', title: '新增副本' };
  const previews = [], deletions = [];
  const load = loader({
    listCharacterLibrary: async () => ({ characters: [character] }),
    listCharacterChats: async () => ({ sessions: [root, branch] }),
    listSharedChatMemories: async () => ({ memories: [] }),
    getCharacterProactiveInbox: async () => ({ messages: [root, branch, copy].map(session => ({
      id: 'message', session_id: session.id, character_id: session.character_id, title: session.title,
      content: '主动消息', sent_at: 100,
    })) }),
    previewCharacterChatDeletion: async selected => {
      previews.push(selected);
      return { selected: [root], related: previews.length === 1 ? [branch, copy] : [branch, copy, added] };
    },
    deleteCharacterChats: async (selected, preview) => {
      deletions.push({ selected, preview });
      if (deletions.length === 1) throw Object.assign(new ErrorClass(409), { message: '会话或关联范围已变化，请重新预览后再删除' });
      return { deleted_session_ids: selected.map(item => item.id) };
    },
  });
  let renderer;
  try {
    await act(async () => { renderer = create(React.createElement(load('src/app/chat/page.tsx').default)); });
    const check = async label => {
      const item = renderer.root.findAllByType('label').find(node => text(node).includes(label));
      assert.ok(item, label);
      await act(async () => item.findByType('input').props.onChange({ target: { checked: true } }));
    };
    await check('原会话');
    await click(renderer, '预览删除范围');
    assert.deepEqual(previews, [[{ id: 'original', revision: 3 }]]);
    assert.deepEqual(deletions, []);
    await check('跨角色副本');
    await click(renderer, '永久删除 2 个会话');
    const selected = [{ id: 'original', revision: 3 }, { id: 'copy', revision: 2 }];
    assert.deepEqual(deletions, [{ selected, preview: {
      preview_session_ids: ['original'], preview_related_session_ids: ['branch', 'copy'],
    } }]);
    assert.match(text(renderer.root.findByProps({ role: 'alert' })), /请重新预览/);
    assert.equal(renderer.root.findAllByProps({ 'aria-label': '删除范围' }).length, 0);
    assert.equal(previews.length, 1);
    await click(renderer, '预览删除范围');
    const scope = renderer.root.findByProps({ 'aria-label': '删除范围' });
    assert.match(text(scope), /新增副本/);
    assert.deepEqual(scope.findAllByType('input').map(item => item.props.checked), [false, false, false]);
    await check('跨角色副本');
    await click(renderer, '永久删除 2 个会话');
    assert.deepEqual(deletions[1], { selected, preview: {
      preview_session_ids: ['original'], preview_related_session_ids: ['branch', 'copy', 'added'],
    } });
    assert.deepEqual(renderer.root.findAllByType('a').map(node => node.props.href).filter(href => href.includes('session=')),
      [`/chat?character=${character.id}&session=branch`]);
  } finally {
    if (renderer) await unmount(renderer);
    globalThis.window = originalWindow;
  }
});

test('shared preview and copy work when only getRandomValues is available', async t => {
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  Object.defineProperty(globalThis, 'crypto', {
    configurable: true,
    value: { getRandomValues: bytes => bytes.fill(42) },
  });
  t.after(() => Object.defineProperty(globalThis, 'crypto', previous));
  const requests = [];
  const SharedCharacterPreview = loader({
    getSharedCharacter: async () => ({ publication_id: 'published', settings, sources: [] }),
    copySharedCharacter: async (_token, _publication, request) => {
      requests.push(request);
      return character;
    },
  })('src/components/chat/CharacterSharing.tsx').SharedCharacterPreview;
  let renderer;
  await act(async () => {
    renderer = create(React.createElement(SharedCharacterPreview, { token: 'token', onCopied: async () => {} }));
  });
  try {
    await click(renderer, '预览或刷新分享内容');
    await click(renderer, '预览或刷新分享内容');
    await click(renderer, '确认复制此发布内容');
    assert.deepEqual(requests, ['2a'.repeat(16)]);
  } finally {
    await unmount(renderer);
  }
});

test('mixed conflict/deletion choices have no defaults; exact final result and one confirmation', async () => {
  const h = await panel(); await click(h.renderer, '检查并预览');
  assert.ok(button(h.renderer, '生成最终预览').props.disabled);
  assert.ok(h.renderer.root.findAllByType('input').every(n => !n.props.checked));
  assert.match(text(h.renderer.toJSON()), /作者已删除/);
  await choices(h.renderer); await click(h.renderer, '生成最终预览');
  assert.deepEqual(h.calls.preview[0].choices, { a: 'local', b: 'author' });
  assert.match(text(h.renderer.toJSON()), /删除（新版不包含此篇）/);
  const confirm = button(h.renderer, '确认保存此最终版本');
  await act(async () => { confirm.props.onClick(); confirm.props.onClick(); });
  assert.equal(h.calls.confirm.length, 1); assert.equal(h.calls.confirm[0].preview_id, 'exact');
  assert.equal(h.imported(), 1); assert.equal(h.locked(), false);
  await unmount(h.renderer);
});

test('expired confirmation drops choices and requires a fresh plan; cancel releases lock', async () => {
  const h = await panel(harness({ confirmCharacterSourceUpdate: async () => { throw new ErrorClass(409); } }));
  await click(h.renderer, '检查并预览'); await choices(h.renderer); await click(h.renderer, '生成最终预览');
  await click(h.renderer, '确认保存'); assert.match(text(h.renderer.toJSON()), /预览已失效/);
  assert.ok(!buttons(h.renderer).some(b => text(b).includes('确认保存')));
  await click(h.renderer, '重新检查');
  assert.ok(h.renderer.root.findAllByType('input').every(n => !n.props.checked));
  await click(h.renderer, '取消更新'); assert.equal(h.locked(), false); assert.equal(h.imported(), 0);
  await unmount(h.renderer);
});

test('unknown confirmation outcome retains exact preview for idempotent retry and blocks cancel', async () => {
  let attempts = 0; const received = [];
  const h = await panel(harness({ confirmCharacterSourceUpdate: async (_id, value) => {
    received.push(value); if (++attempts === 1) throw new Error('network'); return { ...character, revision: 2 };
  } }));
  await click(h.renderer, '检查并预览'); await choices(h.renderer); await click(h.renderer, '生成最终预览');
  await click(h.renderer, '确认保存'); assert.equal(h.locked(), true);
  assert.ok(button(h.renderer, '取消更新').props.disabled); assert.ok(button(h.renderer, '重新检查').props.disabled);
  await click(h.renderer, '重试同一确认'); assert.deepEqual(received[0], received[1]); assert.equal(h.locked(), false);
  await unmount(h.renderer);
});

for (const reason of ['baseline', 'collision', 'unknown-kind']) test(`read-only blocked plan: ${reason}`, async () => {
  const value = basePlan();
  if (reason === 'baseline') value.source_merge = { ...value.source_merge, status: 'blocked', reason: 'baseline_unavailable', conflicts: [] };
  else value.source_merge.conflicts[0].kind = reason === 'collision' ? 'addition_id_collision' : 'future_conflict';
  const h = await panel(harness({ getCharacterSourceUpdate: async () => value }));
  await click(h.renderer, '检查并预览');
  assert.ok(button(h.renderer, '生成最终预览').props.disabled);
  assert.equal(h.renderer.root.findAllByType('input').length, 0);
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});

test('creative tree loads on demand, groups by parent, and ignores stale navigation data', async () => {
  const pending = [];
  const opened = [];
  const { CreativeBranchTree } = loader({
    getCreativeBranchTree: (id, signal) => new Promise((resolve, reject) => pending.push({ id, signal, resolve, reject })),
  })('src/components/chat/CreativeBranchTree.tsx');
  const tree = refreshKey => React.createElement(CreativeBranchTree, {
    characterId: 'copy', refreshKey, activeId: 'child', disabled: false, onOpen: id => opened.push(id),
  });
  let renderer;
  try {
    await act(async () => { renderer = create(tree('first')); });
    assert.equal(pending.length, 0);
    await act(async () => renderer.root.findByType('details').props.onToggle({ currentTarget: { open: true } }));
    assert.equal(pending[0].id, 'copy');
    await act(async () => renderer.update(tree('changed')));
    assert.equal(pending[0].signal.aborted, true);
    await act(async () => pending[1].reject(new Error('offline')));
    assert.match(text(renderer.root), /分支加载失败/);
    await click(renderer, '刷新分支');
    await act(async () => pending[2].resolve({ branches: [
      { id: 'child', title: '北线', origin: 'creative', source_session_id: 'parent' },
      { id: 'other', title: '山庄', origin: 'chat' },
      { id: 'parent', title: '渡口', origin: 'missing' },
      { id: 'loop', title: '故城', origin: 'creative', source_session_id: 'loop' },
    ] }));
    await act(async () => pending[0].resolve({ branches: [] }));
    assert.match(text(renderer.root), /山庄从非创作会话分出渡口来源不可用↳ 北线当前故城/);
    assert.equal(button(renderer, '北线').props['aria-current'], 'page');
    await click(renderer, '渡口');
    assert.deepEqual(opened, ['parent']);
  } finally { if (renderer) await unmount(renderer); }
});

test('conflict-free plan requests final preview with explicit empty choices', async () => {
  const value = basePlan(); value.source_merge = { status: 'ready', reason: null, conflicts: [], actions: [{ id: 'a', action: 'keep_local_modification' }], merged_sources: [doc('a')] };
  const h = await panel(harness({ getCharacterSourceUpdate: async () => value }));
  await click(h.renderer, '检查并预览'); assert.match(text(h.renderer.toJSON()), /保留本地修改/);
  await click(h.renderer, '生成最终预览'); assert.deepEqual(h.calls.preview[0].choices, {});
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});

test('preview errors cannot leave old choices or enable confirmation', async () => {
  const h = await panel(harness({ previewCharacterSourceUpdate: async () => { throw new ErrorClass(409); } }));
  await click(h.renderer, '检查并预览'); await choices(h.renderer); await click(h.renderer, '生成最终预览');
  assert.match(text(h.renderer.toJSON()), /重新检查并重新选择/);
  assert.ok(!buttons(h.renderer).some(b => text(b).includes('确认保存')));
  await click(h.renderer, '重新检查'); assert.ok(h.renderer.root.findAllByType('input').every(n => !n.props.checked));
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});

async function page(overrides) {
  const h = harness(overrides); let confirmations = 0, answer = false;
  globalThis.window = { navigation: new EventTarget(), location: { search: '', origin: 'http://test' }, confirm: () => { confirmations++; return answer; }, addEventListener() {}, removeEventListener() {} };
  globalThis.document = { addEventListener() {}, removeEventListener() {} };
  let renderer;
  const Component = h.load('src/app/character-library/page.tsx').default;
  await act(async () => { renderer = create(React.createElement(Component)); });
  await click(renderer, '旅人');
  return { ...h, renderer, confirmations: () => confirmations, answer: value => { answer = value; } };
}

test('back navigation with a draft requires confirmation and releases the guard on unmount', async () => {
  const h = await page();
  const back = () => window.navigation.dispatchEvent(Object.assign(new Event('navigate', { cancelable: true }), {
    navigationType: 'traverse', destination: { sameDocument: true },
  }));
  assert.equal(back(), true);
  await change(h.renderer.root.findByProps({ id: 'character-greeting' }), '未保存');
  assert.equal(back(), false);
  h.answer(true);
  assert.equal(back(), true);
  await unmount(h.renderer);
  assert.equal(back(), true);
  assert.equal(h.confirmations(), 2);
});

test('another tab cannot silently replace the exported settings or the editor draft', async () => {
  const newer = { ...character, revision: 2, settings: { ...settings, greeting: '另一页' } };
  let saved = character;
  const h = await page({
    listCharacterLibrary: async () => ({ characters: [saved] }),
    exportLibraryCharacter: async () => ({ settings: saved.settings }),
    getLibraryCharacter: async () => saved,
  });
  const greeting = () => h.renderer.root.findByProps({ id: 'character-greeting' });
  try {
    await change(greeting(), '本页草稿');
    saved = newer;
    await click(h.renderer, '导出角色');
    assert.match(text(h.renderer.toJSON()), /未导出/);
    await click(h.renderer, '刷新列表');
    assert.match(text(h.renderer.toJSON()), /已在别处保存版本 2/);
    await click(h.renderer, '载入最新版本');
    assert.equal(greeting().props.value, '本页草稿');
    h.answer(true);
    await click(h.renderer, '载入最新版本');
    assert.equal(greeting().props.value, '另一页');
    assert.doesNotMatch(text(h.renderer.toJSON()), /已在别处保存/);
  } finally { await unmount(h.renderer); }
});

test('character import rejects malformed UTF-8 before preview but preserves valid Unicode', async () => {
  const previews = [];
  const h = await page({ previewLibraryCharacterImport: async value => { previews.push(value); return value; } });
  const choose = bytes => act(async () => {
    const file = new File(['\uFEFF{"settings":{"name":"旅人","persona":"温', bytes, '柔","greeting":"你好"}}'], '角色.json');
    h.renderer.root.findByProps({ 'aria-label': '导入角色文件' }).props.onChange({ target: { files: [file] } });
  });
  try {
    await choose('�');
    assert.equal(previews[0].settings.persona, '温�柔');
    await choose(Uint8Array.of(0xff));
    assert.equal(previews.length, 1);
    assert.match(text(h.renderer.root), /角色.json.*UTF-8/);
    assert.doesNotMatch(text(h.renderer.root), /确认导入为新角色/);
  } finally { await unmount(h.renderer); }
});

test('source publication retries reuse the request ID until success or a draft edit', async () => {
  const ids = [];
  const h = await page({ publishCharacterSources: async (_id, _revision, sources, requestId) => {
    ids.push(requestId);
    if (ids.length === 1 || ids.length === 3) throw new Error('response lost');
    return { id: requestId, index_status: 'completed', created_at: '2026-11-19', sources };
  } });
  try {
    await click(h.renderer, '查看或作为新版起点');
    const form = h.renderer.root.findAllByType('form').find(item => text(item).includes('发布完整资料集'));
    const publish = () => act(async () => form.props.onSubmit({ preventDefault() {} }));
    await publish();
    await publish();
    await publish();
    await change(h.renderer.root.findByProps({ id: 'source-body-a' }), '修订稿');
    await publish();
    assert.equal(ids.length, 4);
    assert.ok(ids.every(Boolean));
    assert.equal(ids[0], ids[1]);
    assert.equal(new Set(ids).size, 3);
  } finally { await unmount(h.renderer); }
});

test('TXT import appends the whole batch locally and preserves the previous draft on failure', async () => {
  const published = [];
  const h = await page({ publishCharacterSources: async (_id, _revision, sources) => {
    published.push(sources);
    return { id: 'new', index_status: 'completed', created_at: '2026-11-19',
      sources: sources.map(source => ({ ...source, content: source.content.trim() })) };
  } });
  const choose = files => act(async () => {
    const target = { files, value: 'selected' };
    h.renderer.root.findByProps({ 'aria-label': '选择原作 TXT 文件' }).props.onChange({ target });
    assert.equal(target.value, '');
  });
  try {
    await click(h.renderer, '查看或作为新版起点');
    const body = () => h.renderer.root.findByProps({ id: 'source-body-a' });
    await change(body(), '\r\n旧草稿\r\n');
    const first = new File(['\uFEFF第一行\r\n第二行'], '第一章.txt');
    await choose([first, new File([Uint8Array.of(0xff)], '坏文件.txt')]);
    assert.match(text(h.renderer.root), /坏文件.txt.*UTF-8/);
    assert.equal(body().props.value, '\r\n旧草稿\r\n');
    await choose([first, new File(['第二章正文'], '第二章.TXT')]);
    assert.match(text(h.renderer.root), /追加 2 篇资料/);
    assert.equal(published.length, 0);
    const form = h.renderer.root.findAllByType('form').find(item => text(item).includes('发布完整资料集'));
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.deepEqual(published[0].map(item => item.content), ['\r\n旧草稿\r\n', '第一行\r\n第二行', '第二章正文']);
    assert.deepEqual(published[0].slice(1).map(item => item.title), ['第一章.txt', '第二章.TXT']);
    assert.equal(new Set(published[0].map(item => item.id)).size, 3);
    assert.equal(body().props.value, '旧草稿');
    await change(body(), '未保存');
    h.answer(true);
    await click(h.renderer, '丢弃资料编辑，恢复载入版本');
    assert.equal(body().props.value, '旧草稿');
  } finally { await unmount(h.renderer); }
});

test('source indexing warning counts Unicode characters and reports the original draft line', async () => {
  const h = await page();
  try {
    await click(h.renderer, '查看或作为新版起点');
    const body = () => h.renderer.root.findByProps({ id: 'source-body-a' });
    const full = '字'.repeat(1499) + '🌙';
    await change(body(), full);
    assert.doesNotMatch(text(h.renderer.root), /索引会失败/);
    const draft = '\n第一段\r\n' + full + '。';
    await change(body(), draft);
    assert.match(text(h.renderer.root), /资料 1 的第 3 行超过 1500 个字符/);
    assert.equal(body().props.value, draft);
    await change(body(), full + '\n下一段');
    assert.doesNotMatch(text(h.renderer.root), /索引会失败/);
    assert.equal(h.calls.publish, 0);
  } finally { await unmount(h.renderer); }
});

test('a delayed first page keeps the newly published edition and older versions', async () => {
  let finish;
  const initial = new Promise(resolve => { finish = resolve; });
  const h = await page({ listCharacterSources: () => initial });
  try {
    await click(h.renderer, '添加一篇资料');
    const form = h.renderer.root.findAllByType('form').find(item => text(item).includes('发布完整资料集'));
    await change(form.findByType('textarea'), '第一行');
    await act(async () => form.props.onSubmit({ preventDefault() {} }));
    assert.equal(h.calls.publish, 1);
    await act(async () => finish({ corpora: [{ id: 'older', created_at: '2026-11-19', index_status: 'completed' }] }));
    assert.match(text(h.renderer.root), /已加载 2 版/);
  } finally { await unmount(h.renderer); }
});

test('read-only loaded sources are clean; cancel update preserves loaded content', async () => {
  const h = await page(); await click(h.renderer, '查看或作为新版起点');
  await click(h.renderer, '检查并预览'); assert.equal(h.confirmations(), 0);
  await click(h.renderer, '取消更新');
  assert.equal(h.renderer.root.findByProps({ id: 'source-body-a' }).props.value, 'a');
  await unmount(h.renderer);
});

test('dirty source edits survive cancellation, failed save, role save and selection attempts; saved source reloads plan', async () => {
  let fail = true;
  const h = await page({ publishCharacterSources: async (_id, _revision, sources) => {
    if (fail) throw new Error('save failed');
    return { id: 'new', index_status: 'completed', sources };
  } });
  await click(h.renderer, '查看或作为新版起点'); await change(h.renderer.root.findByProps({ id: 'source-body-a' }), 'keep me');
  const before = h.calls.get;
  await click(h.renderer, '检查并预览'); assert.equal(h.calls.get, before);
  await click(h.renderer, '创建角色'); assert.equal(h.renderer.root.findByProps({ id: 'source-body-a' }).props.value, 'keep me');
  const forms = h.renderer.root.findAllByType('form');
  await act(async () => forms[0].props.onSubmit({ preventDefault() {} })); assert.equal(h.calls.save, 0);
  await act(async () => forms[1].props.onSubmit({ preventDefault() {} }));
  assert.equal(h.renderer.root.findByProps({ id: 'source-body-a' }).props.value, 'keep me');
  fail = false; await act(async () => forms[1].props.onSubmit({ preventDefault() {} }));
  assert.ok(h.calls.get > before); const prompts = h.confirmations();
  await click(h.renderer, '检查并预览'); assert.equal(h.confirmations(), prompts);
  assert.ok(h.renderer.root.findAllByType('fieldset').some(f => f.props.disabled));
  assert.ok(button(h.renderer, '创建角色').props.disabled);
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});

test('settings edits are retained when discarding is cancelled, and only explicit discard clears them', async () => {
  const h = await page(); await change(h.renderer.root.findByProps({ id: 'character-name' }), 'unsaved');
  await click(h.renderer, '检查并预览'); assert.equal(h.renderer.root.findByProps({ id: 'character-name' }).props.value, 'unsaved');
  h.answer(true); await click(h.renderer, '检查并预览');
  assert.equal(h.renderer.root.findByProps({ id: 'character-name' }).props.value, settings.name);
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});

test('incremental chat reads recheck a restorable ending after source revocation', async () => {
  const { api } = loader()('src/lib/api.ts');
  const session = { id: 'room' };
  const first = { id: 'first', session_id: session.id };
  const ending = { id: 'last', session_id: session.id, replaces_turn_id: 'old', can_restore_reply: true };
  const revoked = { ...ending, can_restore_reply: false };
  const cursors = [];
  api.request = async path => {
    const cursor = new URL(path, 'http://test').searchParams.get('after_turn');
    cursors.push(cursor);
    return { session, after_turn: cursor, turns: cursor === ending.id ? [] : [revoked] };
  };
  const read = turns => api.getCharacterChat(session.id, undefined, undefined, turns);
  const refreshed = await read([first, ending]);
  assert.deepEqual(refreshed.turns, [first, revoked]);
  assert.equal((await read(refreshed.turns)).turns, refreshed.turns);
  assert.deepEqual((await read([ending])).turns, [revoked]);
  assert.deepEqual(cursors, ['first', 'last', null]);
});

test('client sends only identity, choices and exact preview id, never server-generated body', async () => {
  const { api } = loader().call(null, 'src/lib/api.ts'); const requests = [];
  api.request = async (path, options) => { requests.push({ path, body: JSON.parse(options.body) }); return {}; };
  const value = { revision: 1, source_revision: 2, publication_id: 'pub', local_corpus_id: null, choices: { a: 'author' }, preview_id: 'exact', settings, sources: [doc('a')] };
  await api.confirmCharacterSourceUpdate('copy', value);
  assert.deepEqual(requests[0].body, { revision: 1, source_revision: 2, publication_id: 'pub', local_corpus_id: null, choices: { a: 'author' }, preview_id: 'exact' });
  await api.importCharacterSourceUpdate('copy', 1, 2, 'pub', null);
  assert.equal(requests[1].body.choices, undefined); assert.equal(requests[1].body.preview_id, undefined);
});

test('in-flight source save excludes duplicate saves and competing update/revision changes', async () => {
  let finish; let writes = 0;
  const pending = new Promise(resolve => { finish = resolve; });
  const h = await page({ publishCharacterSources: async () => { writes++; return pending; } });
  await click(h.renderer, '查看或作为新版起点'); await change(h.renderer.root.findByProps({ id: 'source-body-a' }), 'pending edit');
  const sourceForm = h.renderer.root.findAllByType('form')[1];
  await act(async () => { sourceForm.props.onSubmit({ preventDefault() {} }); sourceForm.props.onSubmit({ preventDefault() {} }); });
  assert.equal(writes, 1);
  assert.ok(button(h.renderer, '检查并预览').props.disabled);
  assert.ok(button(h.renderer, '创建角色').props.disabled);
  await act(async () => finish({ id: 'saved', index_status: 'completed', sources: [doc('a', 'pending edit')] }));
  assert.equal(h.renderer.root.findByProps({ id: 'source-body-a' }).props.value, 'pending edit');
  assert.ok(!button(h.renderer, '检查并预览').props.disabled);
  await unmount(h.renderer);
});

test('removing every draft document is still dirty and cancelled update does not restore it', async () => {
  const h = await page(); await click(h.renderer, '查看或作为新版起点'); await click(h.renderer, '从草稿移除此篇');
  await click(h.renderer, '检查并预览'); assert.equal(h.confirmations(), 1);
  assert.equal(h.renderer.root.findAllByProps({ id: 'source-body-a' }).length, 0);
  assert.match(text(h.renderer.toJSON()), /有未保存的原作资料编辑/);
  await unmount(h.renderer);
});

test('a failed list refresh cannot reopen a stale character after a successful save', async () => {
  let reads = 0;
  const h = await page({
    listCharacterLibrary: async () => {
      if (reads++) throw new Error('offline');
      return { characters: [character] };
    },
    saveLibraryCharacter: async settings => ({ ...character, settings, revision: 2 }),
  });
  const name = () => h.renderer.root.findByProps({ id: 'character-name' });
  await change(name(), '远行者');
  const form = h.renderer.root.findAllByType('form').find(item => text(item).includes('保存角色'));
  await act(async () => form.props.onSubmit({ preventDefault() {} }));
  assert.match(text(h.renderer.root), /角色列表刷新失败/);
  await click(h.renderer, '创建角色');
  await click(h.renderer, '远行者');
  assert.equal(name().props.value, '远行者');
  assert.match(text(h.renderer.root), /正在编辑版本 2/);
  await unmount(h.renderer);
});

test('retrying the same new character reuses its request ID until the draft changes or is discarded', async () => {
  const ids = [];
  const h = await page({ saveLibraryCharacter: async (_settings, _current, id) => {
    ids.push(id);
    throw new Error('lost response');
  } });
  const submit = () => act(async () => h.renderer.root.findByType('form').props.onSubmit({ preventDefault() {} }));
  const name = value => change(h.renderer.root.findByProps({ id: 'character-name' }), value);
  await click(h.renderer, '创建角色');
  await name('竹音');
  await submit();
  await submit();
  await name('小竹');
  await submit();
  h.answer(true);
  await click(h.renderer, '创建角色');
  await name('小竹');
  await submit();
  assert.equal(ids.length, 4);
  assert.ok(ids[0] && ids[0] === ids[1]);
  assert.equal(new Set(ids).size, 3);
  await unmount(h.renderer);
});

test('failed settings save keeps draft; failed source loading after discard prompt keeps old draft', async () => {
  let loads = 0;
  const h = await page({ saveLibraryCharacter: async () => { throw new Error('settings failure'); },
    getCharacterSources: async () => { if (++loads > 1) throw new Error('load failure'); return { sources: [doc('a')] }; } });
  await change(h.renderer.root.findByProps({ id: 'character-name' }), 'unsaved name');
  await act(async () => h.renderer.root.findAllByType('form')[0].props.onSubmit({ preventDefault() {} }));
  assert.equal(h.renderer.root.findByProps({ id: 'character-name' }).props.value, 'unsaved name');
  await click(h.renderer, '查看或作为新版起点'); await change(h.renderer.root.findByProps({ id: 'source-body-a' }), 'unsaved source');
  h.answer(true); await click(h.renderer, '查看或作为新版起点');
  assert.equal(h.renderer.root.findByProps({ id: 'source-body-a' }).props.value, 'unsaved source');
  await unmount(h.renderer);
});

test('double preview clicks send one request and lock competing sharing controls', async () => {
  const h = await page();
  const start = button(h.renderer, '检查并预览');
  await act(async () => { start.props.onClick(); start.props.onClick(); });
  assert.equal(h.calls.get, 2); // mount plus one explicit check
  const shareSection = h.renderer.root.findByProps({ 'aria-label': '发布角色分享' });
  assert.ok(shareSection.findByType('fieldset').props.disabled);
  await click(h.renderer, '取消更新'); await unmount(h.renderer);
});
