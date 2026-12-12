import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import ts from 'typescript';

// Execute the provider's real callbacks/effect without a DOM or persistent storage.
const source = (await readFile(new URL('../../src/contexts/AuthContext.tsx', import.meta.url), 'utf8'))
  .replace(/^import .*;$/gm, '').replaceAll('export ', '');
const { outputText } = ts.transpileModule(`export function harness(api, window = new EventTarget()) {
  const BroadcastChannel = window.BroadcastChannel;
  const state = [];
  let effect;
  const useState = initial => {
    const index = state.length;
    state.push(initial);
    return [initial, value => state[index] = value];
  };
  const useEffect = callback => effect = callback;
  const useRef = current => ({ current });
  const useCallback = callback => callback;
  const createContext = () => ({ Provider: 'provider' });
  const React = { createElement: (_, props) => props };
  ${source}
  const { value } = AuthProvider({ children: null });
  return { state, value, mount: () => effect() };
}`, { compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.React } });
const { harness } = await import(`data:text/javascript;base64,${Buffer.from(outputText).toString('base64')}`);
const flush = () => new Promise(resolve => setImmediate(resolve));
const user = { id: 3, username: 'synthetic', created_at: '', role: 'admin' };

test('server validation hydrates authentication and failure stays unauthenticated', async () => {
  for (const success of [true, false]) {
    const provider = harness({ getCurrentUser: async () => {
      if (!success) throw new Error('offline');
      return { user };
    } });
    assert.deepEqual(provider.state, [null, true]);
    provider.mount();
    await flush();
    assert.deepEqual(provider.state, [success ? user : null, false]);
  }
});

test('unmounted authentication requests cannot update state', async () => {
  let resolve;
  const provider = harness({ getCurrentUser: () => new Promise(done => resolve = done) });
  provider.mount()();
  resolve({ user });
  await flush();
  assert.deepEqual(provider.state, [null, true]);
});

test('a peer account change clears private views and ignores late identity checks', async () => {
  const window = new EventTarget();
  const channels = [];
  const sent = [];
  window.BroadcastChannel = class {
    constructor() { channels.push(this); }
    postMessage(message) { sent.push(message); }
    close() { this.closed = true; }
  };
  const requests = [];
  const next = { ...user, id: 5, role: 'user' };
  const provider = harness({
    getCurrentUser: () => new Promise(resolve => requests.push(resolve)),
    login: async () => ({ user }),
  }, window);
  const unmount = provider.mount();
  const [channel] = channels;
  await provider.value.login('synthetic', 'not-a-real-password');
  requests[0]({ user: next });
  await flush();
  assert.deepEqual(provider.state, [user, false]);
  assert.deepEqual(sent, [null]);
  channel.onmessage({ data: { user } });
  assert.deepEqual(provider.state, [null, true]);
  channel.onmessage({ data: null });
  requests[2]({ user: next });
  requests[1]({ user });
  await flush();
  assert.deepEqual(provider.state, [next, false]);
  assert.deepEqual(sent, [null]);
  unmount();
  assert.equal(channel.closed, true);
});

for (const action of ['login', 'register']) {
  test(`${action} independently authenticates through the API without localStorage`, async () => {
    const calls = [];
    const provider = harness({ [action]: async credentials => {
      calls.push(credentials);
      return { user };
    } });
    await provider.value[action]('synthetic', 'not-a-real-password');
    assert.equal(provider.state[0], user);
    assert.deepEqual(calls, [{ username: 'synthetic', password: 'not-a-real-password' }]);
  });

  test(`${action} rejects failed authentication without changing the current user`, async () => {
    const failure = new Error('Authentication rejected');
    const provider = harness({ [action]: async () => { throw failure; } });
    await assert.rejects(provider.value[action]('synthetic', 'not-a-real-password'), failure);
    assert.equal(provider.state[0], null);
  });
}
