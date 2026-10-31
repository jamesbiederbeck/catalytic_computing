// Run: node --test visualizer/core.test.mjs
// testdata/core-golden.json is written by cmtz/tests/test_hostsim.py (UPDATE_GOLDEN=1): the
// Python encoders' bytes and a session recorded from the simulated core.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { TimeoutError, BoardError } from './board.js';
import {
  CoreClient, HttpSimTransport, enc, parseStatus, parseRegs, parseInfo, STATUS, statusName,
} from './core.js';

const g = JSON.parse(readFileSync(new URL('./testdata/core-golden.json', import.meta.url)));
const hex = bytes => Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
const unhex = s => Uint8Array.from(s.match(/../g) ?? [], h => parseInt(h, 16));

test('encoders produce the Python bytes', () => {
  assert.equal(hex(enc.load(g.image)), g.encoders.load);
  assert.equal(hex(enc.writeReg(7, 12)), g.encoders.write_reg);
  assert.equal(hex(enc.writeData(300, [1, 2, 18])), g.encoders.write_data);
  assert.equal(hex(enc.readData(1000, 3)), g.encoders.read_data);
  assert.equal(hex(enc.pause()), '48');
  assert.equal(hex(enc.step()), '4e');
});

test('a handler of null loads as 0xffff and a handler address is kept', () => {
  const base = { words: [1], entry: 0 };
  assert.deepEqual(enc.load({ ...base, handler: null }).slice(5, 7), [0xff, 0xff]);
  assert.deepEqual(enc.load({ ...base, handler: 5 }).slice(5, 7), [0, 5]);
});

test('the status frame parses to the fields the Python side wrote', () => {
  const s = parseStatus(unhex(g.encoders.status));
  assert.deepEqual(s, { status: 4, error: 0, retired: 70000, interrupts: 3, dispRetired: 12, dispPc: 34, pc: 56 });
  assert.equal(statusName(s.status), 'paused');
  assert.throws(() => parseStatus(new Uint8Array(3)), BoardError);
});

// A transport that replays the recorded session, checking the client sends the recorded bytes.
function replay(session) {
  let i = 0, queue = [];
  return {
    sent: [],
    async write(bytes) {
      const want = session[i++];
      assert.equal(hex(bytes), want.send, `exchange ${i - 1}`);
      queue.push(...unhex(want.reply));
    },
    async read(n) {
      if (queue.length < n) { queue = []; throw new TimeoutError(n, queue.length); }
      return Uint8Array.from(queue.splice(0, n));
    },
    get done() { return i === session.length; },
  };
}

test('the client replays a recorded session byte for byte', async () => {
  const t = replay(g.session);
  const c = new CoreClient(t, { timeoutMs: 50 });
  const info = await c.info();
  assert.equal(info.p, 17); assert.equal(info.q, 19); assert.equal(info.programLen, 0);
  await c.load(g.image);
  await c.writeReg(g.image.inputs.embed_0, 3);
  await c.writeReg(g.image.inputs.embed_1, 4);
  await c.writeData(1000, [1, 2, 3]);
  // pause(): H, then Q until it is not running (the recorded core answers at once)
  assert.equal((await c.pause()).status, STATUS.PAUSED);
  const regs = await c.regs();
  assert.equal(regs.R[g.image.inputs.embed_0], 3);
  assert.equal(regs.R[g.image.inputs.embed_1], 4);
  for (let k = 0; k < 2; k++) {                 // N, Q (inside step), then S
    assert.equal((await c.step()).status, STATUS.PAUSED);
    await c.regs();
  }
  assert.deepEqual(await c.readData(1000, 3), [1, 2, 3]);
  await c.trigger();
  await c.go();
  await c.status();
  await assert.rejects(c.step(), /refused/);
  await c.abort();
  assert.ok(t.done);
});

test('a core without a debugger gets a clear message and the client remembers it', async () => {
  const dead = { async write() {}, async read(n) { throw new TimeoutError(n, 0); } };
  const c = new CoreClient(dead, { timeoutMs: 5 });
  await assert.rejects(c.pause(), /no pause\/step: load the cmtz-core-step/);
  assert.equal(c.stepSupport, false);
});

test('registers that read back as all 0xff mean the core is running', async () => {
  const t = { async write() {}, async read(n) { return new Uint8Array(n).fill(0xff); } };
  const c = new CoreClient(t, { timeoutMs: 5 });
  await assert.rejects(c.regs(), /running/);
  await assert.rejects(c.readData(0, 4), /running/);
});

test('large data writes go out in chunks of 256', async () => {
  const sent = [];
  const t = { async write(b) { sent.push(b.length); }, async read(n) { return new Uint8Array(n); } };
  const c = new CoreClient(t);
  await c.writeData(0, new Array(600).fill(1));
  assert.deepEqual(sent, [5 + 256, 5 + 256, 5 + 88]);
});

test('operations are serialised: replies cannot be mixed up', async () => {
  const order = [];
  const t = {
    async write(b) { order.push('w' + String.fromCharCode(b[0])); await new Promise(r => setTimeout(r, 5)); },
    async read(n) { order.push('r'); return new Uint8Array(n); },
  };
  const c = new CoreClient(t);
  await Promise.all([c.status(), c.regs().catch(() => {}), c.status()]);
  assert.deepEqual(order, ['wQ', 'r', 'wS', 'r', 'wQ', 'r']);
});

test('the HTTP simulated core queues reply bytes and sends session headers', async () => {
  const calls = [];
  const fetchFn = async (url, opts) => {
    calls.push({ url, headers: opts.headers, body: Array.from(opts.body) });
    return { ok: true, arrayBuffer: async () => Uint8Array.of(0, 7).buffer };
  };
  const t = new HttpSimTransport({ session: 'abc', plain: true, fetchFn });
  await t.write([0x57, 1, 2]);
  await t.write([0x57, 1, 3]);
  assert.deepEqual(calls[0].headers, { 'X-Core-Session': 'abc', 'X-Core-Plain': '1', 'X-Core-Reset': '1' });
  assert.deepEqual(calls[1].headers, { 'X-Core-Session': 'abc', 'X-Core-Plain': '1' });
  assert.deepEqual(Array.from(await t.read(3, 50)), [0, 7, 0]);
  await assert.rejects(t.read(5, 20), TimeoutError);
});

test('parsers reject frames of the wrong size and non-cores', () => {
  assert.throws(() => parseRegs(new Uint8Array(10)), BoardError);
  assert.throws(() => parseInfo(new Uint8Array(21)), /not a cmtz-core/);
});
