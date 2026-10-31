// Run: node --test visualizer/phase-leds.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import { BoardError, TimeoutError } from './board.js';
import { PhaseLeds, SimPhaseTransport } from './phase-leds.js';

test('k goes out as the k command and a value byte, and the board echoes it', async () => {
  const t = new SimPhaseTransport(), log = [], shown = [];
  const p = new PhaseLeds(t, { onTraffic: (d, x) => log.push([d, [...x]]), onShown: v => shown.push(v) });
  await p.show(5);
  assert.deepEqual(log, [['tx', [0x6b, 5]], ['rx', [0x85]]]);
  assert.equal(t.leds, 5);
  assert.deepEqual(shown, [5]);
});

test('every k in 0..63 reaches the LEDs, larger k shows modulo 64', async () => {
  const t = new SimPhaseTransport(), p = new PhaseLeds(t);
  for (let k = 0; k < 64; k++) { await p.show(k); assert.equal(t.leds, k); }
  await p.show(0x45); assert.equal(t.leds, 0x05);
  await p.show(16); assert.equal(t.leds, 16);
});

test('a value that looks like a command is still taken as a value', async () => {
  const t = new SimPhaseTransport(), p = new PhaseLeds(t);
  await p.show(0x6b);                        // 0x6b & 0x3f = 0x2b, and 'k' must not start a new command
  assert.equal(t.leds, 0x2b);
  await p.show(0x61);
  assert.equal(t.leds, 0x21);
});

test('calls made while one is in flight collapse to the latest k', async () => {
  const t = new SimPhaseTransport(), sent = [];
  const write = t.write.bind(t);
  t.write = async b => { sent.push([...b]); await new Promise(r => setTimeout(r, 20)); return write(b); };
  const p = new PhaseLeds(t);
  const first = p.show(1);
  p.show(2); p.show(3); p.show(4);
  await first;
  assert.deepEqual(sent, [[0x6b, 1], [0x6b, 4]]);
  assert.equal(t.leds, 4);
});

test('no reply gives a clear BoardError', async () => {
  const t = { write: async () => {}, read: async (n) => { throw new TimeoutError(n, 0); } };
  const p = new PhaseLeds(t, { timeoutMs: 10 });
  await assert.rejects(p.show(3), e => e instanceof BoardError && /uart-adder/.test(e.message));
  await p.show(3).catch(() => {});           // a failed call must not wedge later ones
});

test('a wrong echo is reported', async () => {
  const t = { write: async () => {}, read: async () => Uint8Array.of(0x00) };
  const p = new PhaseLeds(t);
  await assert.rejects(p.show(7), e => e instanceof BoardError && /0x87/.test(e.message));
});
