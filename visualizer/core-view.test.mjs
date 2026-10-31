// Run: node --test visualizer/core-view.test.mjs
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  opClass, nextPc, memAddr, activity, changed, controlsFor, defaultInputs, defaultMatrix,
} from './core-view.js';

const row = (op, o = {}) => ({ op, a: 0, b: 0, c: 0, imm: 0, reads: [], writes: [], mem: null, target: null, ...o });
const snap = (R = Array(32).fill(0), X = Array(16).fill(0)) => ({ R, X });

test('instructions fall into the classes the diagram draws', () => {
  assert.equal(opClass('ADD'), 'field');
  assert.equal(opClass('LIX'), 'index');
  assert.equal(opClass('LD'), 'load');
  assert.equal(opClass('ST'), 'store');
  assert.equal(opClass('BNZ'), 'branch');
  assert.equal(opClass('CALL'), 'call');
  assert.equal(opClass('RETI'), 'return');
  assert.equal(opClass('WAITI'), 'control');
});

test('the pc after a branch depends on the registers it will see', () => {
  const R = Array(32).fill(0), X = Array(16).fill(0);
  X[1] = 3; X[2] = 3; R[5] = 7;
  assert.deepEqual(nextPc(row('BEQX', { a: 1, b: 2, imm: 9 }), 4, R, X), { next: 9, kind: 'taken' });
  assert.deepEqual(nextPc(row('BNEX', { a: 1, b: 2, imm: 9 }), 4, R, X), { next: 5, kind: 'not-taken' });
  assert.deepEqual(nextPc(row('BLTX', { a: 1, b: 2, imm: 9 }), 4, R, X), { next: 5, kind: 'not-taken' });
  assert.deepEqual(nextPc(row('BZ', { a: 5, imm: 9 }), 4, R, X), { next: 5, kind: 'not-taken' });
  assert.deepEqual(nextPc(row('BNZ', { a: 5, imm: 9 }), 4, R, X), { next: 9, kind: 'taken' });
  assert.deepEqual(nextPc(row('BZ', { a: 0, imm: 9 }), 4, R, X), { next: 9, kind: 'taken' });   // R0 reads zero
});

test('straight-line, jumps, calls, returns and stalls', () => {
  const R = Array(32).fill(0), X = Array(16).fill(0);
  assert.deepEqual(nextPc(row('ADD'), 3, R, X), { next: 4, kind: 'seq' });
  assert.deepEqual(nextPc(row('JMP', { imm: 20 }), 3, R, X), { next: 20, kind: 'jump' });
  assert.deepEqual(nextPc(row('CALL', { imm: 40 }), 3, R, X), { next: 40, kind: 'call' });
  assert.deepEqual(nextPc(row('RET'), 3, R, X), { next: null, kind: 'return' });
  assert.deepEqual(nextPc(row('HALT'), 3, R, X), { next: 3, kind: 'stay' });
  assert.deepEqual(nextPc(row('WAITI'), 3, R, X), { next: 3, kind: 'stay' });
});

test('a load or store address is Xb + imm, wrapped to 16 bits', () => {
  const X = Array(16).fill(0); X[2] = 1020; X[3] = 0xffff;
  assert.equal(memAddr(row('LD', { b: 2, imm: 3, mem: 'read' }), X), 1023);
  assert.equal(memAddr(row('ST', { b: 3, imm: 2, mem: 'write' }), X), 1);
  assert.equal(memAddr(row('LD', { b: 0, imm: 7, mem: 'read' }), X), 7);
  assert.equal(memAddr(row('ADD'), X), null);
});

test('activity says what the next instruction exercises', () => {
  const R = Array(32).fill(0); R[1] = 4;
  const a = activity(row('MAC', { a: 3, b: 1, c: 2, reads: ['R3', 'R1', 'R2'], writes: ['R3'] }), 6, snap(R));
  assert.deepEqual(a.reads, { R: [3, 1, 2], X: [] });
  assert.deepEqual(a.writes, { R: [3], X: [] });
  assert.equal(a.alu, 'field'); assert.equal(a.flow.next, 7);
  const ld = activity(row('LD', { a: 3, b: 2, imm: 4, reads: ['X2'], writes: ['R3'], mem: 'read' }), 0,
    snap(undefined, Object.assign(Array(16).fill(0), { 2: 10 })));
  assert.equal(ld.dmem, 'read'); assert.equal(ld.memAddr, 14); assert.deepEqual(ld.reads, { R: [], X: [2] });
  assert.equal(activity(row('CALL', { imm: 5 }), 0, snap()).stack, 'push');
  assert.equal(activity(row('RET'), 0, snap()).stack, 'pop');
  assert.equal(activity(row('WAITI'), 0, snap()).interrupt, true);
  assert.equal(activity(row('ADD'), 0, null).flow.next, null);   // no snapshot yet
});

test('changed finds the registers that moved', () => {
  const a = snap(), b = snap();
  b.R[4] = 9; b.X[7] = 1;
  const c = changed(a, b);
  assert.deepEqual([...c.R], [4]); assert.deepEqual([...c.X], [7]);
  assert.equal(changed(null, b).R.size, 0);
});

test('buttons follow the core state', () => {
  const idle = controlsFor(0, false, null);
  assert.equal(idle.load, true); assert.equal(idle.pause, false); assert.equal(idle.run, false);
  const loaded = controlsFor(0, true, null);
  assert.equal(loaded.pause, true); assert.equal(loaded.run, true); assert.equal(loaded.step, false);
  const paused = controlsFor(4, true, true);
  assert.deepEqual([paused.load, paused.step, paused.run, paused.interrupt, paused.abort], [false, true, true, true, true]);
  const running = controlsFor(1, true, true);
  assert.deepEqual([running.pause, running.step, running.run, running.abort], [true, false, false, true]);
  assert.equal(controlsFor(4, true, false).step, false);          // a core without a debugger
  assert.equal(controlsFor(2, true, true).run, true);             // halted: G starts it again
});

test('input defaults come from the compiled graph, reduced mod p', () => {
  const image = { inputs: { embed_0: 1, embed_1: 2 } };
  // the compile JSON: value is a string, value_num the number
  const graph = { nodes: [{ name: 'embed_0', value: '13', value_num: 13 }, { name: 'embed_1', value: '20' }] };
  assert.deepEqual(defaultInputs(image, graph, 17), { embed_0: 13, embed_1: 3 });
  assert.deepEqual(defaultInputs(image, { nodes: [{ name: 'embed_0', value: 'x' }] }, 17), { embed_0: 0, embed_1: 0 });
  assert.deepEqual(defaultInputs(image, null, 17), { embed_0: 0, embed_1: 0 });
  assert.deepEqual(defaultMatrix(2, 17), [[1, 2], [3, 4]]);
});
