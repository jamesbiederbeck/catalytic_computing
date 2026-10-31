// What to show for a cmtz-core in the chip view: which registers the next instruction reads and
// writes, where the pc goes, which blocks of the processor are busy. Pure functions over the
// server's disassembly rows (cmtz/isa/disasm.py) and a board snapshot, so Node can test them.

export const XMASK = 0xffff;

export function opClass(op) {
  if (['ADD', 'SUB', 'MUL', 'MAC', 'MULI', 'MOV', 'LDI', 'HORNER', 'REDP'].includes(op)) return 'field';
  if (['LIX', 'ADDIX', 'ADDX', 'MULX', 'FTOX'].includes(op)) return 'index';
  if (op === 'LD') return 'load';
  if (op === 'ST') return 'store';
  if (['JMP', 'BEQX', 'BNEX', 'BLTX', 'BZ', 'BNZ'].includes(op)) return 'branch';
  if (op === 'CALL') return 'call';
  if (op === 'RET' || op === 'RETI') return 'return';
  return 'control';                           // NOP, HALT, WAITI
}

// Where the pc goes after executing `d` at `pc`, from the registers it will see.
// kind: seq | taken | not-taken | jump | call | return | stay. next is null when it is not
// known from outside the chip (the return stack and the saved pc are not readable).
export function nextPc(d, pc, R, X) {
  const r = i => (i === 0 ? 0 : R[i]), x = i => (i === 0 ? 0 : X[i]);
  const branch = taken => (taken ? { next: d.imm, kind: 'taken' } : { next: pc + 1, kind: 'not-taken' });
  switch (d.op) {
    case 'HALT': return { next: pc, kind: 'stay' };
    case 'JMP': return { next: d.imm, kind: 'jump' };
    case 'CALL': return { next: d.imm, kind: 'call' };
    case 'RET': case 'RETI': return { next: null, kind: 'return' };
    case 'WAITI': return { next: pc, kind: 'stay' };         // stays until a handler has returned
    case 'BEQX': return branch(x(d.a) === x(d.b));
    case 'BNEX': return branch(x(d.a) !== x(d.b));
    case 'BLTX': return branch(x(d.a) < x(d.b));
    case 'BZ': return branch(r(d.a) === 0);
    case 'BNZ': return branch(r(d.a) !== 0);
    default: return { next: pc + 1, kind: 'seq' };
  }
}

// The data-memory address a LD or ST at `d` will touch, or null.
export function memAddr(d, X) {
  if (!d.mem) return null;
  return ((d.b === 0 ? 0 : X[d.b]) + d.imm) & XMASK;
}

const split = names => ({
  R: names.filter(n => n[0] === 'R').map(n => +n.slice(1)),
  X: names.filter(n => n[0] === 'X').map(n => +n.slice(1)),
});

// Which parts of the processor the instruction at the pc exercises.
export function activity(d, pc, snap) {
  const reads = split(d.reads), writes = split(d.writes);
  const cls = opClass(d.op);
  const flow = snap?.R ? nextPc(d, pc, snap.R, snap.X) : { next: null, kind: 'seq' };
  return {
    cls, reads, writes, flow,
    alu: cls === 'field' ? 'field' : cls === 'index' ? 'index' : null,
    dmem: d.mem,                                           // 'read' | 'write' | null
    memAddr: snap?.X ? memAddr(d, snap.X) : null,
    stack: d.op === 'CALL' ? 'push' : d.op === 'RET' ? 'pop' : null,
    interrupt: d.op === 'WAITI' || d.op === 'RETI',
  };
}

// Registers whose values differ between two snapshots.
export function changed(prev, cur) {
  const out = { R: new Set(), X: new Set() };
  if (!prev?.R || !cur?.R) return out;
  cur.R.forEach((v, i) => { if (v !== prev.R[i]) out.R.add(i); });
  cur.X.forEach((v, i) => { if (v !== prev.X[i]) out.X.add(i); });
  return out;
}

// The statuses the buttons depend on.
export function controlsFor(statusCode, loaded, stepSupport) {
  const running = statusCode === 1, paused = statusCode === 4;
  const finished = statusCode === 2 || statusCode === 3 || statusCode === 0;
  return {
    load: !running && !paused,
    pause: loaded && !paused && stepSupport !== false,     // H also arms a finished core at its entry
    step: paused && stepSupport !== false,
    run: loaded && (paused || (finished && !running)),
    interrupt: running || paused,
    abort: running || paused,
  };
}

// Input values for the program's input lanes: the compiled graph's value when it has one.
export function defaultInputs(image, graph, p) {
  const out = {};
  for (const name of Object.keys(image.inputs)) {
    const node = graph?.nodes?.find(n => n.name === name);
    // the compile JSON has the number as value_num and a string in value
    const v = [node?.value_num, node?.value, node?.num].map(Number).find(Number.isInteger);
    out[name] = Number.isInteger(v) ? ((v % p) + p) % p : 0;
  }
  return out;
}

// A matrix to start with, so a matpow program does something visible.
export function defaultMatrix(n, p) {
  return Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i * n + j + 1) % p));
}
