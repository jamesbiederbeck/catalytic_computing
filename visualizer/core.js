// cmtz-core over a byte transport: encoders, frame parsers and a client for the board's UART
// protocol (cmtz/isa/host.py), including the debugger of the step build ('H' pause, 'N' step).
// No DOM here, so Node can test it (core.test.mjs); golden bytes come from the Python encoders.
//
// A transport has write(bytes) and read(n, timeoutMs) (which throws TimeoutError), as in board.js:
// WebSerialTransport for the real board, HttpSimTransport for the server's simulated core.
import { TimeoutError, BoardError } from './board.js';

export const STATUS = { IDLE: 0, RUNNING: 1, HALTED: 2, ERROR: 3, PAUSED: 4 };
export const STATUS_NAMES = ['idle', 'running', 'halted', 'error', 'paused'];
export const ERROR_NAMES = ['none', 'bad opcode', 'pc outside the program', 'stack overflow',
  'stack underflow', 'RETI outside a handler', 'bad data address', 'aborted'];
export const NUM_R = 32, NUM_X = 16, STATUS_LEN = 16, REGS_LEN = 64, INFO_LEN = 21;
export const BAD = 0xff;

const ascii = s => s.charCodeAt(0);
const be = (v, n) => Array.from({ length: n }, (_, i) => (v >>> (8 * (n - 1 - i))) & 0xff);
const fromBe = (b, at, n) => { let v = 0; for (let i = 0; i < n; i++) v = v * 256 + b[at + i]; return v; };

// ── encoders (same bytes as host.py's cmd_* functions) ───────────────────────

export const enc = {
  info: () => [ascii('I')],
  load: image => [ascii('P'), ...be(image.words.length, 2), ...be(image.entry, 2),
    ...be(image.handler ?? 0xffff, 2), ...image.words.flatMap(w => be(w, 4))],
  writeReg: (r, v) => [ascii('W'), r, v],
  writeData: (addr, values) => [ascii('D'), ...be(addr, 2), ...be(values.length, 2), ...values],
  readData: (addr, count) => [ascii('M'), ...be(addr, 2), ...be(count, 2)],
  regs: () => [ascii('S')],
  status: () => [ascii('Q')],
  go: () => [ascii('G')],
  trigger: () => [ascii('T')],
  abort: () => [ascii('X')],
  pause: () => [ascii('H')],
  step: () => [ascii('N')],
};

// ── parsers ──────────────────────────────────────────────────────────────────

export function parseStatus(b) {
  if (b.length !== STATUS_LEN) throw new BoardError(`status frame is ${b.length} bytes`);
  return {
    status: b[0], error: b[1], retired: fromBe(b, 2, 4), interrupts: fromBe(b, 6, 2),
    dispRetired: fromBe(b, 8, 4), dispPc: fromBe(b, 12, 2), pc: fromBe(b, 14, 2),
  };
}

export function parseRegs(b) {
  if (b.length !== REGS_LEN) throw new BoardError(`register frame is ${b.length} bytes`);
  const R = Array.from(b.slice(0, NUM_R));
  const X = Array.from({ length: NUM_X }, (_, i) => fromBe(b, NUM_R + 2 * i, 2));
  return { R, X };
}

export function parseInfo(b) {
  if (b.length !== INFO_LEN || String.fromCharCode(...b.slice(0, 4)) !== 'CMTC')
    throw new BoardError('not a cmtz-core: ' + Array.from(b, x => x.toString(16).padStart(2, '0')).join(' '));
  return {
    isaVersion: b[4], p: b[5], q: b[6], pmem: fromBe(b, 7, 2), dmem: fromBe(b, 9, 2),
    coreHash: fromBe(b, 11, 4), programLen: fromBe(b, 15, 2), programCrc: fromBe(b, 17, 4),
  };
}

export const statusName = s => STATUS_NAMES[s] ?? `status ${s}`;

// ── the client ───────────────────────────────────────────────────────────────

export class CoreClient {
  // onTraffic(dir, bytes) with dir 'tx' | 'rx' feeds the serial log.
  constructor(transport, { timeoutMs = 600, onTraffic = () => {} } = {}) {
    this.t = transport; this.timeoutMs = timeoutMs; this.onTraffic = onTraffic;
    this.lock = Promise.resolve();
    this.stepSupport = null;                  // unknown until 'H' has been tried
  }

  _exclusive(fn) {                            // the board has one command state machine
    const run = this.lock.then(fn);
    this.lock = run.catch(() => {});
    return run;
  }

  async _xfer(bytes, n, what = '') {
    this.onTraffic('tx', bytes);
    await this.t.write(bytes);
    try {
      const got = await this.t.read(n, this.timeoutMs);
      this.onTraffic('rx', got);
      return got;
    } catch (e) {
      if (e instanceof TimeoutError) {
        this.onTraffic('rx', []);
        throw new BoardError(`no reply to ${what || String.fromCharCode(bytes[0])}: is a cmtz-core loaded?`);
      }
      throw e;
    }
  }

  _ok(reply, what) {
    if (reply[0] !== 0) throw new BoardError(`${what} refused by the board`);
  }

  info() { return this._exclusive(async () => parseInfo(await this._xfer(enc.info(), INFO_LEN, 'I'))); }

  load(image) {
    return this._exclusive(async () => {
      const r = await this._xfer(enc.load(image), 5, 'P');
      if (r[0] !== 0) throw new BoardError('program load refused (a run is in progress, or the image does not fit)');
      return fromBe(r, 1, 4);                 // crc32 of the words, as the core computed it
    });
  }

  writeReg(r, v) { return this._exclusive(async () => this._ok(await this._xfer(enc.writeReg(r, v), 1, 'W'), `W R${r}`)); }

  writeData(addr, values) {
    return this._exclusive(async () => {
      for (let i = 0; i < values.length; i += 256)
        this._ok(await this._xfer(enc.writeData(addr + i, values.slice(i, i + 256)), 1, 'D'), `D ${addr + i}`);
    });
  }

  readData(addr, count) {
    return this._exclusive(async () => {
      const out = [];
      for (let i = 0; i < count; i += 256) {
        const n = Math.min(256, count - i);
        const r = await this._xfer(enc.readData(addr + i, n), n, 'M');
        if (r.every(b => b === BAD)) throw new BoardError('data memory not readable now (the core is running)');
        out.push(...r);
      }
      return out;
    });
  }

  regs() {
    return this._exclusive(async () => {
      const r = await this._xfer(enc.regs(), REGS_LEN, 'S');
      if (r.every(b => b === BAD)) throw new BoardError('registers not readable now (the core is running)');
      return parseRegs(r);
    });
  }

  status() { return this._exclusive(async () => parseStatus(await this._xfer(enc.status(), STATUS_LEN, 'Q'))); }

  go() { return this._exclusive(async () => this._ok(await this._xfer(enc.go(), 1, 'G'), 'G')); }
  trigger() { return this._exclusive(async () => { await this._xfer(enc.trigger(), 1, 'T'); }); }
  abort() { return this._exclusive(async () => { await this._xfer(enc.abort(), 1, 'X'); }); }

  // Debugger (step build). A core without it never answers 'H' or 'N'.

  _needStep(e) {
    if (this.stepSupport === null && e instanceof BoardError && /^no reply/.test(e.message)) {
      this.stepSupport = false;
      return new BoardError('this core has no pause/step: load the cmtz-core-step build (a plain cmtz-core only runs)');
    }
    return e;
  }

  async pause() {
    let r;
    try {
      r = await this._exclusive(() => this._xfer(enc.pause(), 1, 'H'));
    } catch (e) { throw this._needStep(e); }
    this.stepSupport = true;
    this._ok(r, 'H (nothing loaded)');
    return this.waitNotRunning();
  }

  async step() {
    let r;
    try {
      r = await this._exclusive(() => this._xfer(enc.step(), 1, 'N'));
    } catch (e) { throw this._needStep(e); }
    this.stepSupport = true;
    this._ok(r, 'N (the core is not paused)');
    return this.waitNotRunning();
  }

  resume() { return this.go(); }             // 'G' on a paused core continues it

  // poll Q until the core is not running (paused, halted or failed)
  async waitNotRunning(timeoutMs = 10000) {
    const t0 = Date.now();
    for (;;) {
      const s = await this.status();
      if (s.status !== STATUS.RUNNING || Date.now() - t0 > timeoutMs) return s;
    }
  }

  // Q and S together: what the viewer shows
  async snapshot() {
    const status = await this.status();
    let regs = null;
    if (status.status !== STATUS.RUNNING) regs = await this.regs();
    return { status, R: regs?.R ?? null, X: regs?.X ?? null };
  }
}

// ── the server's simulated core ──────────────────────────────────────────────

// Bytes go to POST /api/core/sim; the reply bytes queue up for read(). One session per
// browser tab, so each tab has its own simulated core. `plain` simulates a core without a debugger.
export class HttpSimTransport {
  constructor({ session = Math.random().toString(36).slice(2), plain = false, fetchFn = (...a) => fetch(...a) } = {}) {
    this.session = session; this.plain = plain; this.fetchFn = fetchFn;
    this.out = []; this.waiters = []; this.first = true;
  }
  async write(bytes) {
    const headers = { 'X-Core-Session': this.session };
    if (this.plain) headers['X-Core-Plain'] = '1';
    if (this.first) { headers['X-Core-Reset'] = '1'; this.first = false; }
    const r = await this.fetchFn('/api/core/sim', { method: 'POST', headers, body: Uint8Array.from(bytes) });
    if (!r.ok) throw new BoardError(`simulated core: HTTP ${r.status}`);
    for (const b of new Uint8Array(await r.arrayBuffer())) this.out.push(b);
    this.waiters.splice(0).forEach(w => w());
  }
  async read(n, timeoutMs) {
    const deadline = Date.now() + timeoutMs;
    while (this.out.length < n) {
      const left = deadline - Date.now();
      if (left <= 0) { const got = this.out.length; this.out.length = 0; throw new TimeoutError(n, got); }
      await new Promise(res => {
        const t = setTimeout(res, left);
        this.waiters.push(() => { clearTimeout(t); res(); });
      });
    }
    return Uint8Array.from(this.out.splice(0, n));
  }
  async close() {}
}
