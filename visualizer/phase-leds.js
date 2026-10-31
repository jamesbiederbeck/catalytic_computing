// Shows the phase offset k on the Tang Nano 20K's six LEDs, in binary, while the
// phase slider moves. No DOM here, so Node can test it (see phase-leds.test.mjs).
//
// This speaks to the `uart-adder` design (fpga repo, projects/uart-adder), not to a
// compiled cmtz program: 'k' then a value byte switches the LEDs to that value
// (low 6 bits) and the board answers 0x80 | value. Any other uart-adder command
// ('r', '?', ...) puts the LEDs back on its own display.

import { TimeoutError, BoardError } from './board.js';

export const PHASE_LEDS = 6;                 // k is shown modulo 2^6
const CMD_K = 0x6b;                          // 'k'

export class PhaseLeds {
  // onTraffic(dir, bytes) with dir 'tx' | 'rx' feeds the serial log.
  constructor(transport, { timeoutMs = 300, onTraffic = () => {}, onShown = () => {} } = {}) {
    this.t = transport; this.timeoutMs = timeoutMs;
    this.onTraffic = onTraffic; this.onShown = onShown;
    this.pending = null; this.running = null;
  }

  // Show k. A sweep can move faster than the board answers, so calls made while one
  // is in flight collapse to the latest k.
  show(k) {
    this.pending = k;
    if (!this.running) this.running = this._drain();
    return this.running;
  }

  async _drain() {
    try {
      while (this.pending !== null) {
        const k = this.pending; this.pending = null;
        await this._set(k);
      }
    } finally { this.running = null; }
  }

  async _set(k) {
    const v = k & 0x3f;
    const out = [CMD_K, v];
    this.onTraffic('tx', out);
    await this.t.write(out);
    let got;
    try {
      got = await this.t.read(1, this.timeoutMs);
    } catch (e) {
      if (e instanceof TimeoutError) {
        this.onTraffic('rx', []);
        throw new BoardError('no reply to the phase command; is the uart-adder design loaded?');
      }
      throw e;
    }
    this.onTraffic('rx', got);
    if (got[0] !== (0x80 | v))
      throw new BoardError(`expected 0x${(0x80 | v).toString(16)} for k=${k}, board sent 0x${got[0].toString(16)}`);
    this.onShown(v);
  }
}

// ── Simulated uart-adder ─────────────────────────────────────────────────────

// The same byte rules as uart_adder.v: 'k' takes the next byte as the value whatever it
// is, other known commands answer with the state (all zero here) and leave phase mode.
export class SimPhaseTransport {
  constructor() { this.out = []; this.waiters = []; this.wantValue = false; this.leds = 0; this.phaseMode = false; }
  async write(bytes) {
    for (const b of bytes) {
      if (this.wantValue) {
        this.wantValue = false; this.phaseMode = true; this.leds = b & 0x3f;
        this._push(0x80 | this.leds);
      } else if (b === CMD_K) {
        this.wantValue = true;
      } else if ('abcr?'.includes(String.fromCharCode(b))) {
        this.phaseMode = false; this.leds = 0;
        this._push(0x00);
      }
    }
  }
  _push(b) { this.out.push(b); this.waiters.splice(0).forEach(w => w()); }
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
