"""Experimental lowering from first-class CMTZ polynomial IR to ML-KEM RTL.

This is intentionally a *thin* bridge. It does not claim generalized scheduling
or .cmtz source support. It validates the mathematical IR and reuses the
already board-tested NTT scheduler and RTL generator without rewriting them.
"""
from dataclasses import dataclass

from cmtz.ir_nodes import IRProgram
from cmtz.poly_ir import IRNTT, IRPolyInput

from .config import NTTConfig
from . import model, rtlgen, sched, verify, words


@dataclass
class LoweredNTT:
    ir: IRNTT
    config: NTTConfig
    verilog: str
    info: dict
    forward: sched.Schedule
    inverse: sched.Schedule

    def simulate(self, coefficients: list[int]) -> list[int]:
        """Run the generated microcode in the existing independent cycle model."""
        if len(coefficients) != self.ir.ring.degree:
            raise ValueError("wrong coefficient count")
        if any(not isinstance(v, int) or not 0 <= v < self.ir.ir_field.p
               for v in coefficients):
            raise ValueError("noncanonical field coefficient")
        inverse = self.ir.direction == "inverse"
        sch = self.inverse if inverse else self.forward
        machine = model.Machine(self.config, sch.bank_map)
        machine.load(coefficients)
        machine.run(words.build_words(sch), inverse)
        return machine.dump()


def lower_ntt(program: IRProgram, cfg: NTTConfig) -> LoweredNTT:
    """Lower a single IRPolyInput -> IRNTT graph to existing RTL.

    The ML-KEM core itself supports both forward and inverse; direction is
    selected when executing the generated core. This bridge records the
    mathematical operation and exposes both schedules for checking.
    """
    nodes = [node for _, node in program.topo_order()]
    if len(nodes) != 2 or not isinstance(nodes[0], IRPolyInput) or not isinstance(nodes[1], IRNTT):
        raise ValueError("experimental NTT lowering requires input -> NTT graph")
    op = nodes[1]
    if op.parents[0] is not nodes[0] or op.ir_field != program.ir_field:
        raise ValueError("invalid polynomial IR dependencies")
    if cfg.modulus != op.ir_field.p or cfg.length != op.ring.degree:
        raise ValueError("accelerator configuration does not match IR semantics")
    sf, si = sched.schedule(cfg, False), sched.schedule(cfg, True)
    verify.check_schedule(sf)
    verify.check_schedule(si)
    verilog, info = rtlgen.emit_core(cfg)
    return LoweredNTT(op, cfg, verilog, info, sf, si)
