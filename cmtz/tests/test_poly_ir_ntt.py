"""An experimental CMTZ IR -> existing ML-KEM accelerator proof of concept."""
import random

import pytest

from cmtz.field import IRField
from cmtz.poly_ir import PolynomialRing, RootOfUnity, IRPolyInput, IRNTT, mlkem_program
from cmtz.accel.mlkem_ntt import fips203_oracle as oracle
from cmtz.accel.mlkem_ntt.config import NTTConfig
from cmtz.accel.mlkem_ntt.ir_bridge import lower_ntt
from cmtz.accel.mlkem_ntt import rtlgen, verify


def test_field_and_root_semantics():
    f = IRField(3329, 3329)
    ring = PolynomialRing(f, 256)
    assert ring.modulus == "x^256+1"
    assert RootOfUnity(f, 256, 17).order == 256
    for value, order in [(1, 256), (17, 512), (17, 128), (0, 256)]:
        with pytest.raises(ValueError):
            RootOfUnity(f, order, value)


def test_poly_input_is_not_scalar_irpoly():
    p = mlkem_program()
    poly, ntt = [node for _, node in p.topo_order()]
    assert isinstance(poly, IRPolyInput)
    assert isinstance(ntt, IRNTT)
    assert ntt.ring.degree == 256
    assert ntt.root.value == 17
    assert ntt.num_registers == 0  # physical allocation deferred to backend


@pytest.mark.parametrize("lanes", [1, 2, 4])
@pytest.mark.parametrize("direction", ["forward", "inverse"])
def test_ntt_ir_to_existing_accelerator(lanes, direction):
    cfg = NTTConfig(lanes=lanes)
    compiled = lower_ntt(mlkem_program(direction), cfg)
    original_rtl, original_info = rtlgen.emit_core(cfg)
    assert compiled.verilog == original_rtl
    assert compiled.info == original_info
    assert verify.check_schedule(compiled.forward)["ideal_issue"] == 896 // lanes
    assert verify.check_schedule(compiled.inverse)["ideal_issue"] == 896 // lanes
    rng = random.Random(716 + lanes)
    samples = [
        [0] * 256,
        [3328] * 256,
        [int(i == 255) for i in range(256)],
        [rng.randrange(3329) for _ in range(256)],
    ]
    for sample in samples:
        expected = oracle.ntt(sample) if direction == "forward" else oracle.ntt_inv(sample)
        assert compiled.simulate(sample) == expected


def test_noncanonical_coefficients_rejected():
    compiled = lower_ntt(mlkem_program(), NTTConfig(lanes=4))
    with pytest.raises(ValueError):
        compiled.simulate([3329] + [0] * 255)
    with pytest.raises(ValueError):
        compiled.simulate([0] * 255)


def test_incompatible_ir_rejected():
    f = IRField(3329, 3329)
    inp = IRPolyInput(name="in", ir_field=f, ring=PolynomialRing(f, 256))
    with pytest.raises(ValueError):
        IRNTT(name="bad", ir_field=f, parents=[inp],
              root=RootOfUnity(f, 256, 17), variant="generic")
