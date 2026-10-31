# Experiment: first-class polynomial IR to ML-KEM NTT

This experimental bridge **does not modify `.cmtz` syntax**, the established
`IRPoly` scalar Horner-evaluation semantics, or the validated RTL generator.
It adds two typed `IRNode` subclasses (`IRPolyInput` and `IRNTT`) that can
live inside `IRProgram`, a `PolynomialRing` carrying the relation
`x^degree+1`, and an explicit, exact-order `RootOfUnity`.

`IRNTT` currently only supports the FIPS 203 ML-KEM transform with field
F_3329, 256 runtime coefficients, and root 17 of order 256. It represents
the **incomplete** NTT defined in FIPS 203, not a generic 256-point DFT.
Catalytic workspace semantics are orthogonal.

## Run

```sh
uv run pytest cmtz/tests/test_poly_ir_ntt.py -q
```

## Example

```python
from cmtz.poly_ir import mlkem_program
from cmtz.accel.mlkem_ntt.config import NTTConfig
from cmtz.accel.mlkem_ntt.ir_bridge import lower_ntt

program = mlkem_program(direction="forward")
compiled = lower_ntt(program, NTTConfig(lanes=4))
assert compiled.info["forward_words"] > 0
# compiled.verilog is the existing core. Use normal wrapper/build flow.
```

## Experiment acceptance criteria

1. Root-order validation rejects incorrect 256th roots.
2. The IR embeds a runtime polynomial, not 256 separate constant scalar nodes.
3. 1/2/4-lane emitted Verilog and generation info are **byte-for-byte equal** to the
   existing specialized generator, i.e., this bridge imposes no hardware regression.
4. Cycle-model results match the independent FIPS 203 oracle for both directions.
5. Malformed graphs and noncanonical coefficients fail closed.

## Deliberate non-goals / next steps

- **No claim that `.cmtz` text now compiles to NTT.** Add DSL grammar only after this bridge
  is validated. An initial possible form: `input_poly(f, 256); ntt(f, 256, 17) as out;`.
- No generic polynomial evaluation, convolution, NTT lowering, or arbitrary prime.
- No physical register/RAM allocation in `IRPolyInput`: scheduling still lives in
  the specialized ML-KEM generator.
- This is **not** proof that CMTZ's general graph compiler or catalytic
  machinery produces the measured board speed. The experiment tests whether
  the general `IRProgram` container can carry precise polynomial semantics
  into the existing accelerator without changing the hardware.
- On acceptance, implement a shared buffer/dependency IR that can host both
  arbitrary field operations and memory-backed transforms, then compare against
  the unmodified NTT baseline.
