"""Experimental first-class polynomial *values* for CMTZ.

Unlike IRPoly (a fixed-coefficient scalar Horner evaluation), an IRPolyInput
represents coefficients supplied at runtime. These IR nodes have no generic
Verilog lowering yet; the ML-KEM bridge is their first target-specific backend.
"""
from dataclasses import dataclass

from .field import IRField
from .ir_nodes import IRNode, IRProgram


@dataclass(frozen=True)
class PolynomialRing:
    """R = F_p[x] / (x^degree + 1), with degree runtime coefficients.

    `working field q` belongs to CMTZ's separate scalar/Cook-Mertz semantics;
    this ring uses canonical coefficients in F_p, never arithmetic modulo q.
    """
    field: IRField
    degree: int

    def __post_init__(self):
        if self.field.is_complex:
            raise ValueError("polynomial coefficients must be in a prime field")
        if self.degree <= 0:
            raise ValueError("polynomial degree must be positive")

    @property
    def modulus(self) -> str:
        return f"x^{self.degree}+1"


@dataclass(frozen=True)
class RootOfUnity:
    """An element of exact multiplicative order `order` in F_p."""
    field: IRField
    order: int
    value: int

    def __post_init__(self):
        p = self.field.p
        if self.field.is_complex:
            raise ValueError("roots must belong to a prime field")
        if self.order < 2 or (p - 1) % self.order:
            raise ValueError("root order must divide p-1 and be >= 2")
        if not 1 <= self.value < p or pow(self.value, self.order, p) != 1:
            raise ValueError("value is not a root of the requested order")
        k, prime_divisors, n = 2, set(), self.order
        while k * k <= n:
            if n % k == 0:
                prime_divisors.add(k)
                while n % k == 0:
                    n //= k
            k += 1
        if n > 1:
            prime_divisors.add(n)
        if any(pow(self.value, self.order // factor, p) == 1
               for factor in prime_divisors):
            raise ValueError("root does not have the *exact* requested order")


@dataclass
class IRPolyInput(IRNode):
    """A first-class runtime coefficient vector; not a fixed Horner polynomial."""
    ring: PolynomialRing | None = None

    def __post_init__(self):
        if self.ring is None or self.ir_field != self.ring.field:
            raise ValueError("polynomial input requires a matching ring and field")
        if self.parents:
            raise ValueError("polynomial input is a leaf node")
        self.num_registers = 0  # abstract value; backend chooses storage


@dataclass
class IRNTT(IRNode):
    """ML-KEM transform semantics, independent of lane count and memory mapping.

    The NTT produces the standard FIPS 203 transformed representation, *not*
    a generic 256-point scalar DFT. Inverse uses FIPS 203 Algorithm 10.
    """
    root: RootOfUnity | None = None
    direction: str = "forward"
    variant: str = "mlkem"

    def __post_init__(self):
        if len(self.parents) != 1 or not isinstance(self.parents[0], IRPolyInput):
            raise ValueError("NTT currently requires one polynomial input")
        inp = self.parents[0]
        if inp.ir_field != self.ir_field or self.root is None or self.root.field != self.ir_field:
            raise ValueError("NTT operand/root/field mismatch")
        if self.direction not in ("forward", "inverse"):
            raise ValueError("NTT direction must be forward or inverse")
        if self.variant != "mlkem":
            raise ValueError("only the ML-KEM transform variant is implemented")
        if (self.ir_field.p != 3329 or self.ir_field.q != 3329
                or inp.ring.degree != 256
                or self.root.order != 256 or self.root.value != 17):
            raise ValueError("ML-KEM requires F_3329, degree 256 and root 17 of order 256")
        self.num_registers = 0  # abstract value, not 256 scalar registers

    @property
    def ring(self) -> PolynomialRing:
        return self.parents[0].ring


def mlkem_program(direction: str = "forward") -> IRProgram:
    """Build an ordinary CMTZ IRProgram containing a typed ML-KEM transform."""
    field = IRField(p=3329, q=3329)
    ring = PolynomialRing(field, 256)
    root = RootOfUnity(field, 256, 17)
    prog = IRProgram(ir_field=field)
    inp = IRPolyInput(name="coefficients", ir_field=field, ring=ring)
    op = IRNTT(name="transformed", ir_field=field, parents=[inp],
               root=root, direction=direction)
    prog.add_node(inp)
    prog.add_node(op)
    return prog
