"""Reference model of the HPR26 one-level catalytic tree-evaluation step.

Henzinger, Pyne, Ragavan, "Catalytic Tree Evaluation From Matching Vectors"
(arXiv:2602.14320v2). Plain integer arithmetic only: nothing here imports the
compiler, the ISA simulator, or the existing Cook-Mertz machinery in
projection_oracle.py, so it can be checked against the paper's definitions
independently and, later, against an actual recursive TreeEval instantiation.

This is phase B0 from the HPR26-adoption review: prove the retrieval
machinery works for an *arbitrary* initial catalytic-register mask, with an
intentionally simple matching-vector family. It does not attempt the paper's
asymptotic space efficiency (that needs a real matching-vector construction,
e.g. Grolmusz/BBR94 via `search_bank_map`-style search); the trivial
identity-basis family below is valid per Definition 2.9 for any modulus, it
just has dimension d = N instead of d << N.

The one-level algorithm (Theorem 3.5, proof on pp. 10-12). Given:
  - a modulus m = p_1 * ... * p_t, product of distinct odd primes,
  - a matching-vector family {u_x, v_x : x in [N]} over Z_m^d (Definition 2.9),
  - two "secret" indices a, b in [N] baked into the oracle O,
  - three global registers x, y, z in Z_m^d holding arbitrary initial content,
  - the truth table of f: [N] x [N] -> [N], and a target vector table w,
this computes z <- z + gamma* . w[f(a, b)], leaving x and y bit-for-bit
unchanged, using only oracle calls of the form O(gamma, ctrl, sigma) that
each touch one register with one matching vector -- the oracle never reveals
a or b directly, mirroring a PIR server that never learns the query index.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field


def crt(residues: list[int], primes: list[int]) -> int:
    """CRT(v_1, ..., v_t) mod m = prod(primes): the unique v with v == v_i (mod p_i)."""
    m = 1
    for p in primes:
        m *= p
    v = 0
    for r, p in zip(residues, primes):
        m_i = m // p
        v += r * m_i * pow(m_i, -1, p)
    return v % m


def dot(a: list[int], b: list[int], m: int) -> int:
    return sum(x * y for x, y in zip(a, b)) % m


def vec_add(a: list[int], b: list[int], scale: int, m: int) -> list[int]:
    return [(x + scale * y) % m for x, y in zip(a, b)]


def trivial_matching_vector_family(m: int, n: int) -> tuple[list[list[int]], list[list[int]]]:
    """u_i = v_i = e_i (standard basis), dimension d = n.

    <u_i, v_j> = delta_ij in {0, 1} for every modulus, trivially satisfying
    Definition 2.9 for any m -- this is the "intentionally simple, poor
    asymptotic efficiency" family the B0 review step called for. It is not
    the communication-efficient construction (Theorem 2.12) that would make
    the resulting TreeEval algorithm actually space-efficient; that is a
    separate, later experiment once this machinery is proven correct.
    """
    u = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    v = [row[:] for row in u]
    return u, v


def padded_matching_vector_family(m: int, n: int) -> tuple[list[list[int]], list[list[int]]]:
    """A second easy-to-check family, with u != v (unlike the trivial one above).

    v_i = e_i in Z_m^(n+1) (last coordinate always 0); u_i = e_i with the
    last coordinate set to a nonzero constant (i+1). <u_i, v_j> = delta_ij
    still holds exactly as in the trivial family, because v's last
    coordinate is always 0, so u's junk in that coordinate never
    contributes -- but now u_i != v_i, which the trivial family cannot
    exercise (there, u == v identically, so any test using it is blind to
    swapping u for v -- found the hard way while testing
    hpr26_official_cir.py's GetState, where that swap is exactly the thing
    the derivation needs to get right).
    """
    v = [[1 if i == j else 0 for j in range(n + 1)] for i in range(n)]
    u = [[1 if i == j else 0 for j in range(n)] + [(i + 1) % m] for i in range(n)]
    return u, v


@dataclass
class Oracle:
    """O(gamma, ctrl, sigma) from Theorem 3.5: updates x or y by gamma * (u_a/v_a or u_b/v_b).

    Holds the two secret indices a, b and the matching-vector family; never
    exposes a or b to the caller except through this one update interface.
    """
    u: list[list[int]]
    v: list[list[int]]
    a: int
    b: int
    m: int
    calls: int = field(default=0)

    def __call__(self, x: list[int], y: list[int], gamma: int, ctrl: int, sigma: int):
        self.calls += 1
        idx = self.a if sigma == 0 else self.b
        delta = (self.v if ctrl else self.u)[idx]
        if sigma == 0:
            x[:] = vec_add(x, delta, gamma, self.m)
        else:
            y[:] = vec_add(y, delta, gamma, self.m)


def inner_products_via_oracle(oracle: Oracle, x: list[int], y: list[int], m: int) -> tuple[int, int]:
    """Lemma 3.8: compute g1 = <x, v_a>, g2 = <y, v_b> using 4 oracle calls,
    restoring x and y exactly. x, y are mutated in place and end unchanged.
    """
    tmp1 = dot(x, y, m)
    x[:], y[:] = y[:], x[:]                       # global state now (y, x)
    oracle(x, y, gamma=1, ctrl=1, sigma=0)         # x <- x + v_a  (x currently holds old y)
    tmp2 = dot(x, y, m)
    oracle(x, y, gamma=-1, ctrl=1, sigma=0)        # undo
    oracle(x, y, gamma=1, ctrl=1, sigma=1)         # y <- y + v_b  (y currently holds old x)
    tmp3 = dot(x, y, m)
    oracle(x, y, gamma=-1, ctrl=1, sigma=1)        # undo
    x[:], y[:] = y[:], x[:]                        # swap back
    g1 = (tmp2 - tmp1) % m
    g2 = (tmp3 - tmp1) % m
    return g1, g2


def lex_first_monomial(g1: int, g2: int, p: int) -> tuple[int, int]:
    """Lemma 3.7: f(X) = X^(g1g2) - X^((g1+1)g2) - X^(g1(g2+1)) + X^((g1+1)(g2+1)) mod p,
    exponents reduced mod p. Returns (alpha_i, beta_i) of its lexicographically
    first (smallest-exponent) nonzero monomial; alpha_i is in {-2,-1,1,2}.
    """
    e1, e2 = (g1 * g2) % p, ((g1 + 1) * g2) % p
    e3, e4 = (g1 * (g2 + 1)) % p, ((g1 + 1) * (g2 + 1)) % p
    coeffs: dict[int, int] = {}
    for e, s in ((e1, 1), (e2, -1), (e3, -1), (e4, 1)):
        coeffs[e] = coeffs.get(e, 0) + s
    beta = min(e for e, c in coeffs.items() if c != 0)
    return coeffs[beta], beta


def one_level_tree_eval(
    primes: list[int], mvf: tuple[list[list[int]], list[list[int]]],
    a: int, b: int, f_table: list[list[int]], w: list[list[int]],
    gamma_star: int, x0: list[int], y0: list[int], z0: list[int],
) -> tuple[list[int], list[int], list[int]]:
    """Theorem 3.5's algorithm. Returns (x, y, z, oracle_calls); x, y should
    equal (x0, y0) exactly (restoration), and z should equal
    z0 + gamma_star * w[f(a,b)]. oracle_calls is the count of O invocations,
    for checking the paper's 2^O(t) query bound.
    """
    m = 1
    for p in primes:
        m *= p
    u, v = mvf
    n = len(u)
    oracle = Oracle(u, v, a, b, m)
    x, y, z = list(x0), list(y0), list(z0)

    g1, g2 = inner_products_via_oracle(oracle, x, y, m)

    alphas, betas = [], []
    for p in primes:
        alpha, beta = lex_first_monomial(g1, g2, p)
        alphas.append(alpha)
        betas.append(beta)
    beta_crt = crt(betas, primes)
    alpha_prod = 1
    for alpha in alphas:
        alpha_prod = (alpha_prod * alpha) % m
    alpha_prod_inv = pow(alpha_prod, -1, m)

    t = len(primes)
    for bits_b in itertools.product((0, 1), repeat=t):
        gb = crt(list(bits_b), primes)
        oracle(x, y, gamma=gb, ctrl=0, sigma=0)            # x += CRT(b)*u_a
        for bits_c in itertools.product((0, 1), repeat=t):
            gc = crt(list(bits_c), primes)
            oracle(x, y, gamma=gc, ctrl=0, sigma=1)        # y += CRT(c)*u_b

            sign = -1 if (sum(bits_b) + sum(bits_c)) % 2 else 1
            coeff = (gamma_star * sign * alpha_prod_inv) % m
            for r in range(n):
                xv = dot(x, v[r], m)
                for s in range(n):
                    if (xv * dot(y, v[s], m)) % m == beta_crt:
                        idx = f_table[r][s]
                        z = vec_add(z, w[idx], coeff, m)

            oracle(x, y, gamma=-gc % m, ctrl=0, sigma=1)   # restore y
        oracle(x, y, gamma=-gb % m, ctrl=0, sigma=0)       # restore x

    return x, y, z, oracle.calls
