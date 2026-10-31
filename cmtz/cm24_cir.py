"""CM24's Reed-Muller-PIR scheme, as a CIRScheme (HPR26 Section 4.4).

Independent of projection_oracle.py's roots-of-unity gate evaluator on
purpose -- this follows the paper's *own* recipe for recasting Cook-Mertz's
algorithm as an instance of catalytic information retrieval, so it can run
through cir.py's generic one_level_retrieve and be compared against HPR26
(hpr26_cir.py) on the same restoration/reconstruction contract.

Recipe (paper, Section 4.4 "The algorithm of Cook and Mertz"):
  - F a prime field with a primitive s-th root of unity omega, s in (2*l, |F|).
  - R = F^l; register 'a' (an l-bit index) embeds as its bit vector in F^l.
  - DetQuery(a, j, mu) := omega^(-j) * a   (mu unused)
  - GetState does nothing: st = None.
  - AnswerAndReconstruct(DB, st, j, x, y) := g(omega^j x, omega^j y) / s,
    where g is the (coordinatewise) multilinear extension of DB.
"""
from __future__ import annotations

import itertools

from .cir import CIRScheme


def find_root_of_unity(p: int, s: int) -> int:
    """Smallest g in [2, p) with order exactly s mod p (s must divide p-1)."""
    assert (p - 1) % s == 0
    factors = set()
    n = s
    k = 2
    while k * k <= n:
        if n % k == 0:
            factors.add(k)
            while n % k == 0:
                n //= k
        k += 1
    if n > 1:
        factors.add(n)
    for g in range(2, p):
        if pow(g, s, p) != 1:
            continue
        if all(pow(g, s // f, p) != 1 for f in factors):
            return g
    raise ValueError(f"no element of order {s} mod {p}")


def bits(a: int, ell: int) -> list[int]:
    return [(a >> k) & 1 for k in range(ell)]


def multilinear_eval(DB: list[list[list[int]]], x: list[int], y: list[int], p: int) -> list[int]:
    """Coordinatewise multilinear extension of DB[r][s] (vector-valued),
    evaluated at field points x, y in F^l (not restricted to {0,1}^l)."""
    ell = len(x)
    n = 1 << ell
    d = len(DB[0][0])
    out = [0] * d
    for r in range(n):
        rb = bits(r, ell)
        wr = 1
        for i in range(ell):
            wr = (wr * (x[i] * rb[i] + (1 - x[i]) * (1 - rb[i]))) % p
        if wr == 0:
            continue
        for s in range(n):
            sb = bits(s, ell)
            ws = 1
            for j in range(ell):
                ws = (ws * (y[j] * sb[j] + (1 - y[j]) * (1 - sb[j]))) % p
            w = (wr * ws) % p
            if w == 0:
                continue
            for k in range(d):
                out[k] = (out[k] + w * DB[r][s][k]) % p
    return out


def cm24_scheme(p: int, ell: int) -> CIRScheme:
    """Build the CM24 CIRScheme over F_p for l-bit labels. Needs an s | (p-1)
    with s > 2*l; picks the largest such divisor of p-1 for a comfortable margin.
    """
    s = max(d for d in range(2 * ell + 1, p) if (p - 1) % d == 0)
    omega = find_root_of_unity(p, s)
    omega_inv = pow(omega, -1, p)
    s_inv = pow(s, -1, p)

    def det_query(idx: int, j: int, mu: int) -> list[int]:
        scalar = pow(omega_inv, j, p)
        return [(scalar * b) % p for b in bits(idx, ell)]

    def get_state(oracle, x, y):
        return None

    def answer_and_reconstruct(DB, st, j, x, y):
        wj = pow(omega, j, p)
        xs = [(wj * xi) % p for xi in x]
        ys = [(wj * yi) % p for yi in y]
        g = multilinear_eval(DB, xs, ys, p)
        return [(s_inv * v) % p for v in g]

    return CIRScheme(
        name=f"CM24(F_{p}, l={ell}, s={s})", m=p, d=ell, s=s,
        det_query=det_query, get_state=get_state, answer_and_reconstruct=answer_and_reconstruct,
    )
