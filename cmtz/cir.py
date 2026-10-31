"""Generic catalytic information retrieval (CIR), per HPR26 Theorem 4.4.

B1 of the HPR26-adoption review: "introduce retrieval strategies... CM24 and
HPR26 pass equivalent functional and restoration tests." This module holds
the scheme-agnostic part of that -- `one_level_retrieve` implements Theorem
4.4's one-level algorithm *exactly once*, generically over any CIRScheme,
instead of hardcoding one specific retrieval construction the way
hpr26_cir.py's `one_level_tree_eval` does.

Definition 4.2's oracle signature is O_{a,b}(t, sigma, mu, gamma, j) -- only
one extra bit mu besides sigma. CM24 fits that directly (mu unused, below).
HPR26's *own* official realization of this same syntax (the paper's Section
4.4, "The algorithm of Section 3") needs a combined u||v register and a
multi-call trick inside GetState to isolate <x_trunc, v_a> without the
u-half leaking into the result; that derivation was genuinely hard to get
right (see hpr26_official_cir.py's docstring for the full story, including
a first attempt that silently passed its own tests for the wrong reason).
It is now implemented in hpr26_official_cir.py, with cross-validation
against hpr26_cir.py's independently-derived Theorem 3.5 implementation --
but is still flagged experimental there, one level below the confidence of
everything else in this file.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .hpr26_cir import dot, vec_add


@dataclass
class CIRScheme:
    """One retrieval construction, per Definition 4.1/4.2.

    R = Z_m^d throughout (plain mod-m vector arithmetic covers both HPR26's
    Z_m^d and CM24's F^l -- a prime field is just Z_m with m prime).
    """
    name: str
    m: int
    d: int
    s: int                                                        # number of servers, j in range(s)
    det_query: Callable[[int, int, int], list[int]]                # (idx, j, mu) -> R
    get_state: Callable[["Oracle", list[int], list[int]], Any]     # (oracle, x, y) -> state
    answer_and_reconstruct: Callable[[list, Any, int, list[int], list[int]], list[int]]


@dataclass
class Oracle:
    """O_{a,b} from Definition 4.2: t <- t + gamma * DetQuery(c, j, mu), c = a if sigma==0 else b.

    Note the register updated is whatever `t` the caller passes in -- sigma
    only selects which secret index (a or b) feeds DetQuery, it does not by
    itself pin the update to "the x register" or "the y register". The
    generic step-3 loop below happens to always pass sigma=0 with x and
    sigma=1 with y, but a GetState implementation is free to call this with
    any register and any sigma.
    """
    scheme: CIRScheme
    a: int
    b: int
    calls: int = field(default=0)

    def __call__(self, t: list[int], gamma: int, sigma: int, mu: int, j: int) -> list[int]:
        self.calls += 1
        idx = self.a if sigma == 0 else self.b
        delta = self.scheme.det_query(idx, j, mu)
        return vec_add(t, delta, gamma, self.scheme.m)


def one_level_retrieve(
    scheme: CIRScheme, f_table: list[list[int]], a: int, b: int,
    gamma_star: int, mu_star: int, j_star: int,
    x0: list[int], y0: list[int], z0: list[int],
) -> tuple[list[int], list[int], list[int], int]:
    """Theorem 4.4's algorithm, generic over `scheme`. Returns (x, y, z, oracle_calls).

    x, y should come back equal to (x0, y0) (restoration); z should come
    back as z0 + gamma_star * scheme.det_query(f(a,b), j_star, mu_star).
    """
    m = scheme.m
    n = len(f_table)
    # Item 1: the derived database DB[r][s] = gamma_star * DetQuery(f(r,s), j*, mu*).
    DB = [[[(gamma_star * v) % m for v in scheme.det_query(f_table[r][s], j_star, mu_star)]
           for s in range(n)] for r in range(n)]

    oracle = Oracle(scheme, a, b)
    x, y, z = list(x0), list(y0), list(z0)
    st = scheme.get_state(oracle, x, y)

    for j in range(scheme.s):
        x = oracle(x, gamma=1, sigma=0, mu=0, j=j)             # x += DetQuery(a, j, 0)
        y = oracle(y, gamma=1, sigma=1, mu=1, j=j)             # y += DetQuery(b, j, 1)
        contrib = scheme.answer_and_reconstruct(DB, st, j, x, y)
        z = vec_add(z, contrib, 1, m)
        x = oracle(x, gamma=-1, sigma=0, mu=0, j=j)            # restore
        y = oracle(y, gamma=-1, sigma=1, mu=1, j=j)            # restore

    return x, y, z, oracle.calls
