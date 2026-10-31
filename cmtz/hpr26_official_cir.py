"""EXPERIMENTAL: HPR26 fitted to Definition 4.2's exact (sigma, mu, j) oracle
syntax -- the paper's own Section 4.4 "algorithm of Section 3" mapping -- as
opposed to the Theorem-3.5-native 4-argument (sigma, ctrl, gamma) oracle
already verified in hpr26_cir.py (B0).

Still flagged experimental -- this is my own re-derivation of a step the
paper only sketches in one paragraph (page 17), not a transcription of a
worked proof -- but no longer on thin evidence. First pass "passed its own
tests" using the trivial (u == v) matching-vector family, which turned out
to be structurally blind to exactly the bug this derivation risks (confusing
u_a and v_a): a deliberately-broken version (comparing trunc-vs-trunc
instead of the correct cross-slice read) also passed under that family. Only
after switching to padded_matching_vector_family (u != v, see hpr26_cir.py)
and fixing a second bug in the test harness itself (j_star=0 decodes to
all-zero CRT bits, zeroing the target regardless of correctness) did the
sabotage check start failing as it should (19/30 trials). With both fixed:
reconstruction/restoration hold on 20+ random adversarial-mask trials per
prime set, the sabotage check correctly fails most of the time, and it
cross-validates against the independently-derived, structurally different
hpr26_cir.one_level_tree_eval (B0) on the same non-trivial family. That's
real evidence, not just "passed its own tests" -- but it is still only this
session's own derivation and own tests, not checked against the paper's
authors or another independent source.

The trick (not stated explicitly in the paper, worked out from its hints:
"this will require some swaps... that can be reversed", and the all-ones-
server remark). DetQuery always returns the *combined* (u_idx || v_idx)
vector; comparing same-structure halves (trunc-vs-trunc) after adding it
picks up the unwanted u-half contribution. Comparing *across* halves
(tail-of-one-register against trunc-of-the-other, after a whole-register
swap) isolates exactly the v-half's contribution, because the u-half never
enters a cross-slice read. 4 oracle calls, matching Lemma 3.8's original
cost -- a reasonable (not conclusive) sign this is the intended mechanism.
"""
from __future__ import annotations

from .cir import CIRScheme, Oracle
from .hpr26_cir import crt, dot, lex_first_monomial, trivial_matching_vector_family, vec_add


def hpr26_official_scheme(primes: list[int], n: int, mvf=None) -> tuple[CIRScheme, list, list]:
    """CIRScheme for HPR26 fitting Definition 4.2's syntax. Returns (scheme, u, v).

    mvf: optional (u, v) pair; defaults to the trivial family. Pass
    padded_matching_vector_family(m, n) to exercise u != v -- the trivial
    family has u == v exactly, which makes it blind to any bug that
    confuses the two (see hpr26_cir.padded_matching_vector_family).
    """
    m = 1
    for p in primes:
        m *= p
    t = len(primes)
    u, v = mvf if mvf is not None else trivial_matching_vector_family(m, n)
    d = len(u[0])
    uv = [u[i] + v[i] for i in range(n)]            # combined (u_i || v_i), dimension 2d
    s = 1 << (2 * t)
    all1 = s - 1

    def decode(j: int) -> tuple[list[int], list[int]]:
        bits_b = [(j >> (t - 1 - i)) & 1 for i in range(t)]
        bits_c = [(j >> (2 * t - 1 - i)) & 1 for i in range(t)]
        return bits_b, bits_c

    def det_query(idx: int, j: int, mu: int) -> list[int]:
        bits_b, bits_c = decode(j)
        scalar = crt(bits_b, primes) if mu == 0 else crt(bits_c, primes)
        return [(scalar * c) % m for c in uv[idx]]

    def get_state(oracle: Oracle, x0: list[int], y0: list[int]):
        # local-only swaps/reassignments -- see module docstring; the caller's
        # x0, y0 objects are never mutated here, which is fine since get_state
        # is required to leave them unchanged and this way trivially does.
        x, y = y0, x0                                         # swap(x, y)
        tmp1 = dot(x[d:], y[:d], m)                            # <Y2, X1>
        x = oracle(x, gamma=1, sigma=0, mu=0, j=all1)          # x <- Y + (u_a||v_a)
        tmp2 = dot(x[d:], y[:d], m)                            # <Y2+v_a, X1>
        g1 = (tmp2 - tmp1) % m
        x = oracle(x, gamma=-1, sigma=0, mu=0, j=all1)         # undo

        tmp3 = dot(y[d:], x[:d], m)                            # <X2, Y1>
        y = oracle(y, gamma=1, sigma=1, mu=1, j=all1)          # y <- X + (u_b||v_b)
        tmp4 = dot(y[d:], x[:d], m)                            # <X2+v_b, Y1>
        g2 = (tmp4 - tmp3) % m
        y = oracle(y, gamma=-1, sigma=1, mu=1, j=all1)         # undo

        alphas, betas = [], []
        for p in primes:
            alpha, beta = lex_first_monomial(g1, g2, p)
            alphas.append(alpha)
            betas.append(beta)
        alpha_prod = 1
        for alpha in alphas:
            alpha_prod = (alpha_prod * alpha) % m
        return dict(beta_crt=crt(betas, primes), alpha_prod_inv=pow(alpha_prod, -1, m))

    def answer_and_reconstruct(DB, st, j, x, y):
        bits_b, bits_c = decode(j)
        sign = -1 if (sum(bits_b) + sum(bits_c)) % 2 else 1
        coeff = (sign * st["alpha_prod_inv"]) % m
        out = [0] * (2 * d)
        xt, yt = x[:d], y[:d]
        for r in range(n):
            xv = dot(xt, v[r], m)
            for sidx in range(n):
                if (xv * dot(yt, v[sidx], m)) % m == st["beta_crt"]:
                    out = vec_add(out, DB[r][sidx], coeff, m)
        return out

    scheme = CIRScheme(
        name=f"HPR26-official(primes={primes}, n={n})", m=m, d=2 * d, s=s,
        det_query=det_query, get_state=get_state, answer_and_reconstruct=answer_and_reconstruct,
    )
    return scheme, u, v
