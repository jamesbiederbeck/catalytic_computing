"""Tests for hpr26_official_cir.py's re-derived GetState.

Uses padded_matching_vector_family (u != v) throughout, not the trivial
family (u == v identically) -- the trivial family turned out to be blind to
exactly the bug this derivation is most at risk of (confusing u_a and v_a).
Found that the hard way: an earlier version of this file used the trivial
family and j_star=0 (which zeroes the target via CRT(0,...,0)=0, masking
everything), and a deliberately-broken GetState (comparing trunc-vs-trunc
instead of the correct cross-slice read) passed anyway. Fixed here; the same
broken GetState now fails 19/30 random trials, as it should.

Four layers of evidence, weakest to strongest:
  1. Reconstruction/restoration against the generic engine's own contract.
  2. Adversarial boundary masks.
  3. A sabotage check with a non-degenerate j_star and u != v (the fixed
     version of the bug above) -- confirms the harness actually bites now.
  4. Cross-validation against hpr26_cir.one_level_tree_eval (B0, verified
     independently, structurally different oracle shape), on the same
     matching-vector family, computing the same mathematical quantity.
"""
import random

import pytest

from cmtz.cir import CIRScheme, Oracle, one_level_retrieve
from cmtz.hpr26_cir import crt, dot, lex_first_monomial, one_level_tree_eval, padded_matching_vector_family
from cmtz.hpr26_official_cir import hpr26_official_scheme

PRIME_SETS = [[3, 5], [3, 5, 7]]


def moduli(primes):
    m = 1
    for p in primes:
        m *= p
    return m


class TestHPR26OfficialScheme:
    @pytest.mark.parametrize("primes", PRIME_SETS)
    def test_exact_reconstruction_random_masks(self, primes):
        rng = random.Random(777 + sum(primes))
        m = moduli(primes)
        n = 4
        u, v = padded_matching_vector_family(m, n)
        scheme, _, _ = hpr26_official_scheme(primes, n, mvf=(u, v))
        d2 = scheme.d

        for _ in range(20):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            gamma_star = rng.randrange(m)
            # j decodes to (bits_b, bits_c); mu picks which half scales the
            # query. Retry until that half isn't all-zero (CRT(0,...,0)=0
            # would make the target trivially zero and this trial a no-op).
            while True:
                mu_star = rng.randrange(2)
                j_star = rng.randrange(scheme.s)
                target_probe = scheme.det_query(f_table[a][b], j_star, mu_star)
                if any(target_probe):
                    break
            x0 = [rng.randrange(m) for _ in range(d2)]
            y0 = [rng.randrange(m) for _ in range(d2)]
            z0 = [rng.randrange(m) for _ in range(d2)]

            x, y, z, calls = one_level_retrieve(scheme, f_table, a, b, gamma_star, mu_star, j_star, x0, y0, z0)

            assert x == x0, f"x not restored for primes={primes}"
            assert y == y0, f"y not restored for primes={primes}"
            target = scheme.det_query(f_table[a][b], j_star, mu_star)
            assert any(target), "picked a degenerate j_star/target by accident"
            expected = [(z0[k] + gamma_star * target[k]) % m for k in range(d2)]
            assert z == expected, f"wrong reconstruction for primes={primes}"
            assert calls == 4 + 4 * scheme.s  # 4 in get_state + 4 per server in step 3

    def test_adversarial_mask_boundaries(self):
        primes = [3, 5]
        m = moduli(primes)
        n = 4
        u, v = padded_matching_vector_family(m, n)
        scheme, _, _ = hpr26_official_scheme(primes, n, mvf=(u, v))
        d2 = scheme.d
        a, b = 2, 1
        f_table = [[(r + s) % n for s in range(n)] for r in range(n)]

        for x0, y0, z0 in [
            ([0] * d2, [0] * d2, [0] * d2),
            ([m - 1] * d2, [m - 1] * d2, [m - 1] * d2),
        ]:
            x, y, z, _ = one_level_retrieve(scheme, f_table, a, b, 1, 0, 1, x0, y0, z0)
            assert x == x0 and y == y0
            target = scheme.det_query(f_table[a][b], 1, 0)
            expected = [(z0[k] + target[k]) % m for k in range(d2)]
            assert z == expected


class TestSabotageCatchesBugs:
    def test_wrong_cross_slice_is_caught(self):
        """Compare trunc-vs-trunc (the thing that doesn't work -- gives
        <u_a, x_trunc> instead of <v_a, x_trunc>) instead of the correct
        cross-slice read, and confirm reconstruction actually breaks, now
        that u != v and j_star != 0."""
        primes = [3, 5]
        m = moduli(primes)
        n = 4
        u, v = padded_matching_vector_family(m, n)
        good_scheme, _, _ = hpr26_official_scheme(primes, n, mvf=(u, v))
        d = len(u[0])
        all1 = good_scheme.s - 1

        def broken_get_state(oracle: Oracle, x0, y0):
            x, y = y0, x0
            tmp1 = dot(x[:d], y[:d], m)                      # BUG: trunc-vs-trunc, not cross-slice
            x = oracle(x, gamma=1, sigma=0, mu=0, j=all1)
            tmp2 = dot(x[:d], y[:d], m)
            g1 = (tmp2 - tmp1) % m
            x = oracle(x, gamma=-1, sigma=0, mu=0, j=all1)
            tmp3 = dot(y[:d], x[:d], m)
            y = oracle(y, gamma=1, sigma=1, mu=1, j=all1)
            tmp4 = dot(y[:d], x[:d], m)
            g2 = (tmp4 - tmp3) % m
            y = oracle(y, gamma=-1, sigma=1, mu=1, j=all1)
            alphas, betas = [], []
            for p in primes:
                alpha, beta = lex_first_monomial(g1, g2, p)
                alphas.append(alpha); betas.append(beta)
            ap = 1
            for alpha in alphas:
                ap = (ap * alpha) % m
            return dict(beta_crt=crt(betas, primes), alpha_prod_inv=pow(ap, -1, m))

        broken = CIRScheme(
            name="broken", m=good_scheme.m, d=good_scheme.d, s=good_scheme.s,
            det_query=good_scheme.det_query, get_state=broken_get_state,
            answer_and_reconstruct=good_scheme.answer_and_reconstruct,
        )

        rng = random.Random(5)
        mismatches = 0
        trials = 30
        for _ in range(trials):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            gamma_star = rng.randrange(1, m)
            mu_star = rng.randrange(2)
            j_star = rng.randrange(1, good_scheme.s)
            x0 = [rng.randrange(m) for _ in range(2 * d)]
            y0 = [rng.randrange(m) for _ in range(2 * d)]
            z0 = [rng.randrange(m) for _ in range(2 * d)]
            x, y, z, _ = one_level_retrieve(broken, f_table, a, b, gamma_star, mu_star, j_star, x0, y0, z0)
            target = broken.det_query(f_table[a][b], j_star, mu_star)
            expected = [(z0[k] + gamma_star * target[k]) % m for k in range(2 * d)]
            if z != expected:
                mismatches += 1
        assert mismatches > trials // 2, (
            f"the broken (trunc-vs-trunc) GetState should fail most trials, got {mismatches}/{trials}")


class TestCrossValidationAgainstB0:
    """Strongest check: two structurally different implementations (the
    4-argument ctrl-bit oracle from B0 vs. this 3-argument official-syntax
    one) computing the same quantity, on the *same* non-trivial matching-
    vector family, should agree, for many random cases."""

    @pytest.mark.parametrize("primes", PRIME_SETS)
    def test_agrees_with_theorem_3_5_implementation(self, primes):
        rng = random.Random(2026 + sum(primes))
        m = moduli(primes)
        n = 4
        u, v = padded_matching_vector_family(m, n)
        scheme, _, _ = hpr26_official_scheme(primes, n, mvf=(u, v))
        d = len(u[0])
        all1 = scheme.s - 1  # CRT(1,...,1) = 1, so this gives scalar=1 -> matches old's gamma_star directly

        for _ in range(15):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            gamma_star = rng.randrange(1, m)
            x0_trunc = [rng.randrange(m) for _ in range(d)]
            y0_trunc = [rng.randrange(m) for _ in range(d)]
            x0_tail = [rng.randrange(m) for _ in range(d)]     # arbitrary -- must not affect the result
            y0_tail = [rng.randrange(m) for _ in range(d)]
            z0_trunc = [rng.randrange(m) for _ in range(d)]

            # B0 (Theorem 3.5-native, verified): w = u, same gamma_star.
            old_x, old_y, old_z, _ = one_level_tree_eval(
                primes, (u, v), a, b, f_table, u, gamma_star, x0_trunc, y0_trunc, z0_trunc)

            # This module (Definition 4.2 syntax), j*=all-ones so scalar=1.
            new_x, new_y, new_z, _ = one_level_retrieve(
                scheme, f_table, a, b, gamma_star, 0, all1,
                x0_trunc + x0_tail, y0_trunc + y0_tail, z0_trunc + [0] * d)

            assert new_x[:d] == old_x, f"x_trunc diverged from B0 for primes={primes}"
            assert new_y[:d] == old_y, f"y_trunc diverged from B0 for primes={primes}"
            assert new_z[:d] == old_z, f"reconstruction diverged from B0 for primes={primes}"
