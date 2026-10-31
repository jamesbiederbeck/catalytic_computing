"""B1: CM24 run through the generic CIR engine (cir.py), same restoration
and reconstruction contract as HPR26's Theorem-3.5 test in test_hpr26_cir.py.

Together with test_hpr26_cir.py this is the "equivalent functional and
restoration tests" success criterion for B1 -- two different retrieval
constructions, checked the same way: exact reconstruction against an
independent direct computation, exact restoration, for adversarial initial
register contents, with a deliberate-sabotage check that the tests actually
bite.
"""
import random

import pytest

from cmtz.cir import one_level_retrieve
from cmtz.cm24_cir import cm24_scheme


class TestCM24Scheme:
    def test_field_setup(self):
        scheme = cm24_scheme(p=17, ell=2)
        assert scheme.m == 17 and scheme.d == 2
        assert scheme.s > 2 * 2 and (17 - 1) % scheme.s == 0

    @pytest.mark.parametrize("p,ell", [(17, 2), (97, 3)])
    def test_exact_reconstruction_random_masks(self, p, ell):
        rng = random.Random(42 + p)
        scheme = cm24_scheme(p, ell)
        n = 1 << ell

        for _ in range(20):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            gamma_star = rng.randrange(p)
            mu_star = rng.randrange(2)
            j_star = rng.randrange(scheme.s)
            x0 = [rng.randrange(p) for _ in range(ell)]
            y0 = [rng.randrange(p) for _ in range(ell)]
            z0 = [rng.randrange(p) for _ in range(ell)]

            x, y, z, calls = one_level_retrieve(scheme, f_table, a, b, gamma_star, mu_star, j_star, x0, y0, z0)

            assert x == x0, "x register not restored"
            assert y == y0, "y register not restored"
            target = scheme.det_query(f_table[a][b], j_star, mu_star)
            expected = [(z0[k] + gamma_star * target[k]) % p for k in range(ell)]
            assert z == expected, "wrong reconstruction"
            assert calls == 4 * scheme.s

    def test_adversarial_mask_boundaries(self):
        p, ell = 17, 2
        scheme = cm24_scheme(p, ell)
        n = 1 << ell
        a, b = 2, 1
        f_table = [[(r + s) % n for s in range(n)] for r in range(n)]

        for x0, y0, z0 in [
            ([0] * ell, [0] * ell, [0] * ell),
            ([p - 1] * ell, [p - 1] * ell, [p - 1] * ell),
            ([p - 1, 0], [0, p - 1], [5, 11]),
        ]:
            x, y, z, _ = one_level_retrieve(scheme, f_table, a, b, 1, 0, 0, x0, y0, z0)
            assert x == x0 and y == y0
            target = scheme.det_query(f_table[a][b], 0, 0)
            expected = [(z0[k] + target[k]) % p for k in range(ell)]
            assert z == expected


class TestSabotageCatchesBugs:
    """Confirm the harness actually fails on a broken implementation.

    First attempt was "skip the restore calls in step 3(c)" -- that turned
    out to be a bad sabotage for CM24 specifically: DetQuery(a,j,0) is
    omega^(-j)*a, and summing that over the full server range j=0..s-1 is a
    complete period of a primitive s-th root of unity, which sums to zero.
    So x, y come back to x0, y0 even with the explicit undo removed -- not a
    weak test, a genuine (and kind of pretty) property of this specific
    construction. Sabotaging the reconstruction arithmetic instead (drop the
    1/s normalization) does break it, confirming the harness bites."""

    def test_missing_restore_does_not_break_cm24_by_telescoping(self):
        """Documents the finding above rather than hiding it."""
        import cmtz.cir as cir_mod

        scheme = cm24_scheme(17, 2)
        oracle = cir_mod.Oracle(scheme, a=1, b=2)
        x = [1, 2]
        for j in range(scheme.s):
            x = oracle(x, gamma=1, sigma=0, mu=0, j=j)        # no undo
        assert x == [1, 2], "expected the s-term sum of a primitive root's powers to vanish"

    def test_broken_normalization_is_caught(self):
        import cmtz.cir as cir_mod

        def broken_answer_and_reconstruct(scheme, DB, st, j, x, y):
            wj = pow(9, j, scheme.m)  # reuses cm24_cir's omega=9 for p=17
            from cmtz.cm24_cir import multilinear_eval
            xs = [(wj * xi) % scheme.m for xi in x]
            ys = [(wj * yi) % scheme.m for yi in y]
            return multilinear_eval(DB, xs, ys, scheme.m)  # BUG: missing the 1/s factor

        scheme = cm24_scheme(17, 2)
        broken = cir_mod.CIRScheme(
            name="broken", m=scheme.m, d=scheme.d, s=scheme.s, det_query=scheme.det_query,
            get_state=scheme.get_state,
            answer_and_reconstruct=lambda DB, st, j, x, y: broken_answer_and_reconstruct(scheme, DB, st, j, x, y),
        )
        f_table = [[(r + s) % 4 for s in range(4)] for r in range(4)]
        x0, y0, z0 = [1, 2], [3, 4], [5, 6]
        x, y, z, _ = cir_mod.one_level_retrieve(broken, f_table, 1, 2, 1, 0, 0, x0, y0, z0)
        target = scheme.det_query(f_table[1][2], 0, 0)
        expected = [(z0[k] + target[k]) % scheme.m for k in range(scheme.d)]
        assert z != expected, "sabotaged reconstruction should be wrong, but matched"
