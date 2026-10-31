"""B0: independent correctness check for the HPR26 one-level retrieval step.

Checks Theorem 3.5's guarantee directly -- exact reconstruction and exact
restoration -- against an independent direct computation, across many random
choices of the secret indices, the function table, the target vectors, the
scalar, and, critically, the *initial register contents*, which Definition
4.1 requires to be correct for every possible mask, not just random ones.
"""
import itertools
import random

import pytest

from cmtz.hpr26_cir import (
    crt, dot, one_level_tree_eval, padded_matching_vector_family, trivial_matching_vector_family,
)

PRIME_SETS = [[3, 5], [3, 5, 7], [7, 11]]


def moduli(primes):
    m = 1
    for p in primes:
        m *= p
    return m


class TestCRT:
    def test_round_trip(self):
        for primes in PRIME_SETS:
            m = moduli(primes)
            for v in range(m):
                residues = [v % p for p in primes]
                assert crt(residues, primes) == v


class TestTrivialMatchingVectorFamily:
    @pytest.mark.parametrize("primes", PRIME_SETS)
    def test_definition_2_9(self, primes):
        """<u_i, v_j> in {0,1} mod p_k for all i,j,k, and == 1 for every k
        simultaneously iff i == j (Definition 2.9)."""
        m = moduli(primes)
        n = 6
        u, v = trivial_matching_vector_family(m, n)
        for i, j in itertools.product(range(n), repeat=2):
            ip = dot(u[i], v[j], m)
            for p in primes:
                assert ip % p in (0, 1)
            if i == j:
                assert all(ip % p == 1 for p in primes)
            else:
                assert any(ip % p != 1 for p in primes)


class TestOneLevelTreeEval:
    @pytest.mark.parametrize("primes", PRIME_SETS)
    def test_exact_reconstruction_random_masks(self, primes):
        """Success criterion from the B0 plan: exact reconstruction for all
        tested masks and inputs -- random a, b, f, w, gamma*, and especially
        random (adversarial, not just zero) initial register contents."""
        rng = random.Random(1234 + sum(primes))
        m = moduli(primes)
        n, d = 4, 4
        u, v = trivial_matching_vector_family(m, n)

        for _ in range(30):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            w = [[rng.randrange(m) for _ in range(d)] for _ in range(n)]
            gamma_star = rng.randrange(m)
            x0 = [rng.randrange(m) for _ in range(d)]
            y0 = [rng.randrange(m) for _ in range(d)]
            z0 = [rng.randrange(m) for _ in range(d)]

            x, y, z, calls = one_level_tree_eval(primes, (u, v), a, b, f_table, w, gamma_star, x0, y0, z0)

            assert x == x0, f"x register not restored for primes={primes}"
            assert y == y0, f"y register not restored for primes={primes}"
            expected = [(z0[k] + gamma_star * w[f_table[a][b]][k]) % m for k in range(d)]
            assert z == expected, f"wrong reconstruction for primes={primes}"
            t = len(primes)
            assert calls == 4 + 2 ** (t + 1) + 2 ** (2 * t + 1), "oracle call count drifted from 2^O(t)"

    @pytest.mark.parametrize("primes", PRIME_SETS)
    def test_exact_reconstruction_nontrivial_family(self, primes):
        """Same check, but with u != v (the trivial family above has u == v
        identically, which can't catch a bug that confuses the two -- found
        the hard way while deriving hpr26_official_cir.py's GetState, see
        padded_matching_vector_family's docstring)."""
        rng = random.Random(555 + sum(primes))
        m = moduli(primes)
        n = 4
        u, v = padded_matching_vector_family(m, n)
        assert u != v
        d = len(u[0])

        for _ in range(20):
            a, b = rng.randrange(n), rng.randrange(n)
            f_table = [[rng.randrange(n) for _ in range(n)] for _ in range(n)]
            w = [[rng.randrange(m) for _ in range(d)] for _ in range(n)]
            gamma_star = rng.randrange(m)
            x0 = [rng.randrange(m) for _ in range(d)]
            y0 = [rng.randrange(m) for _ in range(d)]
            z0 = [rng.randrange(m) for _ in range(d)]

            x, y, z, _ = one_level_tree_eval(primes, (u, v), a, b, f_table, w, gamma_star, x0, y0, z0)

            assert x == x0 and y == y0, f"not restored for primes={primes}"
            expected = [(z0[k] + gamma_star * w[f_table[a][b]][k]) % m for k in range(d)]
            assert z == expected, f"wrong reconstruction for primes={primes}"

    def test_adversarial_mask_boundaries(self):
        """Definition 4.1 requires correctness for *every* initial mask, not
        just random ones -- check the all-zero and max-residue extremes."""
        primes = [3, 5]
        m = moduli(primes)
        n, d = 4, 4
        u, v = trivial_matching_vector_family(m, n)
        a, b = 2, 1
        f_table = [[(r + s) % n for s in range(n)] for r in range(n)]
        w = [[(i * k + 1) % m for k in range(d)] for i in range(n)]

        for x0, y0, z0 in [
            ([0] * d, [0] * d, [0] * d),
            ([m - 1] * d, [m - 1] * d, [m - 1] * d),
            ([m - 1, 0, m - 1, 0], [0, m - 1, 0, m - 1], [1, 2, 3, 4]),
        ]:
            x, y, z, _ = one_level_tree_eval(primes, (u, v), a, b, f_table, w, 1, x0, y0, z0)
            assert x == x0 and y == y0
            expected = [(z0[k] + w[f_table[a][b]][k]) % m for k in range(d)]
            assert z == expected

    def test_gamma_zero_is_a_noop_on_z(self):
        primes = [3, 5]
        m = moduli(primes)
        n, d = 4, 4
        u, v = trivial_matching_vector_family(m, n)
        f_table = [[0] * n for _ in range(n)]
        w = [[1, 2, 3, 4]] * n
        x0, y0, z0 = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]
        x, y, z, _ = one_level_tree_eval(primes, (u, v), 0, 0, f_table, w, 0, x0, y0, z0)
        assert x == x0 and y == y0 and z == z0
