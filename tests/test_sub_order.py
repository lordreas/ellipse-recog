"""Map-only order of the entries inside a sub-cell (docs/tuple_selectivity.md section 5.1): the read levels place the
best entries exactly where a read capped at K = 2^j looks (positions floor(i n0 / K), the rule of lookup_inplace.cu)."""
import numpy as np

from ellipse_recog.gpu.layout_cache import read_slots


def test_read_levels_match_the_capped_read():
    rng = np.random.default_rng(0)
    for n0 in list(rng.integers(2, 5000, 40)) + [256, 257, 512, 1023, 4096]:
        p = np.arange(n0)
        lev = read_slots(np.full(n0, n0), p)
        for j in range(0, 13):
            K = 1 << j
            if K >= n0:
                break
            read = set((np.arange(K) * n0) // K)
            assert set(p[lev <= j]) == read, (n0, K)


def test_best_ranks_go_to_the_lowest_levels():
    n0 = 1000
    p = np.arange(n0)
    lev = read_slots(np.full(n0, n0), p)
    slot = np.lexsort((p, lev))                  # slot r -> position
    for K in (128, 256, 512):
        assert set(slot[:K]) == set((np.arange(K) * n0) // K)
