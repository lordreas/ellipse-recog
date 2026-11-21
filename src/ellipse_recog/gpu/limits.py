"""Number formats on the query path that bound the map size (docs/scale_limits.md). No torch: read by the CPU engine.

The values are the ``#define`` of ``cuda/item_math.cuh`` (checked by ``tests/test_limits.py``):

- ``PK_QBITS``, ``PK_MBITS``: the pooled-pair support keys ``support << 40 | (2^40 - 1 - (q << PK_MBITS | m))`` hold
  query objects q < 2^PK_QBITS and map objects m < 2^PK_MBITS (support < 2^23);
- ``CK_EBITS``: the count keys ``(quantised distance, 20 bits) << CK_EBITS | entry`` hold grid entries < 2^CK_EBITS
  (the object ids of the grid are int32, so the map objects are below 2^31 there);
- ``QUAD8_ANCHOR_BITS``: the anchor of the 8-byte map quads (``lookup_inplace.pack4``, ``cpu.engine.pack_quads``).
  A map with more objects keeps its quads in the 16-byte form (four int32; ``quad8_fits``; the user's decision of
  2026-11-21): the same answers, 16 bytes per quad instead of 8.2-8.8.
"""
from __future__ import annotations

PK_QBITS, PK_MBITS, CK_EBITS = 13, 27, 32
QUAD8_ANCHOR_BITS = 25


def check_key_limits(n_query: int | None = None, n_map: int | None = None) -> None:
    """The object numbers that the key fields hold (``PK_QBITS``, ``PK_MBITS``)."""
    if n_query is not None and n_query >= 1 << PK_QBITS:
        raise ValueError(f'{n_query} query objects: the pooled-pair keys hold {1 << PK_QBITS} ({PK_QBITS} bits)')
    if n_map is not None and n_map >= 1 << PK_MBITS:
        raise ValueError(f'{n_map} map objects: the pooled-pair keys hold {1 << PK_MBITS} ({PK_MBITS} bits)')


def quad8_fits(n_objects: int) -> bool:
    """Whether the 8-byte map quads hold a map of ``n_objects`` objects (the 25-bit anchor); else the 16-byte form."""
    return int(n_objects) < 1 << QUAD8_ANCHOR_BITS
