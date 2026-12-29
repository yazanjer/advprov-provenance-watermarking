"""Provenance payload: 32-bit content identifier protected by a binary BCH code.

Layout of the 64 embedded bits:  [ id (32) | BCH parity (27; BCH over GF(2^6), t = 5) | sync (5) ].
The decoder recovers an identifier only if BCH decoding succeeds (at most 5 bit errors in the
59 protected bits); otherwise the image is reported as "no identifier". The 5 sync bits are a
fixed pattern that is not used for decoding (kept for compatibility with the 64-bit network).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import bchlib
except ImportError:  # pragma: no cover
    bchlib = None

T, M = 5, 6
SYNC = np.array([1, 0, 1, 1, 0], dtype=np.uint8)
_BCH = None


def _bch():
    global _BCH
    if _BCH is None:
        _BCH = bchlib.BCH(t=T, m=M)
        assert _BCH.ecc_bits == 27, _BCH.ecc_bits
    return _BCH


def _bits(b: bytes, n: int) -> np.ndarray:
    return np.unpackbits(np.frombuffer(bytes(b), np.uint8))[:n]


def encode_id(ident: int) -> np.ndarray:
    """Identifier (0 <= id < 2**32) -> 64 bits (uint8)."""
    data = bytearray(int(ident).to_bytes(4, "big"))
    ecc = _bch().encode(data)
    return np.concatenate([_bits(data, 32), _bits(ecc, 27), SYNC]).astype(np.uint8)


def decode_bits(bits: np.ndarray) -> Tuple[Optional[int], int]:
    """64 hard bits -> (identifier or None, corrected error count or -1)."""
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    data = bytearray(np.packbits(bits[:32]).tobytes())
    ecc = bytearray(np.packbits(np.concatenate([bits[32:59], np.zeros(5, np.uint8)])).tobytes())
    b = _bch()
    n = b.decode(data, ecc)
    if n < 0:
        return None, -1
    b.correct(data, ecc)
    return int.from_bytes(bytes(data), "big"), int(n)


def random_ids(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2 ** 32, size=n, dtype=np.uint64)
