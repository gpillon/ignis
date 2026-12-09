"""Writes v1.rtr, beside this file, from the format's text alone (kernel/src/flash_next/routing_trace.h),
independently of the C++ writer and of crates/core's reader (tests/support/routing_record.rs), which
are both held to the file it writes (GitHub #855). The scenario is test_flash_next_routing_trace.cpp's:

    python -I kernel/tests/fixtures/routing_trace/routing_fixture.py

Two lanes on slots 5 and 9, slot 9 prefilled again before round 2, slot 5's position skipping before
round 3. A lookahead is ranked as the prefetch ranks it: by its BF16 value (round to nearest, ties to
even), a NaN read as -inf and -0 as +0, a tie to the lower id. Round 1's first lane holds a NaN at
layer 0; round 3's lane holds, at layer 0, two values of one BF16 bucket (expert 7 above expert 2 in
fp32, ranked after it), and at layer 1 a NaN beside -inf (ranked as -inf, by id).
"""
import math
import os
import struct

L, E, K, W = 3, 8, 2, 4
INF = float('inf')


def ids(n, r, l, k):
    return (n + 2 * r + 3 * l + 5 * k) % 8


def logit(n, r, l, e):
    if (n, r, l, e) == (1, 0, 0, 6):
        return float('nan')
    if (n, r, l, e) == (3, 0, 0, 7):
        return 4.0 + 1.0 / 1024.0
    if (n, r, l) == (3, 0, 1):
        return {0: 4.0, 7: 2.0, 1: float('nan')}.get(e, -INF)
    return float((3 * e + n + r + l) % 5)


def key(v):
    """The ordering key of a logit: its BF16 value, NaN as -inf, -0 as +0, made monotonic."""
    if math.isnan(v):
        v = -INF
    if v == 0.0:
        v = 0.0
    u = struct.unpack('<I', struct.pack('<f', v))[0]
    b = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    return (~b & 0xFFFF) if b & 0x8000 else (b | 0x8000)


def rank(n, r, l):
    if l == L - 1:
        return [-1] * W
    order = sorted(range(E), key=lambda e: (-key(logit(n, r, l, e)), e))
    return [order[i] if i < E else -1 for i in range(W)]


ROWS = [  # round, sequence, position, the lane's row in the round's block
    (0, 0, 10, 0), (0, 1, 3, 1),
    (1, 0, 11, 0), (1, 1, 4, 1),
    (2, 2, 20, 0), (2, 0, 12, 1),
    (3, 3, 14, 0),
]


def main():
    out = bytearray(b'IGRT' + struct.pack('<7I', 1, L, E, K, W, 0, 0))
    for n, seq, pos, r in ROWS:
        out += struct.pack('<3I', n, seq, pos)
        out += struct.pack('<%dh' % (L * K), *[ids(n, r, l, k) for l in range(L) for k in range(K)])
        out += struct.pack('<%dh' % (L * W), *[x for l in range(L) for x in rank(n, r, l)])
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v1.rtr')
    with open(path, 'wb') as f:
        f.write(out)
    print(len(out), 'bytes')
    for n, seq, pos, r in ROWS:
        print(n, seq, pos, [[ids(n, r, l, k) for k in range(K)] for l in range(L)], [rank(n, r, l) for l in range(L)])


if __name__ == '__main__':
    main()
