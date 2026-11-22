#!/usr/bin/env python3
"""np2_kfix.py: upstream's np2_container.py with ONE change: the bits-back capacity K is capped at len(stream B) - 2.

Upstream's writer sets K = capacity of the permutation groups (~22 KB) and dies with "stream B too short for K" when the
tensors after the last permuted one code to fewer bytes than that (strong size terms, slot 04 arm l3x20). The header
stores K, and the C++ reader (weights_io_compressed.cpp LoadId, lines ~478-525) folds the permutation digits into the
carried number x and takes its K low bytes as the head of stream B; with a smaller K the writer's carried number is
smaller, the digits encode it exactly, and the reader recovers the same K bytes. Nothing else changes: when B is long
enough (every container so far) the output is byte-identical to upstream's. Usage: as np2_container.py.
NOT verified with the C++ engine's loader yet (only with the Python reader that np2_container.py runs after writing).
"""
import os
import sys

T3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_TRAIN"], "3_train")
sys.path.insert(0, os.path.join(T3, "export", "np2"))
import np2_container as npc  # noqa: E402

_last = {"len": None}
_finish = npc.wc.BinEncoder.finish


def finish(self, *a, **k):
    out = _finish(self, *a, **k)
    _last["len"] = len(out)
    return out


npc.wc.BinEncoder.finish = finish
_cap = npc.capacity_bytes


def capacity_bytes(gs):
    K = _cap(gs)
    lb = _last["len"]          # encode_np finishes stream B right before it asks for the capacity
    if lb is not None and lb < K + 2:
        print("np2_kfix: stream B %d B < capacity %d + 2: K capped at %d" % (lb, K, lb - 2), file=sys.stderr, flush=True)
        K = lb - 2
    return K


npc.capacity_bytes = capacity_bytes
if __name__ == "__main__":
    npc.main()
