import doctest
from itertools import combinations, product
from experiments.transfer_lab import threshold as lab


def test_examples():
    assert doctest.testmod(lab).failed == 0


def oracle(mode, w, h):
    starts = [i for i in range(len(h)) if h[i:i + len(w)] == w]
    if mode == "all":
        return len(starts)
    return max(n for n in range(len(starts) + 1)
               if any(all(b-a >= len(w) for a,b in zip(p, p[1:]))
                      for p in combinations(starts, n)))


def test_unknown_threshold():
    for k, mode in product(range(1, 7), lab.MODES):
        rows = []
        for _ in range(12):
            result = lab.learn_threshold(rows, 6)
            if result["status"] != "ambiguous":
                break
            assert not result["recipe"]
            q = result["next"]
            w, h = q["want"], q["have"]
            # Independent greedy construction for the long generated runs.
            count = 0
            while w in h:
                count += 1
                h = h[h.index(w) + (1 if mode == "all" else len(w)):]
            rows.append((w, q["have"], count == k))
        assert result["recipe"] == f"{mode}:eq:{k}"
        for w in ("x", "xy", "xx", "xyx"):
            for n in range(1, 8):
                for symbols in product("xy", repeat=n):
                    h = "".join(symbols)
                    assert lab._predict((result["mode"],result["count"]), w, h) == (oracle(mode,w,h)==k)


def test_twin_three():
    rows = [("a", "aaa", True), ("aa", "aaa", False)]
    assert lab.learn_threshold(rows, 6)["remaining"] == ["all:eq:3", "disjoint:eq:3"]
    assert lab.learn_threshold(rows+[("aa","aaaa",True)], 6)["mode"] == "all"
    assert lab.learn_threshold(rows+[("aa","aaaa",False)], 6)["mode"] == "disjoint"
    assert lab.learn_threshold(rows+[("a","aaaa",True)], 6)["status"] == "contradicted"
