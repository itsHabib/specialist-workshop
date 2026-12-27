from itertools import product

import pytest

from experiments.transfer_lab.induce import infer, run


def test_query_resolves_disagreement_without_target_label():
    data = [["ab", "ba"], ["aa", "aa"]]
    report = infer(data, "abcd", ["abc", "abcd", "ab"])
    assert report["status"] == "ask" and report["query"] == "abc"
    assert {r["answer"] for r in report["rivals"]} == {"dcba", "bcda"}
    done = infer(data + [["abc", "cba"]], "abcd", ["abc"])
    assert done["status"] == "consensus" and done["answer"] == "dcba"
    assert done["programs"] > 1


def test_tiny_examples_hide_a_length_twelve_difference():
    for n in range(12):
        for chars in product("ab", repeat=n):
            s = "".join(chars)
            assert s[7::8] == s[7::4]
    assert run(("odd",)*3, "abcdefghijkl") == "h"
    assert run(("odd", "odd", "tail"), "abcdefghijkl") == "hl"
    task = [["a"*n, "a"*(n//8)] for n in range(1, 12)]
    assert infer(task, "abcdefghijkl", ["aaa", "aaaa"])["status"] == "need_new_probe"
    found = infer(task, "abcdefghijkl")
    assert found["status"] == "ask"


def test_contradiction_and_invalid_labels():
    assert infer([["abc", "x"]], "b")["status"] == "contradicted"
    for rows in ([], [["x","y"],["x","z"]], [["b",""]], [["a"]], [["a"*65, ""]]):
        with pytest.raises(ValueError):
            infer(rows, "b")


def test_independent_enumeration():
    def closure(s):
        return (s[::-1], s[1:] + s[:1],
                "".join(c for i,c in enumerate(s) if c not in s[:i]),
                "".join(sorted(s)), "".join(c+c for c in s),
                s[::2], s[1::2], s[1:], s[:-1])

    # Expand the complete output table independently, including duplicate columns.
    layer = [("aba", "ac", "bcada")]
    table = list(layer)
    for _ in range(3):
        layer = [v for row in layer for v in zip(*(closure(x) for x in row))]
        table.extend(layer)
    assert len(table) == 820
    for a, b, _ in table[::17]:
        result = infer([["aba", a], ["ac", b]], "bcada", [])
        expected = [c for x, y, c in table if (x, y) == (a, b)]
        assert result["programs"] == len(expected)
        if len(set(expected)) == 1:
            assert result["answer"] == expected[0]
        else:
            assert result["status"] == "need_new_probe" and "answer" not in result


def test_unrepresented_operation():
    labels = [["dbbaac", "dbac"], ["bbaacc", "bac"]]
    pool = ["aaabbb", "ababba", "bbbaaa"]
    assert infer(labels, "cabacbd", pool)["query"] == "ababba"
    assert infer(labels + [["ababba", "ba"]], "cabacbd", pool)["answer"] == "acbd"
    trap = infer(labels + [["ababba", "ababa"]], "cabacbd", pool)
    assert trap["status"] == "contradicted"


def test_rivals_witness_the_actual_ambiguity():
    result = infer([["ab","ba"], ["aa","aa"]], "abcd", ["aab"])
    assert result["status"] == "need_new_probe"
    assert len({run(r["program"], "aab") for r in result["rivals"]}) == 1
    assert len({run(r["program"], "abcd") for r in result["rivals"]}) == 2


def test_equal_histogram_separates_adjacent_collapse():
    assert infer([["ab"*5, "ab"*5], ["aaaaabbbbb", "ab"]], "ba")["status"] == "contradicted"


def test_unanimity_can_be_wrong():
    labels = [["34", "4"], ["10", "0"]]
    result = infer(labels, "01")
    assert result["programs"] == 133 and result["answer"] == "1"
    check = result["vocabulary_check"]
    even_digits = lambda text: "".join(c for c in text if int(c) % 2 == 0)
    assert check["query"] != "01" and check["required"] != even_digits(check["query"])
    extra = [check["query"], even_digits(check["query"])]
    assert infer(labels + [extra], "01")["status"] == "contradicted"
