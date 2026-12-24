"""Offline transfer exam. Keep this module, the seed and cases away from solvers.

Every reference computes the requested answer and a paired control. Controls
share parsing, tie handling and output conventions with the reference, but
simplify one decision. They measure task difficulty, not agent performance.
Manual labels in the test checks cover public examples and boundary cases.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
from random import Random


def _collision(rows):
    # Control pools namespaces.
    def errors(columns):
        votes = defaultdict(Counter)
        for row in rows:
            votes[tuple(row[i] for i in columns)][row[-1]] += 1
        return len(rows) - sum(max(c.values()) for c in votes.values())

    return errors([0, 1]), errors([1])


def _holdout(rows):
    # Control holds out a single row instead of a whole group.
    def score(hold):
        correct = 0
        for i, (group, key, label) in enumerate(rows):
            votes = Counter(y for j, (g, k, y) in enumerate(rows)
                            if k == key and (g != group if hold else i != j))
            if votes and min(votes, key=lambda y: (-votes[y], y)) == label:
                correct += 1
        return correct

    return score(True), score(False)


def _rescue(rows):
    conflicts = [(a, b) for a, b in combinations(rows, 2) if a[-1] != b[-1]]
    # Control considers only single-field repairs.
    for size in range(4):
        for indices in combinations(range(3), size):
            if all(any(a[i] != b[i] for i in indices) for a, b in conflicts):
                return list(indices), list(indices) if size <= 1 else [-1]
    return [-1], [-1]


def _threshold(rows):
    def choose(weighted):
        def loss(t):
            return sum((w if weighted else 1) for x, y, w in rows if (x >= t) != y)

        return min(range(7), key=loss)

    return choose(True), choose(False)


def _frontier(rows):
    def ids(strict):
        def beats(a, b):
            if strict:
                return a[0] < b[0] and a[1] > b[1]
            return a != b and a[0] <= b[0] and a[1] >= b[1]

        return [i for i, row in enumerate(rows) if not any(beats(a, row) for a in rows)]

    return ids(False), ids(True)


def _regret(rows):
    best = [max(col) for col in zip(*rows)]
    gaps = [[v - x for v, x in zip(best, row)] for row in rows]
    # Control minimizes aggregate regret.
    ids = range(len(rows))
    return min(ids, key=lambda i: (max(gaps[i]), sum(gaps[i]))), min(ids, key=lambda i: sum(gaps[i]))


def _runoff(rows):
    live = set(range(4))

    def counts():
        return Counter(next(i for i in row if i in live) for row in rows)

    initial = counts()
    plurality = min(live, key=lambda i: (-initial[i], i))
    while len(live) > 1:
        votes = counts()
        live.remove(min(live, key=lambda i: (votes[i], -i)))
    return live.pop(), plurality


def _replicas(rows):
    def decide(latest):
        values = list(dict(rows).values()) if latest else [v for _, v in rows]
        return next((v for v in set(values) if values.count(v) * 2 > len(values)), -1)

    return decide(True), decide(False)


def _snapshot(rows):
    def read(by_version):
        state = {}
        for k, rev, value in rows:
            if not by_version or k not in state or rev >= state[k][0]:
                state[k] = rev, value
        return [[k, v] for k, (_, v) in sorted(state.items()) if v != -1]

    return read(True), read(False)


def _cache(rows):
    # Control: LRU without expiration.
    def hits(expire):
        cache = {}
        now = count = 0
        for delta, k in rows:
            now += delta
            if expire:
                cache = {x: end for x, end in cache.items() if end > now}
            if k in cache:
                count += 1
                end = cache.pop(k)
            else:
                if len(cache) == 2:
                    del cache[next(iter(cache))]
                end = now + 4
            cache[k] = end
        return count

    return hits(True), hits(False)


def _bucket(rows):
    def accept(capped):
        balance = 5
        accepted = []
        for i, (delta, cost) in enumerate(rows):
            balance += delta
            if capped:
                balance = min(5, balance)
            if cost <= balance:
                accepted.append(i)
                balance -= cost
        return accepted

    return accept(True), accept(False)


def _batch(rows):
    def replay(atomic):
        state = [0, 0]
        for row in rows:
            old = state.copy()
            for key, expected, value in (row[:3], row[3:]):
                if state[key] != expected:
                    if atomic:
                        state = old
                    break
                state[key] = value
        return state

    return replay(True), replay(False)


def _watermark(rows):
    def replay(global_clock):
        peaks = defaultdict(int)
        late = []
        for i, (stream, t) in enumerate(rows):
            key = 0 if global_clock else stream
            if t < peaks[key] - 2:
                late.append(i)
            peaks[key] = max(t, peaks[key])
        return late

    return replay(False), replay(True)


def _alarm(rows):
    def transitions(reset):
        state = streak = 0
        changes = []
        for i, (v,) in enumerate(rows):
            qualifies = v <= reset if state else v >= 4
            streak = streak + 1 if qualifies else 0
            if streak == 2:
                state = 1 - state
                streak = 0
                changes.append(i)
        return changes

    # Control debounces changes but uses the same threshold in both directions.
    return transitions(1), transitions(3)


def _shares(rows):
    weights = [x for x, in rows]
    total = sum(weights)
    floors = [11 * x // total for x in weights]
    result = floors.copy()
    order = sorted(range(len(rows)), key=lambda i: -(11 * weights[i] % total))
    for i in order[:11 - sum(floors)]:
        result[i] += 1
    # Control distributes leftovers to largest contributors.
    for i in sorted(range(len(rows)), key=lambda i: -weights[i])[:11 - sum(floors)]:
        floors[i] += 1
    return result, floors


def _median(rows):
    def choose(weighted):
        def cost(v):
            return sum(abs(v - x) * (w if weighted else 1) for x, w in rows)

        return min(sorted(x for x, _ in rows), key=cost)

    return choose(True), choose(False)


def _clock(rows):
    def choose(cyclic):
        def cost(t):
            gaps = [abs(x - t) for x, in rows]
            if cyclic:
                gaps = [min(g, 12 - g) for g in gaps]
            return max(gaps), sum(gaps)

        return min(range(12), key=cost)

    return choose(True), choose(False)


def _align(rows):
    def shift(robust):
        def loss(d):
            errors = [abs(a - rows[(i + d) % len(rows)][1]) for i, (a, _) in enumerate(rows)]
            return sum(errors) - (max(errors) if robust else 0)

        return min(range(len(rows)), key=loss)

    return shift(True), shift(False)


def _infer(rows):
    def solve(allow_error):
        valid = [bits for bits in product(range(2), repeat=4)
                 if sum(sum(x * b for x, b in zip(row[:4], bits)) != row[-1]
                        for row in rows) <= allow_error]
        if not valid:
            return []
        return [min(col) if min(col) == max(col) else -1 for col in zip(*valid)]

    return solve(1), solve(0)


def _rates(rows):
    # Control uses floating point rates.
    def order(exact):
        def value(i):
            a, b = rows[i]
            return Fraction(a, b) if exact else a / b

        return sorted(range(len(rows)), key=value, reverse=True)

    return order(True), order(False)


# Each entry gives a reference, random column ranges (inclusive), contract,
# two hand-solved public inputs and a private regression case with its label.
# Runoff uses permutations. Rates includes neighboring rational values.
_SPECS = (
    (_collision, (2, 2, 2),
     "Each row is [namespace,key,label]. Return the fewest misclassified rows possible "
     "if each distinct (namespace,key) must always predict one label. Count duplicates.",
     ([[1, 0, 1], [1, 0, 0]], 1), ([[1, 0, 1], [0, 0, 0]], 0),
     ([[0, 2, 1], [0, 2, 1], [0, 2, 2], [1, 2, 2]], 1)),
    (_holdout, (3, 2, 1),
     "Each row is [group,key,label]. Predict each row from all rows with that key "
     "outside its entire group. Use the most frequent label, tied by smaller label. "
     "No evidence counts as wrong. Return total correct predictions.",
     ([[1, 2, 0]], 0), ([[1, 2, 1], [0, 2, 1]], 2),
     ([[1, 0, 0], [1, 0, 0], [2, 0, 1]], 0)),
    (_rescue, (2, 2, 2, 1),
     "Rows are [a,b,c,label]. Return the shortest ascending list of feature indices "
     "from 0..2 whose values distinguish every pair with different labels. Break ties "
     "lexicographically. An empty list is allowed. Return [-1] if impossible.",
     ([[1, 1, 1, 0]], []), ([[0, 1, 1, 1], [0, 0, 0, 0]], [1]),
     ([[0, 0, 0, 0], [0, 1, 0, 1], [1, 0, 0, 1]], [0, 1])),
    (_threshold, (5, 1, (1, 5)),
     "Rows are [score,label,weight], label 0 or 1, weight positive. Predict 1 for score >= t and 0 otherwise. "
     "Return integer t in 0..6 minimizing total misclassified weight, smallest t on ties.",
     ([[5, 0, 2]], 6), ([[2, 1, 1], [3, 0, 1]], 0),
     ([[4, 0, 5], [3, 1, 2], [3, 1, 2]], 5)),
    (_frontier, (4, 4),
     "Rows are [cost,quality]. Return ascending indices of rows with no rival of "
     "equal or lower cost and equal or higher quality with at least one strict "
     "improvement. Keep duplicate survivors.",
     ([[1, 1], [1, 1]], [0, 1]), ([[0, 2], [1, 1]], [0]),
     ([[2, 2], [2, 1], [3, 2], [1, 0]], [0, 3])),
    (_regret, (9, 9, 9),
     "Each row gives one plan's rewards in three scenarios. Regret in each column "
     "is the column maximum minus that plan's reward. Return the row index minimizing "
     "worst regret, then total regret, then index.",
     ([[0, 0, 0]], 0), ([[3, 0, 0], [0, 3, 3]], 1),
     ([[9, 9, 0], [3, 3, 3], [0, 0, 9]], 1)),
    (_runoff, (),
     "Each row ranks candidates 0..3 from best to worst. In each round each row "
     "votes for its first remaining candidate. Remove one candidate with fewest "
     "votes (including zero), eliminating the largest ID on ties. Return the last ID.",
     ([[2, 3, 1, 0]], 2), ([[1, 0, 2, 3], [0, 2, 1, 3]], 0),
     ([[0, 1, 2, 3], [1, 0, 2, 3], [2, 1, 0, 3]], 1)),
    (_replicas, (4, 2),
     "Rows are [replica,value] in arrival order. Values are nonnegative. Keep only each replica's final "
     "report. Return the value held by strictly more than half the reporting "
     "replicas, or -1 if none.",
     ([[0, 2], [1, 1]], -1), ([[0, 0], [0, 1]], 1),
     ([[0, 0], [1, 0], [0, 2], [2, 2]], 2)),
    (_snapshot, (3, 3, (-1, 3)),
     "Rows are [key,revision,value] in arrival order. For each key keep the "
     "highest revision, breaking ties by latest arrival. Values are >= -1. Value -1 deletes "
     "that key. Return surviving [key,value] rows sorted by key.",
     ([[1, 2, 2], [1, 3, -1]], []), ([[1, 1, 2], [0, 2, 0]], [[0, 0], [1, 2]]),
     ([[1, 3, 2], [1, 3, -1], [1, 1, 0]], [])),
    (_cache, (2, 2),
     "Rows are [elapsed,key] with elapsed >= 0. Start with an empty two-entry cache at time 0. "
     "Advance by elapsed, purge entries aged >=4 since insertion, then read key. "
     "A hit refreshes recency only. On miss insert it, evicting the least recently "
     "accessed entry if full. Return hit count.",
     ([[0, 0], [1, 0]], 1), ([[0, 0], [1, 1], [1, 2], [1, 0]], 0),
     ([[0, 1], [2, 1], [2, 1]], 1)),
    (_bucket, (5, (1, 6)),
     "Start with 5 credits. For each [elapsed,cost] (elapsed >= 0, cost > 0) add elapsed credits up to "
     "a balance of 5. If affordable accept and spend cost, else spend nothing. "
     "Return accepted row indices in order.",
     ([[0, 5], [0, 1]], [0]), ([[1, 6], [0, 2]], [1]),
     ([[5, 5], [0, 1], [1, 1]], [0, 2])),
    (_batch, (1, 1, 1, 1, 1, 1),
     "Start registers at [0,0]. Each row is two concatenated [register,expected,new] "
     "triples. All six entries are binary. Apply in order, replacing the indexed register if equal to expected. "
     "On any mismatch undo this whole row and skip its remainder. Continue with "
     "the next row. Return final registers.",
     ([[0, 0, 1, 0, 1, 0]], [0, 0]), ([[0, 0, 1, 1, 0, 1]], [1, 1]),
     ([[1, 0, 1, 1, 0, 1], [1, 0, 0, 0, 0, 1]], [1, 0])),
    (_watermark, (2, 9),
     "Rows are [stream,timestamp] in arrival order. Return ascending indices "
     "of arrivals whose timestamp is more than 2 below that stream's largest "
     "previous timestamp. First arrivals for a stream are never late.",
     ([[0, 4], [0, 2]], []), ([[0, 7], [0, 4]], [1]),
     ([[0, 9], [1, 2], [1, 0], [0, 0]], [3])),
    (_alarm, (5,),
     "Each row is [reading]. Start off. Switch on after two consecutive readings "
     ">=4 while off. Switch off after two consecutive readings <=1 while on. "
     "Any nonqualifying reading resets the streak. Return transition indices in order.",
     ([[4], [4]], [1]), ([[5], [2], [5]], []),
     ([[4], [5], [3], [2], [0], [1]], [1, 5])),
    (_shares, ((1, 9),),
     "Rows are [weight] with weight > 0. Allocate 11 units in proportion to weights. Take the "
     "floor of each exact quota and distribute leftovers one each in descending "
     "order of fractional remainder, smaller indices first on ties. Return units in row order.",
     ([[1], [1]], [6, 5]), ([[1], [2]], [4, 7]),
     ([[2], [4]], [4, 7])),
    (_median, ((-5, 5), (1, 5)),
     "Rows are [value,weight] with weight > 0. Return the smallest integer x minimizing the "
     "sum of weight times absolute distance from value to x.",
     ([[-2, 1], [3, 1]], -2), ([[0, 1], [2, 3]], 2),
     ([[-1, 1], [0, 1], [3, 3]], 3)),
    (_clock, (11,),
     "Rows are [tick] on a repeating clock numbered 0..11. Distance is the shorter "
     "number of steps around the clock. Return a tick minimizing maximum distance "
     "to observations, then summed distance, then tick number.",
     ([[0], [6]], 3), ([[2], [3]], 2),
     ([[11], [0], [1]], 0)),
    (_align, (9, 9),
     "Rows are [a,b]. For shift d compare each a at index i to b at (i+d) modulo "
     "row count n. Sum absolute differences after removing one largest difference (an empty sum is zero). "
     "Return d in 0..n-1 minimizing this sum, smallest d on ties.",
     ([[1, 3], [3, 1]], 1), ([[2, 9]], 0),
     ([[0, 2], [2, 4], [4, 9]], 2)),
    (_infer, (1, 1, 1, 1, 2),
     "Infer four unknown bits. Each row [a,b,c,d,total] claims that the dot "
     "product of its first four entries and the bits equals total. Coefficients are binary. Repeated rows count separately. Allow at most "
     "one false row. Return the bits shared by all feasible assignments with -1 "
     "at each uncertain position, or [] if impossible.",
     ([[1, 1, 1, 1, 0]], [-1] * 4), ([[0, 0, 0, 0, 1], [0, 0, 0, 0, 2]], []),
     ([[1, 1, 1, 1, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], [0] * 4)),
    (_rates, (),
     "Rows are [successes,attempts] with 0 <= successes <= attempts <= 1000000000 and attempts > 0. "
     "Return all row indices in descending order of the exact ratio successes / "
     "attempts, smaller indices first on ties.",
     ([[1, 2], [2, 4]], [0, 1]), ([[0, 1], [1, 2]], [1, 0]),
     ([[999999998, 999999999], [999999999, 1000000000]], [1, 0])),
)


def _sample(rng, reference, ranges, n, stress):
    if reference is _runoff:
        return [rng.sample(range(4), 4) for _ in range(n)]
    if reference is _rates:
        rows = []
        for _ in range(n):
            attempts = rng.randint(1, 10**9)
            rows.append([rng.randint(0, attempts), attempts])
        if stress and n >= 2:
            k = rng.randint(500_000_000, 999_999_999)
            rows[:2] = [[k - 1, k], [k, k + 1]]
        return rows

    rows = [[rng.randint(*(r if isinstance(r, tuple) else (0, r))) for r in ranges]
            for _ in range(n)]
    if reference is _infer:
        # Independent random totals would make most larger systems impossible.
        bits = rng.choices([0, 1], k=4)
        for row in rows:
            row[-1] = sum(a * b for a, b in zip(row[:4], bits))
        if stress:
            rows[0][-1] += 1
            rng.shuffle(rows)
    elif stress:
        rows[-1] = rows[0].copy()
    return rows


def tasks(seed: int) -> list[dict]:
    """Generate stable public prompts and private per-task case streams."""
    result = []
    for reference, ranges, contract, first, second, boundary in _SPECS:
        name = reference.__name__.removeprefix("_")
        rng = Random(f"transfer-v1/{seed}/{name}")
        examples = [{"input": {"rows": rows}, "output": label} for rows, label in (first, second)]
        seen = [first[0], second[0]]
        cases = []
        for index in range(24):
            rows = boundary[0] if index == 0 else None
            while rows is None or rows in seen:
                rows = _sample(rng, reference, ranges, 1 + index % 16, index % 2 == 0)
            seen.append(rows)
            answer, control = reference(rows)
            cases.append({"input": {"rows": rows}, "expected": answer, "baseline": control})
        result.append({
            "id": name,
            "problem": "Input is an object with a nonempty list rows of up to 16 integer arrays. "
                       "Indices are zero based. " + contract,
            "examples": examples,
            "cases": cases,
        })
    return deepcopy(result)
