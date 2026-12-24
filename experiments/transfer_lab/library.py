"""Tiny, executable counterexamples for agent practice.

Each case compares a tempting shortcut to a repair and an independent check.
The exhaustive checks are deliberately limited to the small examples here.
"""

from collections import Counter
from functools import cache
from itertools import accumulate, combinations, product
from math import inf


def _subsets(items):
    for size in range(len(items) + 1):
        yield from combinations(items, size)


def _row(family, name, problem, data, temptation, baseline, insight, improved,
         check, expected, transfer):
    return dict(id=f"{family}-{name}", family=family, problem=problem, input=data,
                temptation=temptation, baseline=baseline, insight=insight,
                improved=improved, expected=expected, transfer=transfer, check=check)


def _sums():
    problem = "Count nonempty contiguous slices whose sum is k."
    for name, xs, k, trap, why in [
        ("origin", [4, -2, 7], 2, "Start with no earlier totals.",
         "The first two entries need a left boundary before index zero. Seed one zero total."),
        ("repeats", [0, 0, 3], 3, "Remember each earlier total once.",
         "Three distinct boundaries have total zero. Store counts so all three starts survive."),
        ("empty", [2, -2], 0, "Record the new total before querying it.",
         "Each new right boundary then pairs with itself. Query first to exclude empty slices."),
        ("signed", [5, -2, 1], 3, "Discard a start as soon as its sum exceeds k.",
         "The negative entry brings five back to three. Keep earlier totals even after an overshoot."),
        ("overlap", [1, 2, 1], 3, "Reset the running sum after a hit.",
         "The middle entry belongs to both hits. Keep every start available after a match."),
    ]:
        def count(mode):
            seen = Counter() if mode == "origin" else Counter({0: 1})
            hits = 0
            for total in accumulate(xs):
                if mode == "empty":
                    seen[total] += 1
                hits += bool(seen[total-k]) if mode == "repeats" else seen[total-k]
                if mode != "empty":
                    seen[total] += 1
            return hits

        if name == "signed":
            start = bad = total = 0
            for x in xs:
                total += x
                while total > k:
                    total -= xs[start]
                    start += 1
                bad += total == k
        elif name == "overlap":
            total = bad = 0
            for x in xs:
                total += x
                if total == k:
                    bad += 1
                    total = 0
        else:
            bad = count(name)
        exact = sum(sum(xs[i:j]) == k for i, j in combinations(range(len(xs)+1), 2))
        yield _row("prefix", name, problem, dict(xs=xs, k=k), trap, bad,
                   why + " A slice sums to k when its earlier total equals the current total minus k.",
                   count(None), "List all boundary pairs and sum the entries between each pair.", exact,
                   "Reuse for additive differences. Counts alone lose the starts needed to report indices.")


def _budget():
    problem = "Maximize total value within budget. Each [cost, value] entry is available once. Costs and budget are nonnegative integers."
    for name, items, limit, order, trap, why in [
        ("ratio", [[3, 5], [2, 3], [2, 3]], 4, lambda p: -p[1]/p[0],
         "Take the best value per unit first.", "The leftover unit buys nothing. Two lower ratios fit exactly."),
        ("largest", [[5, 8], [3, 5], [2, 4]], 5, lambda p: -p[1],
         "Take the highest value first.", "Two smaller values together beat the largest."),
        ("cheap", [[1, 1], [1, 2], [3, 8]], 3, lambda p: p[0],
         "Buy as many entries as possible.", "Count and value disagree. A single entry wins."),
        ("ties", [[4, 6], [3, 6], [1, 2]], 4, lambda p: -p[1],
         "Take the highest value that fits, breaking ties by input order.", "Equal value at lower cost leaves another option open."),
        ("reuse", [[2, 4], [3, 5]], 4, None,
         "Update budgets from low to high.", "Budget 4 reads the new value at budget 2, using [2, 4] twice. The reported 8 is infeasible."),
    ]:
        def best(descending):
            dp = [0] * (limit + 1)
            for cost, value in items:
                indices = range(cost, limit+1)
                for i in reversed(indices) if descending else indices:
                    dp[i] = max(dp[i], dp[i-cost] + value)
            return dp[limit]

        if order:
            left, bad = limit, 0
            for cost, value in sorted(items, key=order):
                if cost <= left:
                    left -= cost
                    bad += value
        else:
            bad = best(False)
        exact = max(sum(v for _, v in s) for s in _subsets(items) if sum(c for c, _ in s) <= limit)
        yield _row("budget", name, problem, dict(items=items, budget=limit), trap, bad,
                   why + " For each budget compare skip with take. Descending updates read the prior entry's table.",
                   best(True), "Enumerate index subsets and compare feasible totals.", exact,
                   "Use for independent one-use entries with nonnegative integer costs and small nonnegative integer budgets. Unlimited reuse needs different updates.")


def _reach():
    problem = "Return sorted labels reachable from a by zero or more directed edges."
    for name, edges, trap, why in [
        ("order", ["bc", "ab"], "Scan the edges once in listed order.",
         "When b becomes reachable its edge has already passed."),
        ("branch", ["ab", "ac", "bd"], "Follow only the first successor.",
         "Reaching d says nothing about the skipped branch to c."),
        ("direction", ["ab", "cb"], "Treat each edge as reversible.",
         "Meeting b gives no permission to travel back to c."),
        ("cycle", ["ab", "ba", "bc"], "Stop the entire search at the first repeated label.",
         "The return to a closes one branch while another still leads to c."),
        ("isolated", ["bc", "cd"], "Seed only if the start has an outgoing edge.",
         "A zero-step walk already reaches a."),
    ]:
        def explore(mode):
            arcs = edges + [e[::-1] for e in edges] if mode == "direction" else edges
            if mode == "isolated" and not any(u == "a" for u, _ in arcs):
                return []
            seen = {"a"}
            pending = ["a"]
            while pending:
                node = pending.pop()
                for u, v in arcs:
                    if u != node:
                        continue
                    if v in seen:
                        if mode == "cycle":
                            return sorted(seen)
                        continue
                    pending.append(v)
                    seen.add(v)
                    if mode == "branch":
                        break
            return sorted(seen)

        if name == "order":
            seen = {"a"}
            for u, v in edges:
                if u in seen:
                    seen.add(v)
            bad = sorted(seen)
        else:
            bad = explore(name)
        closure = set(edges) | {"aa"}
        for k in sorted(set("a" + "".join(edges))):
            closure |= {u+v for u, x in closure for y, v in closure if x == y == k}
        exact = sorted(v for u, v in closure if u == "a")
        yield _row("reach", name, problem + " Each string lists source then destination.", edges, trap, bad,
                   why + " Queue each newly reached label once and inspect every outgoing edge when it comes off.",
                   explore(None), "Add aa and compose edges through each possible intermediate label.", exact,
                   "Use when future moves depend only on the label. If visits spend a quota, track remaining quota too.")


def _intervals():
    problem = "Choose the most nonoverlapping [start, end) intervals with start < end. Touching is allowed."
    for name, spans, key, trap, why in [
        ("start", [[0, 9], [1, 3], [4, 6]], lambda p: p[0],
         "Choose the earliest start.", "The earliest start consumes the entire useful range."),
        ("short", [[0, 4], [3, 5], [4, 8]], lambda p: p[1]-p[0],
         "Choose the shortest duration.", "The short middle interval conflicts with both neighbors."),
        ("touch", [[1, 2], [2, 3], [3, 4]], lambda p: p[1],
         "Demand a positive gap.", "An excluded end can also be the next included start."),
        ("negative", [[-3, -1], [-2, 2], [0, 3]], lambda p: p[1],
         "Initialize the last end to zero.", "A fabricated lower bound rejects legal negative starts."),
        ("arrival", [[4, 6], [0, 2], [2, 5]], None,
         "Scan in arrival order. Accept the first interval and then only starts at or after the last accepted end.", "An early arrival can belong at the end of the schedule."),
    ]:
        def choose(seq, mode=None):
            end = 0 if mode == "negative" else -inf
            count = 0
            for a, b in seq:
                if a > end or (mode != "touch" and a == end):
                    count += 1
                    end = b
            return count

        if name == "short":
            picked = []
            for a, b in sorted(spans, key=key):
                if all(b <= c or d <= a for c, d in picked):
                    picked.append([a, b])
            bad = len(picked)
        else:
            bad = choose(sorted(spans, key=key) if key else spans, name)
        exact = max(len(s) for s in _subsets(spans)
                    if all(b <= c or d <= a for (a, b), (c, d) in combinations(s, 2)))
        yield _row("interval", name, problem, spans, trap, bad,
                   why + " Replace the first interval in an optimal schedule with the earliest finish. Its successors still fit. Repeat.",
                   choose(sorted(spans, key=lambda p: p[1])), "Check pairwise compatibility in every subset.", exact,
                   "Use for equal positive rewards with all intervals known. Unequal rewards can invalidate the exchange.")


def _paths():
    problem = "Find minimum total cost from a to z. Each entry is [from, to, cost]. Costs are nonnegative."
    for name, edges, trap, why in [
        ("direct", [["a","z",9], ["a","b",2], ["b","z",1]],
         "Return on first discovery of z.", "An expensive direct edge arrives before a cheaper detour."),
        ("visited", [["a","b",7], ["a","c",1], ["c","b",1], ["b","z",2]],
         "Freeze each label as soon as it enters the queue.", "A later route to b improves every continuation through b."),
        ("nearest", [["a","b",1], ["b","z",9], ["a","c",3], ["c","z",2]],
         "Commit to the cheapest outgoing edge.", "The cheap first step forces an expensive second step."),
        ("zero", [["a","z",3], ["a","b",0], ["b","z",1]],
         "Treat a zero cost as an absent edge.", "A free edge still changes which labels you can reach."),
        ("parallel", [["a","b",1], ["a","b",5], ["b","z",1]],
         "Store the last cost for each ordered pair.", "Keeping the last entry hides the cheaper parallel edge."),
    ]:
        def solve(mode):
            arcs = edges
            if mode == "parallel":
                costs = {(u, v): w for u, v, w in edges}
                arcs = [(u, v, w) for (u, v), w in costs.items()]
            dist = {"a": 0}
            done = set()
            while True:
                u = min(dist.keys()-done, key=dist.get)
                if u == "z":
                    return dist[u]
                done.add(u)
                out = [(w, v) for x, v, w in arcs if x == u]
                if mode == "nearest":
                    out = sorted(out)[:1]
                for w, v in out:
                    if (mode == "zero" and not w) or (mode == "visited" and v in dist):
                        continue
                    if mode == "direct" and v == "z":
                        return dist[u]+w
                    dist[v] = min(dist.get(v, inf), dist[u]+w)

        def enumerate_cost(u, seen):
            if u == "z":
                return 0
            return min((w + enumerate_cost(v, seen | {v}) for x, v, w in edges
                        if x == u and v not in seen), default=inf)

        yield _row("path", name, problem, edges, trap, solve(name),
                   why + " Relax all edges and finalize only the least unsettled total. Nonnegative extensions cannot beat it.",
                   solve(None), "Sum each simple route, treating parallel edges as distinct choices.", enumerate_cost("a", {"a"}),
                   "Use for additive nonnegative costs. A negative edge can improve a finalized total.")


def _common():
    problem = "What is the maximum length of a single string obtainable from both inputs by deleting zero or more characters without reordering?"
    for name, a, b, trap, why in [
        ("order", "abc", "cba", "Count shared characters with multiplicity.",
         "Every pair appears in opposite order."),
        ("gaps", "axbxc", "abc", "Require a contiguous match.",
         "Skipping both x characters preserves all three matches."),
        ("greedy", "cab", "abc", "Match each left character as soon as possible.",
         "Taking c first leaves no space for a and b."),
        ("repeat", "abaa", "aaa", "Count distinct common symbols.",
         "Three copies of a can occupy three different positions."),
        ("reuse", "aaa", "ab", "Count every left symbol present anywhere on the right.",
         "All three left matches compete for one right position."),
    ]:
        if name == "order":
            bad = sum((Counter(a) & Counter(b)).values())
        elif name == "gaps":
            bad = max(j-i for i, j in combinations(range(len(a)+1), 2) if a[i:j] in b)
        elif name == "greedy":
            pos = bad = 0
            for c in a:
                i = b.find(c, pos)
                if i >= 0:
                    pos = i+1
                    bad += 1
        elif name == "repeat":
            bad = len(set(a) & set(b))
        else:
            bad = sum(c in b for c in a)

        @cache
        def common(i, j):
            if not i or not j:
                return 0
            if a[i-1] == b[j-1]:
                return 1 + common(i-1, j-1)
            return max(common(i-1, j), common(i, j-1))

        shared = {"".join(s) for s in _subsets(a)} & {"".join(s) for s in _subsets(b)}
        yield _row("subsequence", name, problem, [a, b], trap, bad,
                   why + " Track both prefix lengths. Pair equal ends. Otherwise at least one end must go, so try both deletions.",
                   common(len(a), len(b)), "List all subsequences of each input, including the original and empty strings. Take the maximum length in the intersection.",
                   max(map(len, shared)), "Use for ordered one-to-one matches of equal symbols with unit reward and free gaps. Gap penalties may require tracking open gaps.")


def _matching():
    problem = ("Each string lists allowed labels for one row. Assign at most one label per row "
               "and at most one row per label. Maximize the number assigned.")
    for name, rows, trap, why in [
        ("reserve", ["ab", "a"], "Give each row its first unused label.",
         "Moving the first row to b frees the only option for the second."),
        ("chain", ["ab", "bc", "cd", "a"], "Scan rows and labels in order. At an occupied label, try moving only its owner to a free label.",
         "After assigning a, b, c, freeing a requires three changes in sequence. The spare label is d."),
        ("scarcity", ["ab", "ac", "ac"], "Process rows with fewest options first, keeping input order on ties. Take the first unused label without reassignment.",
         "Every row has two options but only the first can use b. Row sizes hide shared demand."),
        ("union", ["a", "a", "bcd"], "Take the smaller of the row count and distinct label count.",
         "Two rows share a single option. Surplus labels elsewhere cannot help that subset."),
        ("empty", ["", "ba", "b"], "Stop at the first row that cannot be assigned.",
         "One unavoidable miss leaves both remaining labels available."),
    ]:
        def assign(options, depth, stop=False):
            owner = {}

            def move(i, seen, left):
                for label in options[i]:
                    if label in seen:
                        continue
                    seen.add(label)
                    if label not in owner or (left and move(owner[label], seen, left-1)):
                        owner[label] = i
                        return True
                return False

            for i in range(len(options)):
                if not move(i, set(), depth) and stop:
                    break
            return len(owner)

        if name == "union":
            bad = min(len(rows), len(set("".join(rows))))
        else:
            options = sorted(rows, key=len) if name == "scarcity" else rows
            bad = assign(options, int(name == "chain"), name == "empty")

        def search(i, used):
            if i == len(rows):
                return 0
            return max([search(i+1, used)] + [1+search(i+1, used | {c}) for c in set(rows[i])-used])

        yield _row("matching", name, problem, rows, trap, bad,
                   why + " Follow occupied labels back to their owners. Start at an unassigned row. Alternating new and existing assignments along a simple path to a free label lets every previous owner stay assigned while adding one.",
                   assign(rows, len(rows)), "For each row try skipping it and every unused option recursively.", search(0, set()),
                   "Use for one-to-one eligibility. With unequal rewards a longer matching can be worth less.")


def _segments():
    problem = "Can you concatenate reusable, nonempty tokens to form the whole string exactly?"
    for name, text, tokens, trap, why in [
        ("longest", "abc", ["ab", "a", "bc"], "Always take the longest matching prefix.",
         "Taking ab strands c. The shorter a leaves bc."),
        ("shortest", "xxy", ["x", "xxy"], "Take the first shortest matching prefix.",
         "Taking one x leaves xy, too short for xxy, the only token containing y."),
        ("repeat", "abab", ["ab"], "Remove each token after use.",
         "Both halves require the same token."),
        ("coverage", "abcd", ["abc", "cd"], "Accept when token occurrences cover every position.",
         "Both tokens need c. The second must start exactly where the first ends."),
        ("suffix", "pqrs", ["pq", "rs", "qrs"], "Strip the longest matching suffix.",
         "The longest suffix leaves an impossible prefix. A shorter suffix preserves pq."),
    ]:
        if name == "coverage":
            covered = set()
            for i in range(len(text)):
                for token in tokens:
                    if text.startswith(token, i):
                        covered.update(range(i, i+len(token)))
            bad = len(covered) == len(text)
        else:
            rest = text
            choices = sorted(tokens, key=len, reverse=name != "shortest")
            while rest:
                matches = rest.endswith if name == "suffix" else rest.startswith
                token = next((t for t in choices if matches(t)), None)
                if not token:
                    break
                rest = rest[:-len(token)] if name == "suffix" else rest[len(token):]
                if name == "repeat":
                    choices.remove(token)
            bad = not rest
        possible = {0}
        for i in range(len(text)):
            if i in possible:
                possible.update(i+len(t) for t in tokens if text.startswith(t, i))
        exact = False
        for cuts in _subsets(range(1, len(text))):
            points = (0, *cuts, len(text))
            if all(text[a:b] in tokens for a, b in zip(points, points[1:])):
                exact = True
                break
        yield _row("segment", name, problem, dict(text=text, tokens=tokens), trap, bad,
                   why + " Mark every reachable end from zero forward. Equal ends have identical remaining choices.",
                   len(text) in possible, "Try all subsets of internal cuts and check each resulting piece.", exact,
                   "Use if tokens are reusable and order is unrestricted. Otherwise include inventory or prior tokens in state.")


def _maximum():
    problem = "Given a nonempty sequence, find the maximum sum of a nonempty contiguous slice."
    for name, xs, trap, why in [
        ("negative", [-4, -1, -3], "Allow zero as an initial best.",
         "Zero comes from an empty slice. Start with the first entry."),
        ("bridge", [4, -1, 5], "Restart after every negative entry.",
         "The negative entry costs less than the accumulated gain."),
        ("hole", [3, -9, 4], "Sum all positive entries.",
         "The two positives cannot be joined without the larger loss."),
        ("tail", [6, -8, 1], "Return only the best sum ending at the last index.",
         "The winning slice ends before the dip. Track a separate record."),
        ("origin", [-2, 3, 4], "Choose the largest cumulative total from index zero.",
         "The initial loss need never be paid. Allow a fresh start at every entry."),
    ]:
        ending = best = xs[0]
        for x in xs[1:]:
            ending = max(x, ending+x)
            best = max(best, ending)
        if name == "negative":
            bad = max(0, best)
        elif name == "bridge":
            bad = running = 0
            for x in xs:
                running = 0 if x < 0 else running+x
                bad = max(bad, running)
        elif name == "hole":
            bad = sum(x for x in xs if x > 0)
        elif name == "tail":
            bad = ending
        else:
            bad = max(accumulate(xs))
        exact = max(sum(xs[i:j]) for i, j in combinations(range(len(xs)+1), 2))
        yield _row("maximum", name, problem, xs, trap, bad,
                   why + " A maximum-sum slice ending here either starts here or extends a maximum-sum slice ending one index earlier. Keep the best over all ends.",
                   best, "Compute a fresh sum for every nonempty slice.", exact,
                   "Use for unconstrained length. For fixed lengths a rolling sum can subtract the outgoing entry.")


def _questions():
    problem = ("Each equally likely row lists binary answers then a binary target. Ask one question "
               "(a column before the target) and predict from its answer. Maximize correct rows.")
    for name, rows, trap, why in [
        ("balance", ["000", "000", "100", "111"], "Choose the most balanced split.",
         "The rare positive answer to the second question isolates every positive target."),
        ("inverse", ["100", "100", "110", "011", "011"], "Prefer the column that copies the target most often.",
         "The first column is always inverted. Swapping predictions makes it perfect."),
        ("constant", ["000", "000", "000", "010", "011", "011"], "Use the global majority regardless of the answer.",
         "The minority target becomes the majority within the second question's positive branch."),
        ("frequency", ["1000", "1100", "1000", "1011", "0111"], "Ask the question with the most yes answers.",
         "The first column mixes targets. Only the third separates them perfectly."),
        ("duplicates", ["000", "000", "000", "001", "011", "011", "011", "010"], "Collapse identical rows before choosing the question.",
         "Every unique pattern ties after deduplication. Their different frequencies make the second column predictive."),
    ]:
        def score(data, col):
            groups = [Counter(r[-1] for r in data if r[col] == value) for value in "01"]
            return sum(max(g.values(), default=0) for g in groups)

        cols = range(len(rows[0])-1)
        if name == "constant":
            bad = max(Counter(r[-1] for r in rows).values())
        else:
            def proxy(i):
                yes = sum(r[i] == "1" for r in rows)
                if name == "balance":
                    return min(yes, len(rows)-yes)
                if name == "inverse":
                    return sum(r[i] == r[-1] for r in rows)
                if name == "frequency":
                    return yes
                return score(set(rows), i)

            bad = score(rows, max(cols, key=proxy))
        scores = [score(rows, i) for i in cols]
        exact = max(sum(rule[int(r[i])] == r[-1] for r in rows)
                    for i in cols for rule in ("00", "01", "10", "11"))
        yield _row("question", name, problem + " Break question ties left to right.", rows, trap, bad,
                   why + f" Predict each branch's majority independently. This maximizes hits in disjoint groups. Column scores are {scores}.",
                   max(scores), "Try each column with both constant predictions, copying and inverting.", exact,
                   "Use for one equally priced observation and equal error costs. With unequal losses minimize expected loss per branch.")


def _prefix_challenge():
    xs = [1, -1, -1, 1, 0]
    active = [0]
    counts = Counter(active)
    all_counts = Counter(active)
    unrestricted = valid = 0
    for total in accumulate(xs):
        unrestricted += all_counts[total]
        all_counts[total] += 1
        while active and active[-1] > total:
            counts[active.pop()] -= 1
        valid += counts[total]
        active.append(total)
        counts[total] += 1
    exact = sum(sum(xs[i:j]) == 0 and min(accumulate(xs[i:j])) >= 0
                for i, j in combinations(range(len(xs)+1), 2))
    return dict(
        problem="How many nonempty contiguous slices sum to zero and never run below zero when summed from their own start?",
        input=xs, temptation="Count every pair of equal boundary totals.", baseline=unrestricted,
        insight="Once the total dips below a start, every extension still contains that dip. "
                "Pop larger totals from a sorted stack before counting equal starts.",
        improved=valid, expected=exact, check="Resum each slice from zero, checking its minimum running total.",
        transfer="Discard a start permanently only if no future suffix can repair its violation.",
    )


def _budget_challenge():
    items = [[2, 5], [2, 8], [2, 6], [3, 9]]
    limit = 4

    @cache
    def best(n, left, step):
        if n <= 0:
            return 0
        cost, value = items[n-1]
        skip = best(n-1, left, step)
        return skip if cost > left else max(skip, value + best(n-step, left-cost, step))

    exact = max(sum(items[i][1] for i in s) for s in _subsets(range(len(items)))
                if sum(items[i][0] for i in s) <= limit and all(i+1 not in s for i in s))
    return dict(
        problem="Each [cost, value] can be used once. What maximum value fits if consecutive entries cannot both be selected?",
        input=dict(items=items, budget=limit), temptation="On taking an entry, allow every earlier index.",
        baseline=best(len(items), limit, 1),
        insight="The middle pair fits but is forbidden. When taking the last entry, skip its neighbor too. "
                "When skipping the last entry, keep the neighbor available.",
        improved=best(len(items), limit, 2), expected=exact,
        check="Enumerate subsets of indices and reject adjacent indices and excessive total cost.",
        transfer="Skipping one predecessor handles immediate neighbors only. Other conflicts may need explicit state.",
    )


def _reach_challenge():
    edges = ["ab", "ac", "bd", "cd", "de", "ef", "fe"]

    def reachable(arcs):
        seen = {"a"}
        for _ in arcs:
            seen |= {v for u, v in arcs if u in seen}
        return seen

    incoming = Counter(v for _, v in edges)
    bad = {v for v in reachable(edges) if v == "a" or incoming[v] >= 2}
    robust = set.intersection(*(reachable(edges[:i] + edges[i+1:]) for i in range(len(edges))))

    def paths(node, seen):
        yield node, set()
        for i, (u, v) in enumerate(edges):
            if u == node and v not in seen:
                for dest, used in paths(v, seen | {v}):
                    yield dest, used | {i}

    required = {}
    for dest, used in paths("a", {"a"}):
        required.setdefault(dest, used.copy()).intersection_update(used)
    exact = sorted(v for v, common in required.items() if not common)
    return dict(
        problem="Which labels remain reachable from a after every single directed edge deletion? "
                "Each string gives source then destination. Restart each trial. Zero steps are allowed.",
        input=edges, temptation="Keep a and reachable labels with two or more incoming edges.", baseline=sorted(bad),
        insight="The return edge fe needs e to be reached first. Removing de blocks both e and f. "
                "Intersect the sets reached after each separate deletion.",
        improved=sorted(robust), expected=exact,
        check="List simple paths to each label and keep labels with no edge common to all their paths.",
        transfer="This permits a different route per deletion. It cannot certify a single preselected route.",
    )


def _path_challenge():
    edges = [["a", "b", 1], ["b", "e", 1], ["e", "z", 1], ["b", "c", 1],
             ["c", "d", 1], ["d", "b", 1], ["a", "x", 4], ["x", "z", 4]]
    nodes = {v for u, v, _ in edges} | {"a"}
    # Remove repeated (label, parity) states without increasing cost.
    scores = {"a": 0}
    best = inf
    for length in range(1, 2*len(nodes)):
        nxt = {}
        for u, v, w in edges:
            if u in scores:
                nxt[v] = min(nxt.get(v, inf), scores[u]+w)
        scores = nxt
        if length % 2 == 0:
            best = min(best, scores.get("z", inf))

    def walks(path, cost, ceiling=inf):
        if path[-1] == "z":
            return cost if len(path) % 2 else inf
        return min((walks(path+v, cost+w, ceiling) for u, v, w in edges
                    if path[-1] == u and cost+w <= ceiling and (ceiling < inf or v not in path)),
                   default=inf)

    bad = walks("a", 0)
    # The simple route is a feasible upper bound and all example costs are positive.
    exact = walks("a", 0, bad)
    return dict(
        problem="What is the minimum cost from a to z using an even number of directed edges? "
                "Entries are [from, to, cost]. You may revisit labels.",
        input=edges, temptation="Consider only simple routes with an even edge count.", baseline=bad,
        insight="The cycle b-c-d-b changes parity. Track minimum costs at each exact length. "
                "With n labels there are 2n label and parity pairs. A repeated pair permits removing an even cycle.",
        improved=best, expected=exact,
        check="Enumerate walks costing at most the best even simple route. Compare even arrivals.",
        transfer="Dropping a repeated state is safe here because cycle costs are nonnegative.",
    )


def _question_challenge():
    rows = ["0000", "0101", "0010", "1100", "1111"]
    cols = range(3)

    def branches(group, col):
        return [[r for r in group if r[col] == value] for value in "01"]

    def hits(group, col):
        return sum(max(Counter(r[-1] for r in part).values(), default=0)
                   for part in branches(group, col))

    def lookahead(first):
        return sum(max(hits(group, j) for j in cols if j != first)
                   for group in branches(rows, first))

    greedy = max(cols, key=lambda i: hits(rows, i))
    # Enumerate decision trees, including all 16 ways to label the four leaves.
    exact = 0
    for first in cols:
        choices = [i for i in cols if i != first]
        for left, right in product(choices, repeat=2):
            leaves = [2*int(r[first]) + int(r[left if r[first] == "0" else right]) for r in rows]
            for rule in product("01", repeat=4):
                exact = max(exact, sum(rule[i] == r[-1] for i, r in zip(leaves, rows)))
    return dict(
        problem="Each equally likely row gives three binary answers then a target. Ask two distinct questions. "
                "Choose the second after seeing the first answer. How many rows can you predict correctly?",
        input=rows, temptation="Choose the best single question first, then optimize each branch.",
        baseline=lookahead(greedy),
        insight="The first column tells you which answer to copy. On zero copy the second, on one copy the third. "
                "Score each possible first question by summing its branches' best final scores.",
        improved=max(map(lookahead, cols)), expected=exact,
        check="Enumerate the first question, both second questions and every prediction for the four answer pairs.",
        transfer="Use only when the next question may depend on the previous answer. A fixed pair cannot do that.",
    )


def lessons():
    """Return fresh practice material, with all outcomes computed on demand."""
    families = (_sums, _budget, _reach, _intervals, _paths, _common, _matching,
                _segments, _maximum, _questions)
    followups = {
        "prefix-empty": _prefix_challenge,
        "budget-reuse": _budget_challenge,
        "reach-cycle": _reach_challenge,
        "path-visited": _path_challenge,
        "question-balance": _question_challenge,
    }
    rows = [row for family in families for row in family()]
    for row in rows:
        if row["id"] in followups:
            row["followup"] = followups[row["id"]]()
    return rows
