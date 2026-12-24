"""Tiny, executable counterexamples for agent practice.

Each case compares a tempting shortcut to a repair and an independent check.
The exhaustive checks are deliberately limited to the small examples here.
"""

from collections import Counter
from functools import cache
from itertools import accumulate, combinations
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
         "Each boundary then pairs with itself. Query first to exclude empty slices."),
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
    problem = "Maximize total value within budget. Each [cost, value] entry is available once."
    for name, items, limit, order, trap, why in [
        ("ratio", [[3, 5], [2, 3], [2, 3]], 4, lambda p: -p[1]/p[0],
         "Take the best value per unit first.", "The leftover unit buys nothing. Two lower ratios fit exactly."),
        ("largest", [[5, 8], [3, 5], [2, 4]], 5, lambda p: -p[1],
         "Take the highest value first.", "Two smaller values together beat the largest."),
        ("cheap", [[1, 1], [1, 2], [3, 8]], 3, lambda p: p[0],
         "Buy as many entries as possible.", "Count and value disagree. A single entry wins."),
        ("ties", [[4, 6], [3, 6], [1, 2]], 4, lambda p: -p[1],
         "Break value ties by input order.", "Equal value at lower cost leaves another option open."),
        ("reuse", [[2, 4], [3, 5]], 4, None,
         "Update budgets from low to high.", "The second update reuses the same entry from the first update."),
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
                   "Use for independent one-use entries with small integer budgets. Unlimited reuse needs different updates.")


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
    problem = "Choose the most nonoverlapping [start, end) intervals. Touching is allowed."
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
         "Append compatible intervals in arrival order.", "An early arrival can belong at the end of the schedule."),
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
                   why + " Swap the first choice for the earliest finish. Every later interval still fits. Repeat.",
                   choose(sorted(spans, key=lambda p: p[1])), "Check pairwise compatibility in every subset.", exact,
                   "Use for equal rewards with all intervals known. Different rewards break the exchange argument.")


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
         "Store the last cost for each ordered pair.", "The second entry hides the cheaper parallel edge."),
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
                   solve(None), "List all simple routes and sum each route separately.", enumerate_cost("a", {"a"}),
                   "Use for additive nonnegative costs. A negative edge can improve a finalized total.")


def _common():
    problem = "Find the longest length obtainable from both strings by deleting characters without reordering."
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
                   common(len(a), len(b)), "Intersect all strings produced by deletion and take the longest length.",
                   max(map(len, shared)), "Use for ordered matches with free gaps. Gap penalties may require tracking open gaps.")


def _matching():
    problem = ("Each string lists allowed labels for one row. Assign at most one label per row "
               "and at most one row per label. Maximize the number assigned.")
    for name, rows, trap, why in [
        ("reserve", ["ab", "a"], "Give each row its first unused label.",
         "Moving the first row to b frees the only option for the second."),
        ("chain", ["ab", "bc", "cd", "a"], "Permit only a single earlier row to move.",
         "Freeing a requires three changes in sequence. The spare label is d."),
        ("scarcity", ["ab", "ac", "ac"], "Process rows with fewest options first, keeping input order on ties.",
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
                   why + " Follow occupied labels back to their owners. A chain ending at a free label adds one assignment without losing any.",
                   assign(rows, len(rows)), "For each row try skipping it and every unused option recursively.", search(0, set()),
                   "Use for one-to-one eligibility. With unequal rewards a longer matching can be worth less.")


def _segments():
    problem = "Can you concatenate reusable, nonempty tokens to form the whole string exactly?"
    for name, text, tokens, trap, why in [
        ("longest", "abc", ["ab", "a", "bc"], "Always take the longest matching prefix.",
         "Taking ab strands c. The shorter a leaves bc."),
        ("shortest", "xxy", ["x", "xxy"], "Take the first shortest matching prefix.",
         "Consuming one x destroys the only token containing y."),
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
    problem = "Find the maximum sum of a nonempty contiguous slice."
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
                   why + " A slice ending here either starts here or extends the best previous ending. Keep the best over all ends.",
                   best, "Compute a fresh sum for every nonempty slice.", exact,
                   "Use for unconstrained length. Fixed lengths require tracking the outgoing entry.")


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


def lessons():
    """Return fresh practice material, with all outcomes computed on demand."""
    families = (_sums, _budget, _reach, _intervals, _paths, _common, _matching,
                _segments, _maximum, _questions)
    return [row for family in families for row in family()]
