# Which articles has the reader bookmarked?

A reader opens a page with 16 articles. They have 512 bookmarks. The app needs to mark the saved articles. Both lists contain sorted, distinct IDs. Searching for each article separately works. So does walking the two lists together. Which takes less work?

Start with the number of ID comparisons. The two algorithms must return exactly the same articles as a set intersection. You'll measure both, fit a rule, add new cases, then see why one extra input and a simple formula matter. If you care about speed, also time the whole request. In this trial the fastest program used **more** comparisons on ordinary lists than the starting rule.

## Run the experiment

Use a fresh folder for downloads. Copy [bookmarks.py](bookmarks.py) and [timing.py](timing.py) there. Start [Workshop](../../docs/IMPROVE.md) separately. From your download folder, make the training data.

```sh
python3 -BIS bookmarks.py train > train.csv
```

1. Choose **Import**. Set the decision name to `Which search finds bookmarked articles with less work?` and the unit to `comparisons saved`. Paste the contents of `train.csv`. Each row records negative counts so a smaller cost has a larger score. Leave the 48 withheld alternatives blank.
2. Choose **Compare rules** with the default six settings and turn on **Keep original outside measured ranges**. Freeze the recommendation. In this run all three versions selected **Deeper tree**. Only now generate the check in the next command. Paste it into the check screen, run it, and save the Python export as `v1.py`.

```sh
python3 -BIS bookmarks.py check > check.csv
```

3. Run the exported program on new requests. Use **Bring back observations** to paste the JSON lines. Freeze another recommendation with the same settings. Then generate `check2.csv`, check and save as `v2.py`. A tie is a useful result.

```sh
python3 -BIS bookmarks.py later --rule v1.py > later.jsonl
# After freezing the second version
python3 -BIS bookmarks.py check2 > check2.csv
```

4. Inspect the conflicting examples. Two pages of the same size can end at different places in the saved list. Try **Add an input** and paste `inputs.csv` below. The new column estimates how much of the list a merge must walk. It uses the last requested ID, the two saved endpoints and the list length. All are known before searching. Freeze the third version before generating `check3.csv`.

```sh
python3 -BIS bookmarks.py inputs > inputs.csv
# After freezing the third version
python3 -BIS bookmarks.py check3 > check3.csv
```

5. Check the third version. Use **Compare another strategy**, name it `Scan estimate`, and paste `estimate.csv` from the next command. This file contains choices only. The check stays unchanged. **Download ZIP** and unzip it beside the script. Make sure `decision.py` is the third version. Only run Python files you trust.

```sh
python3 -BIS bookmarks.py estimate > estimate.csv
# Run after unzipping
python3 -BIS replay.py
python3 -BIS bookmarks.py
python3 -BIS bookmarks.py audit
```

## What the decision uses

The original rule picks binary search if `m * n.bit_length() <= n + m`, where `m` is the requested count and `n` is the saved count. Otherwise it picks the merge. This approximates search work from list sizes alone. The simpler challenger replaces `n` on the right with the estimated prefix length. It assumes an even spread of IDs. It can be wrong.

Each synthetic reader makes four requests for 4, 16, 48 and 128 articles, either from one page or a scattered selection. A panel contains 12 readers. Readers never cross splits. One alternative per training reader is withheld deterministically. The generator executes both searches to verify correctness, then hides the selected observation. No check rows are included in training. Every fresh check includes 60 readers with 64, 192 or 512 bookmarks and 60 with 1,024, 1,536 or 2,048. The larger lists are outside the fitted ranges.

## What happened

The first 192 training requests produced a gain of 5,098 comparisons over the original on a fresh 480. After adding 192 more training requests the next check saved 3,716. Those totals cover different cases. On the **same** second check, the first and second versions made identical choices. More examples had left six conflicting input patterns. Two pages with 16 articles and 512 bookmarks took 63 and 422 comparisons respectively to merge.

The third version used the same 384 training requests and the same measured outcomes with just one new input. Here are the raw costs on identical requests. Lower is better.

| Requests | Original | Version 2 | Version 3 | Scan estimate |
| --- | ---: | ---: | ---: | ---: |
| Third check, 480 | 303,470 | 300,212 | 299,198 | **280,440** |
| Another 6,144 ordinary | 2,089,794 | 2,016,774 | 1,996,966 | **1,990,578** |
| Another 6,144 longer | 5,641,412 | 5,641,412 | 5,641,412 | **5,105,728** |

On the third check, dropping any single reader still left at least 780 comparisons saved over version 2. The scan estimate beat version 3 by 18,758 on those same requests. It won 26, lost 6 and tied 448. The long-list test is especially instructive. Version 3 used the original choice every time, as requested. The simple estimate could still find improvements there.

The audit command runs the later groups for the supplied version. To rerun the version 2 column on the same inputs as version 3, use `audit(program, 812, False, 128)` and `audit(program, 940, True, 128)` with `program = runpy.run_path("v2.py")`. The default audit for the earlier version uses its own earlier groups. The generator uses Python's seeded random sampling. Results above used CPython 3.14.6.

## What to use if time matters

Counts omit computing inputs, deciding and constructing the answer. In a separate local test on sorted lists the standard library's `bisect_left` finished first in all 16 paired rounds on each workload, including after a faster export. It remembers the previous lower bound because the requested IDs are sorted.

```python
from bisect import bisect_left

def saved_articles(saved, requested):
    hits = []
    lo = 0
    for article in requested:
        lo = bisect_left(saved, article, lo)
        if lo == len(saved):
            break
        if saved[lo] == article:
            hits.append(article)
            lo += 1
    return hits
```

For this use case, start there. To repeat the speed comparison with your trusted version 3 export next to both scripts, choose a new directory for results.

```sh
python3 -BIS timing.py measurements
```

The script checks every answer against sorted set intersection before and after timing. It uses 384 ordinary and 384 longer requests, then runs 16 rounds per method with balanced order. Decision inputs, the rule itself and constructing the answer count toward time. Sorting, startup and preparing a saved index are excluded. Each lookup starts with just the two sorted lists and the source label. Inspect `measurements/summary.json`, `requests.csv` and `blocks.csv`. Exact times depend on your computer and other running processes.

Measure again on your own requests. The synthetic trial establishes neither production speed nor a general advantage for learning. It tests whether the owner can spot a better alternative, keep the earlier versions and take the evidence away.
