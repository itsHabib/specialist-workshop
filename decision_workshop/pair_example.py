"""Replay two search rules. Run this file alone to print synthetic paired evidence."""

import json


def _replay(replies, *, latest_only):
    """Both queries are in flight. A failed reply leaves the display untouched."""
    showing = None
    checks, notes = [], []
    for ms, (query, success) in zip((80, 120), replies):
        if success and (not latest_only or query == "team"):
            showing = query
        screen = {
            None: "Screen says “Waiting for team”",
            "tea": "Screen shows tea (earlier search)",
            "team": "Screen shows team",
        }[showing]
        notes.append(f"{ms} ms · “{query}” {'loaded' if success else 'failed'}. {screen}.")

        # Waiting is useful only while team is pending. At the deadline the
        # earlier list is an acceptable fallback only if team failed.
        if ms == 80:
            checks.append(query == "tea" or showing == "team")
        else:
            target = "team" if ("team", True) in replies else "tea"
            checks.append(showing == target)

    if len(replies) == 1:
        checks.append(None)
        notes.append("Recording stopped before the 120 ms screen check.")
    return {"checks": checks, "notes": notes}


def _case(name, group, *replies):
    events = [
        f"{ms} ms {query} {'ok' if success else 'error'}"
        for ms, (query, success) in zip((80, 120), replies)
    ]
    fingerprint = "tea then team | " + " | ".join(events)
    return {
        "id": name,
        "group": group,
        "baseline": {"input": fingerprint, **_replay(replies, latest_only=False)},
        "candidate": {"input": fingerprint, **_replay(replies, latest_only=True)},
    }


def example():
    """Vary reply order, server errors and how much of the screen was recorded."""
    tea, team = ("tea", True), ("team", True)
    tea_error, team_error = ("tea", False), ("team", False)
    return {
        "goal": (
            "After you type “tea” then “team”, which rule avoids a wrong click? "
            "In this simulation, show team by 120 ms or, if it fails, tea marked as an earlier search."
        ),
        "baseline": "Show every successful reply",
        "candidate": "Show only the latest query's reply",
        "stages": ["80 ms · Show team or await its reply", "120 ms · Show the best available list"],
        "cases": [
            _case("team-first", "Both loaded", team, tea),
            _case("tea-first", "Both loaded", tea, team),
            _case("team-failed", "Search errors", tea, team_error),
            _case("both-failed", "Search errors", team_error, tea_error),
            _case("recording-ended", "Partial recording", team),
        ],
    }


if __name__ == "__main__":
    print(json.dumps(example(), indent=2, ensure_ascii=False))
