"""Regression tests for a changed decision record and oversized local trials."""

import asyncio
from collections import deque

import pytest

from experiments.forecast_lab.worlds import generate
from workshop.forecast_trial import digest, evaluate


@pytest.mark.parametrize(
    "change",
    [
        "play",
        "cue",
        "order",
        "checkpoint",
        "withdraw",
        "rewrite",
        "split",
        "during_commit",
    ],
)
def test_input_and_receipt_identity_survive_hooks(change):
    rows, labels, split = generate("cue")
    events = []
    refs = {}

    def load(phase):
        events.append(phase)
        selected = [y for y in labels if y["group"] in split[phase]]
        if phase == "held":
            if change == "play":
                rows[-1]["play"] = rows[-2]["play"]
            elif change == "cue":
                rows[-1]["context"]["cue"] = 0.123
            elif change == "order":
                row = rows[-1]
                row["alternatives"] = dict(reversed(row["alternatives"].items()))
            elif change == "checkpoint":
                refs["receipt"]["training"]["risk"]["changed"] = -1
            elif change == "withdraw":
                refs["frozen"].pop()
            elif change == "rewrite":
                refs["frozen"][0]["predictions"]["risk"] = [90, 90]
                refs["receipt"]["predictions_sha256"] = digest(refs["frozen"])
            elif change == "split":
                split["held"].reverse()
        return selected

    def commit(frozen, receipt):
        refs.update(frozen=frozen, receipt=receipt)
        if change == "during_commit":
            rows[-1]["play"] = "changed"

    with pytest.raises(ValueError, match="changed"):
        evaluate(rows, load, split, commit=commit)
    if change == "during_commit":
        assert events == ["development", "calibration"]


@pytest.mark.parametrize("endpoint,limit", [("teach", 512), ("predict", 262144)])
@pytest.mark.parametrize("has_length", [True, False])
def test_local_app_stops_before_reading_an_oversize_body(endpoint, limit, has_length):
    from workshop.app import app

    path = "/api/forecast/" + endpoint
    headers = [(b"host", b"127.0.0.1"), (b"content-type", b"application/json")]
    if has_length:
        headers.append((b"content-length", str(limit + 2).encode()))
    scope = dict(
        type="http",
        asgi={"version": "3.0", "spec_version": "2.4"},
        method="POST",
        path=path,
        raw_path=path.encode(),
        query_string=b"",
        http_version="1.1",
        scheme="http",
        headers=headers,
        client=("127.0.0.1", 1234),
        server=("127.0.0.1", 80),
    )
    chunks = deque([b" " * limit, b"x", b"y"])
    messages = []

    async def receive():
        if chunks:
            data = chunks.popleft()
            return {"type": "http.request", "body": data, "more_body": bool(chunks)}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    assert messages[0]["status"] == 413
    assert len(chunks) == (3 if has_length else 1)
