"""The single-file exercise accepts only the built-in replay. It contains its answers."""

import base64
from copy import deepcopy
from hashlib import sha256
import json
import re
import sys

import pytest

from experiments.forecast_lab import view
from experiments.forecast_lab.__main__ import run


@pytest.fixture(scope="module")
def result():
    return run()


def test_offline_content_and_pins(result):
    page = view.render(result)
    assert "default-src 'none'" in page and "<noscript>" in page
    for element in ("script", "style"):
        (contents,) = re.findall(f"<{element}>(.*?)</{element}>", page, re.S)
        stamp = base64.b64encode(sha256(contents.encode()).digest()).decode()
        assert f"{element}-src 'sha256-{stamp}'" in page
        assert not re.search(r"@import|https?://|fetch\(", contents)
    assert "[]/* records */" not in page
    assert all(w["receipt"]["predictions_sha256"] in page for w in result["worlds"])
    assert all(len(w["rows"]) == 192 for w in view._portable(result))


def test_no_private_context_or_altered_rows(result):
    for key in ("notes", "cases", "receipt", "id"):
        trial = deepcopy(result)
        row = trial["worlds"][1]
        if key == "cases":
            row["cases"][4]["outcome"][0] += 1
        elif key == "receipt":
            row[key]["predictions_sha256"] = "0" * 64
        else:
            row[key] = "</script><script>throw 1</script>"
        with pytest.raises(ValueError):
            view.render(trial)


def test_cli_rejects_stale_or_repeated_output(tmp_path, result, monkeypatch):
    source, target = tmp_path / "input", tmp_path / "exercise.html"
    monkeypatch.setattr(sys, "argv", ["view", str(source), "--out", str(target)])
    for text in (
        '{"schema":"x","schema":"x"}',
        '{"schema":"old"}',
        "[]",
        "x" * 2_000_001,
    ):
        source.write_text(text)
        with pytest.raises(SystemExit) as error:
            view.main()
        assert error.value.code == 2 and not target.exists()
    source.write_text(json.dumps(result))
    target.write_text("existing result")
    with pytest.raises(SystemExit) as error:
        view.main()
    assert error.value.code == 2 and target.read_text() == "existing result"
