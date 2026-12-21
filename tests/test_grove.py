"""Exercise the hosted page, the offline build and the existing comparison lab."""

import base64
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from workshop import store
from workshop.app import app
from workshop.grove_export import export_grove, render_grove

ROOT = Path(__file__).resolve().parents[1]


def test_hosted_grove_preserves_the_local_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STATE", tmp_path)
    with TestClient(app) as client:
        response = client.get("/grove")
        assert response.status_code == 200
        assert response.text == (ROOT / "static/grove.html").read_text(encoding="utf-8")
        assert "default-src 'self'" in response.headers["content-security-policy"]
        assert "'unsafe-inline'" not in response.headers["content-security-policy"]
        assert 'href="/grove"' in client.get("/").text
        assets = re.findall(r'(?:src|href)="(/static/grove[^"]+)"', response.text)
        assert len(assets) >= 8
        for asset in assets:
            assert client.get(asset).status_code == 200


def test_standalone_cli_pins_the_exact_assets(tmp_path):
    dest = tmp_path / "share" / "Grove.html"
    result = subprocess.run(
        [sys.executable, "-m", "workshop", "grove", "--out", str(dest)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    assert info == {"out_path": str(dest.resolve()), "bytes": dest.stat().st_size}
    html = dest.read_text(encoding="utf-8")
    assert html == render_grove()
    assert "default-src 'none'" in html and "connect-src 'none'" in html
    for text in ("unsafe-inline", "unsafe-eval", "/static/", "<script src=", "https://", "http://"):
        assert text not in html
    blocks = re.findall(r"<(script|style)>(.*?)</\1>", html, re.S)
    assert len(blocks) == 7
    for _, content in blocks:
        digest = base64.b64encode(hashlib.sha256(content.encode()).digest()).decode()
        assert f"'sha256-{digest}'" in html
    with pytest.raises(ValueError):
        export_grove(tmp_path / "data.json")


@pytest.mark.skipif(not shutil.which("node"), reason="Grove runs with JavaScript")
def test_flight_and_learning_contracts():
    scripts = sorted((ROOT / "tests").glob("grove-*.test.cjs"))
    subprocess.run(["node", "--test", *map(str, scripts)], cwd=ROOT, check=True)


@pytest.mark.skipif(not shutil.which("node"), reason="Grove runs with JavaScript")
def test_comparison_data_loads_in_workshop(tmp_path):
    pairs = tmp_path / "pairs.json"
    result = subprocess.run(
        ["node", "experiments/grove.cjs", "--pairs"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    pairs.write_text(result.stdout, encoding="utf-8")
    folder = tmp_path / "lab"
    output = subprocess.run(
        [sys.executable, "-m", "decision_workshop", "lab", "compare", str(pairs), "--out", str(folder)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    report = json.loads(output.stdout)
    assert (report["total"], report["groups"]) == (24, 3)
    assert report["counts"] == {"gain": 0, "loss": 4, "pass": 7, "fail": 13, "unknown": 0}
    assert (folder / "index.html").is_file()
