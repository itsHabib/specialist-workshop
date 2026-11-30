"""Tests for Cascade & Edge Workbench endpoints, strict CSP compliance, and UI navigation."""

import re
import threading

from fastapi.testclient import TestClient
import pytest

from workshop import app as module
from workshop import store


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "STATE", tmp_path)
    monkeypatch.setattr(module, "operation_lock", threading.Lock())
    with TestClient(module.app) as instance:
        yield instance


def test_cascade_page_csp_and_navigation(client):
    resp = client.get("/cascade")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert resp.headers["content-security-policy"] == (
        "default-src 'self'; style-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
    )

    html = (store.ROOT / "static" / "cascade.html").read_text(encoding="utf-8")
    # Zero inline <script> blocks (only external src="/static/cascade.js")
    for match in re.finditer(r"<script\b([^>]*)>", html, flags=re.IGNORECASE):
        attrs = match.group(1)
        assert "src=" in attrs, f"Inline <script> not allowed under strict CSP: {match.group(0)}"
    # Zero <style> blocks and zero style="..." attributes
    assert not re.search(r"<style\b", html, flags=re.IGNORECASE)
    assert not re.search(r"\bstyle\s*=", html, flags=re.IGNORECASE)

    # Check navigation links from / and /packages
    index_html = client.get("/").text
    packages_html = client.get("/packages").text
    assert 'href="/cascade"' in index_html
    assert 'href="/cascade"' in packages_html
    assert "RL/GRPO is not implemented" not in packages_html


def test_cascade_presets_and_simulate(client):
    presets_resp = client.get("/api/cascade/presets")
    assert presets_resp.status_code == 200
    data = presets_resp.json()
    assert data["package_id"] == "pcb-clearance-routing"
    assert len(data["actions"]) == 6
    assert len(data["rules"]) >= 5
    assert len(data["presets"]) >= 6

    first = data["presets"][0]
    assert len(first["patch"]) == 16
    assert len(first["patch"][0]) == 16

    sim_resp = client.post(
        "/api/cascade/simulate",
        json={
            "state": first["state"],
            "patch": first["patch"],
            "tier0_min_margin": 0.25,
            "tier1_min_confidence": 0.60,
            "guard_enabled": True,
        },
    )
    assert sim_resp.status_code == 200
    sim = sim_resp.json()
    assert sim["action"] in data["actions"]
    assert sim["tier_used"] in ("guard", "tier0", "tier1", "tier2")
    assert isinstance(sim["masked_actions"], list)
    assert isinstance(sim["repaired"], bool)
    assert isinstance(sim["confidence"], float)
    assert isinstance(sim["margin"], float)
    assert isinstance(sim["latency_ms"], float)
    assert isinstance(sim["diagnostics"], dict)
    assert set(sim["candidate_probabilities"].keys()) == set(data["actions"])
    assert sim["guard_verified"] is True

    # All-masked state -> safe guard abstention
    blocked_state = dict(
        first["state"],
        clearance_north=0.10,
        clearance_south=0.10,
        clearance_east=0.10,
        clearance_west=0.10,
        via_budget=0,
        signal_class="power_rail",
    )
    abstain_resp = client.post(
        "/api/cascade/simulate",
        json={"state": blocked_state, "guard_enabled": True},
    )
    assert abstain_resp.status_code == 200
    abstain = abstain_resp.json()
    assert abstain["action"] == "abstain_no_legal_action"
    assert abstain["tier_used"] == "guard"
    assert abstain["guard_verified"] is True
    assert len(abstain["masked_actions"]) == 6

    # Guard disabled skips pre-masking
    unguarded_resp = client.post(
        "/api/cascade/simulate",
        json={"state": blocked_state, "guard_enabled": False},
    )
    assert unguarded_resp.status_code == 200
    assert unguarded_resp.json()["masked_actions"] == []

    # Invalid patch rejected cleanly
    bad_patch_resp = client.post(
        "/api/cascade/simulate",
        json={"state": first["state"], "patch": [[0.1, 0.2], [0.3, 0.4]]},
    )
    assert bad_patch_resp.status_code == 422


def test_cascade_benchmark_endpoint(client):
    resp = client.post("/api/cascade/benchmark", json={})
    assert resp.status_code == 200
    payload = resp.json()

    bench = payload["benchmark"]
    assert bench["naive_attempt1_pass_rate"] == bench["naive_attempt3_pass_rate"]
    assert bench["naive_violations"] > 0
    assert bench["specialist_attempt3_pass_rate"] >= 0.90
    assert bench["specialist_violations"] == 0
    assert bench["diagnostic_rescue_lift"] > 0.0

    distill = payload["distillation"]
    assert len(payload["rounds"]) == 4
    assert [r["round"] for r in payload["rounds"]] == [0, 1, 2, 3]
    assert distill["monotonic_tier2_shrinkage"] is True
    assert distill["total_violations"] == 0
    assert distill["final_tier2_rate"] <= 0.12


def test_cascade_export_all_targets_under_50kb(client):
    expected_ext = {"js": ".mjs", "c": ".h", "py": ".py"}
    for target, ext in expected_ext.items():
        resp = client.post(
            "/api/cascade/export",
            json={"target": target, "include_patch_extractor": True},
        )
        assert resp.status_code == 200
        out = resp.json()
        assert out["target"] == target
        assert out["filename"].endswith(ext)
        assert out["max_bytes"] == 50000
        assert 0 < out["bytes"] < 50000
        assert out["within_budget"] is True
        assert len(out["code"]) > 500
