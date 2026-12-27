"""The live exercise and CLI must earn the same decisions from the same fitted state."""

from dataclasses import replace
import json
import statistics

import pytest
from fastapi.testclient import TestClient

from workshop import teaching_trial as lab
from workshop import forecast_distill as model
from workshop.app import app

client = TestClient(app)
endpoint = "/api/forecast/teach"
settings = dict(seed=261226, passes=12, share=100)


def test_exercise_identity_and_inspectable_decisions():
    fixed = model.run()
    r = client.post(endpoint, json=settings)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    report = r.json()
    assert report["config"] == dict(schema="teach-early/v1", **settings)
    assert len(set(report["fits"].values())) == 4
    assert report["cost"]["changed"] == {"hard": 13, "soft": 13, "rotated": 13}
    assert report["cost"]["updates_per_student"] == 3072
    for k, p in report["panels"].items():
        assert p["transfer"] == fixed[k]["transfer"]
        assert p["soft_group_wins"] == fixed[k]["soft_group_wins"]
        assert sum(p["changes"].values()) == 384
        assert len(p["samples"]) == 24
        decision = p["decision"]
        assert decision["integrated_gain"] == pytest.approx(
            p["checks"]["hard"]["saved"]
        )
        assert "pieces" not in decision
        for point in decision["points"]:
            t = point["threshold"]

            def total(arm):
                return sum(
                    (1 - row["actual"]) * t
                    if row["estimates"][arm] >= t
                    else row["actual"] * (1 - t)
                    for cells in p["samples"]
                    for row in cells
                )

            assert total("hard") / 384 == point["baseline_cost"]
            assert total("soft") / 384 == point["candidate_cost"]
        assert decision["points"][1]["fixed"] == p["changes"]["improved"]
        assert decision["points"][1]["broken"] == p["changes"]["harmed"]
        for method, average in p["brier"].items():
            if method != "start":
                assert average == fixed[k]["brier"][method]
            recomputed = [
                statistics.mean(
                    (row["estimates"][method] - row["actual"]) ** 2 for row in group
                )
                for group in p["samples"]
            ]
            assert recomputed == pytest.approx(p["by_group"][method], abs=1e-13)
            assert statistics.mean(recomputed) == pytest.approx(average, abs=1e-13)
    assert r.json()["checkpoint"] == lab.run()["checkpoint"]


def test_equal_targets_and_intervention():
    no = lab.run(share=0)
    assert len({no["fits"][x] for x in ("hard", "soft", "rotated")}) == 1
    for panel in no["panels"].values():
        assert not panel["transfer"] and panel["changes"]["same"] == 384
    more = lab.run(share=50)
    assert more["fits"]["hard"] == no["fits"]["hard"]
    assert more["fits"]["soft"] != no["fits"]["soft"]
    one = lab.run(passes=1)
    assert one["fits"]["start"] == no["fits"]["start"]
    assert one["cost"]["updates_per_student"] == 256
    assert one["fits"]["hard"] != no["fits"]["hard"]
    for p, q in zip(
        more["panels"]["stable"]["samples"],
        more["panels"]["reversed"]["samples"],
        strict=True,
    ):
        for a, b in zip(p, q, strict=True):
            assert a["cue"] == -b["cue"] and a["actual"] == b["actual"]
            assert a["estimates"]["late"] == b["estimates"]["late"]
    assert lab.run(seed=10)["fits"]["start"] != no["fits"]["start"]


def test_replacing_every_held_label_cannot_change_checkpoint(monkeypatch):
    start = lab.run()
    generate = model.generate

    def alternate(seed):
        groups = generate(seed)
        for t in range(model.START_TEST, model.GROUPS):
            for i, p in list(groups[str(t)].items()):
                groups[str(t)][i] = replace(p, finish=1 - p.finish, later=-p.later)
        return groups

    monkeypatch.setattr(model, "generate", alternate)
    after = lab.run()
    assert after["checkpoint"] == start["checkpoint"] and after["fits"] == start["fits"]
    assert (
        after["panels"]["stable"]["brier"]["soft"]
        != start["panels"]["stable"]["brier"]["soft"]
    )


@pytest.mark.parametrize(
    "change",
    [
        dict(seed=False),
        dict(seed=-1),
        dict(seed=1e7),
        dict(share=1),
        dict(passes=True),
        dict(seed=1000000),
        dict(passes=33),
        dict(share=[]),
        dict(passes="4"),
        dict(share=100.0),
        dict(answers=[]),
        dict(filename="x"),
    ],
)
def test_settings_only(change):
    assert client.post(endpoint, json={**settings, **change}).status_code == 422


def test_request_bounds_and_origin():
    headers = {"Content-Type": "application/json"}
    raw = json.dumps(settings)
    assert (
        client.post(
            endpoint, headers=headers, content='{"passes":4,' + raw[1:]
        ).status_code
        == 422
    )
    assert client.post(endpoint + "?unsafe=1", json=settings).status_code == 422
    assert (
        client.post(
            endpoint, json={}, headers={"origin": "https://example.invalid"}
        ).status_code
        == 403
    )
    assert (
        client.post(endpoint, headers=headers, content=raw + " " * 600).status_code
        == 413
    )
    assert client.post(endpoint, content=raw).status_code == 415
