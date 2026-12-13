"""Replay optional JSONL observations before adding any of them to training."""

from copy import deepcopy
from io import StringIO
import json

from . import check, contracts, lab, measure, portable


_MAX_BYTES = 4_000_000
_DECISION_FIELDS = ("action", "proposed", "reasons")


def _read(project, model, text, experiment):
    if not isinstance(text, str) or not text:
        raise ValueError("Supply JSONL text with one observation per line.")
    if len(text) > _MAX_BYTES or len(text.encode()) > _MAX_BYTES:
        raise ValueError("Supply at most 4 MB of JSONL observations.")

    ids, prior_groups = check._keys(project["cases"])
    groups = {}
    records = []
    for number, line in enumerate(StringIO(text), 1):
        if len(project["cases"]) + number > 1000:
            raise ValueError("The combined project must contain at most 1000 cases.")
        try:
            record = contracts._decode_json(line)
            identity = ("experiment", "unit") if experiment is not None else ()
            contracts._fields(record, ("format", "model_sha256", "case", *_DECISION_FIELDS, *identity),
                              "observation")
            if experiment is not None and (record["experiment"] != experiment or record["unit"] != project["unit"]):
                raise ValueError("Use observations from this exact experiment and score unit.")
            if record["format"] != portable.OBSERVATION_FORMAT:
                raise ValueError("Expected a Decision Lab observation.")
            if record["model_sha256"] != model["sha256"]:
                raise ValueError("This observation belongs to a different model.")
            case = record["case"]
            lab._validate_case(project["task"], case, ids, groups)
            if case["split"] != "train":
                raise ValueError("Import training observations only.")
            if lab._name(case["group"], "group") in prior_groups:
                raise ValueError("Use new groups separate from training and development cases.")
            records.append(record)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"Observation line {number}: {exc}") from exc
    return records


def ingest(project, model, text, experiment=None):
    """Return a new project and observed differences, without fitting or saving.

    The caller supplies a trusted frozen project and its model. Replay checks
    decision consistency. It cannot authenticate the reported measurements.
    """
    measure._training_cases(project)
    portable._inference_data(model)
    if model["task"] != project["task"]:
        raise ValueError("The model and project must use the same task.")
    records = _read(project, model, text, experiment)
    cases = [record["case"] for record in records]
    report = check._aggregate(cases, check._decisions(model, cases))
    for number, (record, replay) in enumerate(zip(records, report["cases"], strict=True), 1):
        if any(record[key] != replay[key] for key in _DECISION_FIELDS):
            raise ValueError(f"Observation line {number}: decision does not match model replay.")

    updated = deepcopy(project)
    updated["cases"].extend(cases)
    if len(json.dumps(updated, ensure_ascii=False, separators=(",", ":")).encode()) > _MAX_BYTES:
        raise ValueError("The combined project must fit within 4 MB.")
    summary = {key: report[key] for key in ("unknown", "fallbacks", "net")}
    summary.update(rows=len(cases),
                   complete=sum(None not in c["values"].values() for c in cases),
                   changed=sum(c["action"] != c["current"] for c in report["cases"]))
    return {"project": updated, "summary": summary}
