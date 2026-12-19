"""A reproducible, local experiment. Inputs are generated, gzip sizes are measured."""

import gzip
import hashlib
import random
import string
import zlib

from decision_workshop.core import digest


def _task():
    return {
        "name": "message-size", "version": "1", "question": "Should we compress this message?",
        "features": {"bytes": "number", "distinct_bytes": "number"},
        "labels": ["plain", "gzip"],
        "descriptions": {"plain": "Keep the original bytes", "gzip": "Store a gzip stream"},
    }


def _message(batch, index):
    """No examples come from local files. The two features are available before compression."""
    rng = random.Random(f"messages-v1/{batch}/{index}")
    style = index % 4
    if style == 0:
        # A tiny note costs more to wrap than it can save.
        text = rng.choice(["See you at ", "Next bus at ", "Doors open at ", "Ready at "])
        return f"{text}{rng.randrange(1, 13)}:{rng.randrange(60):02d}".encode()
    if style == 1:
        # Repeated events from a small vocabulary.
        events = ["play", "stop", "next", "repeat"]
        return "\n".join(f"{n:02d} / track / {rng.choice(events)}" for n in range(
            rng.randint(6, 22))).encode()
    if style == 2:
        # A short key that usually has little repetition.
        return "".join(rng.choices(string.ascii_letters + string.digits, k=rng.randint(32, 164))).encode()
    words = "blue words float through the space between notes as a song repeats".split()
    return " ".join(rng.choices(words, k=rng.randint(8, 39))).encode()


def _observe(message):
    compressed = gzip.compress(message, compresslevel=6, mtime=0)
    if gzip.decompress(compressed) != message:
        raise ValueError("The compressed message did not decode exactly.")
    return {"plain": len(message), "gzip": len(compressed),
            "saved": len(message) - len(compressed),
            "input_sha256": hashlib.sha256(message).hexdigest(),
            "output_sha256": hashlib.sha256(compressed).hexdigest(),
            "round_trip": True, "zlib": zlib.ZLIB_RUNTIME_VERSION}


def _case(batch, index, observed):
    message = _message(batch, index)
    key = f"{batch}-{index + 1:02d}"
    return {
        "id": key, "group": key, "split": "train" if batch == "message" else "check",
        "state": {"bytes": len(message), "distinct_bytes": len(set(message))},
        "candidates": ["plain", "gzip"], "incumbent": "plain",
        "values": {"plain": 0, "gzip": _observe(message)["saved"] if observed else None},
    }


def project():
    return {"task": _task(), "unit": "bytes saved",
            "cases": [_case("message", i, i < 8) for i in range(32)]}


def matches(data):
    """Only the built-in input set can request automatic replay."""
    if data.get("task") != _task() or len(data["cases"]) != 32:
        return False
    expected = project()
    for i, row in enumerate(data["cases"]):
        if i >= 8 and row["values"].get("gzip") is not None:
            expected["cases"][i] = _case("message", i, True)
    return digest(data) == digest(expected)


def preview(key):
    index = int(key.split("-")[-1]) - 1
    return _message("message", index).decode()


def replay(key):
    measurement = _observe(preview(key).encode())
    return {"id": key, **measurement}


def fresh(batch):
    return [_case(batch, i, True) for i in range(32)]


def checked_messages(project, cases):
    """Regenerate only the built-in example, verifying each observation before showing text."""
    if len(cases) != 32 or not matches(project):
        return None
    texts = []
    for i, case in enumerate(cases):
        prefix, _, suffix = case["id"].rpartition("-")
        if not prefix.startswith("batch-") or suffix != f"{i + 1:02d}":
            return None
        if _case(prefix, i, True) != case:
            return None
        texts.append(_message(prefix, i).decode())
    return texts


def typed(text):
    """Measure exactly the UTF-8 message supplied by the owner without saving it."""
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        raise ValueError("Enter 1 to 4,096 characters for this local comparison.")
    payload = text.encode("utf-8")
    return {"bytes": len(payload), "distinct_bytes": len(set(payload))}, _observe(payload)


def new_batch(token, earlier):
    """Exclude byte-for-byte repeats, including short messages with different IDs."""
    seen = {_message("message", i) for i in range(32)}
    for row in earlier:
        batch, _, number = row["id"].rpartition("-")
        if batch.startswith("batch-") and len(number) == 2 and number.isascii() and number.isdigit():
            seen.add(_message(batch, int(number) - 1))
    cases = []
    for i in range(32):
        for _ in range(64):
            batch = "batch-" + token(8)
            payload = _message(batch, i)
            if payload not in seen:
                seen.add(payload)
                cases.append(_case(batch, i, True))
                break
        else:
            raise ValueError("Could not find a new message. Use a different project.")
    return cases
