"""Compare direct synthesis and a restricted compiler on the same relations."""
import json
from .pairfold import MAX_BYTES, rectangle_instance, student_prompt, verify
from .strict_json import loads

TASKS = (
    ("ab", "ad", "fb", "fd"),
    ("ba", "bc", "bf", "da", "dc", "df"),
    ("aa", "ac", "ca", "cc", "ea", "ec"),
    ("be", "ce", "de", "ee", "fe"),
)


def recipe_prompt(pairs):
    goal = student_prompt(pairs).split("Return only")[0]
    return goal + (
        'A compiler builds an eight-state machine for all pairs from one set of '
        'first letters to one set of second letters. Return ONLY a JSON object '
        'with two fields "left" and "right". Each must be a string of distinct '
        'letters in abcdef. The set of all left-to-right combinations must equal R.'
    )


def compile_recipe(raw):
    if type(raw) not in (str, bytes) or len(raw) > MAX_BYTES:
        raise ValueError("Expected bounded JSON")
    if type(raw) is bytes:
        raw = raw.decode("utf-8")
    if len(raw.encode()) > MAX_BYTES:
        raise ValueError("Recipe too long")
    fields = loads(raw)
    if type(fields) is not dict or fields.keys() != {"left", "right"}:
        raise ValueError("Expected left and right")
    for symbols in fields.values():
        if type(symbols) is not str or len(set(symbols)) != len(symbols):
            raise ValueError("Expected distinct letters")
    _, machine = rectangle_instance(fields["left"], fields["right"])
    return machine


def check_recipe(pairs, raw):
    try:
        machine = compile_recipe(raw)
    except (ValueError, RecursionError) as exc:
        return {"ok": False, "invalid": str(exc)}
    return verify(pairs, json.dumps(machine))
