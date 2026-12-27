"""Reject ambiguous submissions at the JSON boundary."""
import json


def unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def invalid(_):
    raise ValueError("nonfinite number")


def loads(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)
