"""Validate declared whole-group teacher histories; see TEACHERS.md."""


def _name(value, context):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{context}: expected a nonempty trimmed string")
    return value


def _names(values, context, *, allow_empty=False):
    if type(values) is not list or (not values and not allow_empty):
        raise ValueError(f"{context}: expected a nonempty list")
    seen = set()
    for value in values:
        _name(value, context)
        if value in seen:
            raise ValueError(f"{context}: duplicate {value!r}")
        seen.add(value)
    return seen


def compare(split, teachers):
    """Check complete target inventories against declared chronological sources.

    Raises ValueError on an invalid declaration; returns counts on success.
    Group/item identities and actual model membership must be truthful.
    """
    if type(split) is not dict or not split:
        raise ValueError("split: expected a nonempty group mapping")
    roles = {"warmup", "student", "reserved"}
    groups = {}
    for group, spec in split.items():
        _name(group, "group")
        if type(spec) is not dict or spec.keys() != {"period", "role", "items"}:
            raise ValueError(f"group {group!r}: expected period, role and items")
        if type(spec["period"]) is not int:
            raise ValueError(f"group {group!r}: period must be an integer")
        if type(spec["role"]) is not str or spec["role"] not in roles:
            raise ValueError(f"group {group!r}: invalid role")
        items = _names(spec["items"], f"group {group!r} items",
                       allow_empty=spec["role"] == "reserved")
        groups[group] = (spec["period"], spec["role"], items)
    students = {g for g, (_, role, _) in groups.items() if role == "student"}
    reserved = {g for g, (_, role, _) in groups.items() if role == "reserved"}
    if not students or not reserved:
        raise ValueError("split must contain student and reserved groups")
    if type(teachers) is not list or not teachers:
        raise ValueError("teachers: expected a nonempty list")
    teacher_ids, assigned = set(), set()
    sources = set()
    for teacher in teachers:
        if type(teacher) is not dict or teacher.keys() != {"id", "fitted", "provided"}:
            raise ValueError("teacher: expected id, fitted and provided")
        teacher_id = _name(teacher["id"], "teacher id")
        if teacher_id in teacher_ids:
            raise ValueError(f"duplicate teacher id {teacher_id!r}")
        teacher_ids.add(teacher_id)
        fitted = _names(teacher["fitted"], f"teacher {teacher_id!r} fitted")
        unknown = fitted - groups.keys()
        if unknown:
            raise ValueError(f"teacher {teacher_id!r}: unknown fitted groups {sorted(unknown)}")
        if fitted & reserved:
            raise ValueError(f"teacher {teacher_id!r}: reserved group in fitted sources")
        provided = teacher["provided"]
        if type(provided) is not dict or not provided:
            raise ValueError(f"teacher {teacher_id!r}: provided must be a nonempty mapping")
        for group, item_list in provided.items():
            _name(group, f"teacher {teacher_id!r} recipient")
            if group not in groups:
                raise ValueError(f"teacher {teacher_id!r}: unknown recipient {group!r}")
            period, role, expected = groups[group]
            if role != "student":
                raise ValueError(f"teacher {teacher_id!r}: recipient {group!r} is {role}, not student")
            if group in assigned:
                raise ValueError(f"student group {group!r} has multiple teachers")
            actual = _names(item_list, f"teacher {teacher_id!r} targets for {group!r}")
            if actual != expected:
                raise ValueError(f"teacher {teacher_id!r}: target inventory mismatch for {group!r}; "
                                 f"missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
            invalid = {source for source in fitted if groups[source][0] >= period}
            if invalid:
                raise ValueError(f"teacher {teacher_id!r}: sources not earlier than {group!r}: {sorted(invalid)}")
            assigned.add(group)
        sources.update(fitted)
    missing = students - assigned
    if missing:
        raise ValueError(f"missing teacher for student groups {sorted(missing)}")
    return {"teachers": len(teacher_ids), "student_groups": len(students),
            "student_items": sum(len(groups[g][2]) for g in students),
            "source_groups": len(sources),
            "source_periods": len({groups[g][0] for g in sources}),
            "reserved_groups": len(reserved),
            "periods": len({spec[0] for spec in groups.values()})}
